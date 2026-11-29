import hashlib
import io
import zipfile
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pytest

from preprocessing.air_quality import (
    STATION_ARCHIVE,
    add_timestamp,
    audit_columns,
    audit_stations,
    chronological_split,
    download_air_quality,
    read_stations,
    wind_components,
)

COLUMNS = ["No", "year", "month", "day", "hour", "PM2.5", "station"]


def station_csv(station, rows):
    frame = pd.DataFrame(
        [(i + 1, *row, station) for i, row in enumerate(rows)], columns=COLUMNS
    )
    return frame.to_csv(index=False)


def write_uci_archive(path, csv_by_station):
    """Mimic the UCI layout: an outer zip with the station zip and unrelated files."""
    inner_bytes = io.BytesIO()
    with zipfile.ZipFile(inner_bytes, "w") as inner:
        inner.writestr("PRSA_Data/", "")
        for station, text in csv_by_station.items():
            inner.writestr(f"PRSA_Data/PRSA_Data_{station}.csv", text)
    with zipfile.ZipFile(path, "w") as outer:
        outer.writestr(STATION_ARCHIVE, inner_bytes.getvalue())
        outer.writestr("data.csv", "unrelated,file\n1,2\n")
    return path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_download_keeps_verified_file(tmp_path):
    source = write_uci_archive(tmp_path / "source.zip", {"A": station_csv("A", [])})

    archive = download_air_quality(
        tmp_path / "raw", url=source.as_uri(), sha256=sha256(source)
    )

    assert archive.read_bytes() == source.read_bytes()


def test_download_rejects_checksum_mismatch(tmp_path):
    source = write_uci_archive(tmp_path / "source.zip", {"A": station_csv("A", [])})

    with pytest.raises(ValueError, match="SHA-256"):
        download_air_quality(tmp_path / "raw", url=source.as_uri(), sha256="0" * 64)

    assert not any((tmp_path / "raw").rglob("*.zip"))


def test_download_reuses_existing_archive_without_network(tmp_path):
    source = write_uci_archive(tmp_path / "source.zip", {"A": station_csv("A", [])})
    archive = download_air_quality(
        tmp_path / "raw", url=source.as_uri(), sha256=sha256(source)
    )

    reused = download_air_quality(
        tmp_path / "raw", url="file:///missing.zip", sha256=sha256(source)
    )

    assert reused == archive


def test_read_stations_reads_only_station_files(tmp_path):
    archive = write_uci_archive(
        tmp_path / "uci.zip",
        {
            "B": station_csv("B", [(2013, 3, 1, 0, 5.0)]),
            "A": station_csv("A", [(2013, 3, 1, 0, 1.0), (2013, 3, 1, 1, 2.0)]),
        },
    )

    raw = read_stations(archive)

    assert list(raw.columns) == COLUMNS
    assert raw["station"].tolist() == ["A", "A", "B"]


def test_add_timestamp_builds_hours_without_reordering():
    raw = pd.DataFrame(
        {"year": [2013, 2013], "month": [3, 2], "day": [1, 28], "hour": [0, 23]}
    )

    result = add_timestamp(raw)

    assert result["timestamp"].tolist() == [
        pd.Timestamp("2013-03-01 00:00"),
        pd.Timestamp("2013-02-28 23:00"),
    ]
    assert "timestamp" not in raw.columns


def test_audit_counts_duplicates_missing_hours_and_target_gaps():
    rows = [
        (2013, 3, 1, 0, 1.0),
        (2013, 3, 1, 1, np.nan),
        (2013, 3, 1, 1, np.nan),  # duplicate hour
        # 02:00 absent from the file
        (2013, 3, 1, 3, np.nan),
        (2013, 3, 1, 4, 4.0),
    ]
    frame = add_timestamp(pd.read_csv(io.StringIO(station_csv("A", rows))))

    audit = audit_stations(frame, target="PM2.5").loc["A"]

    assert audit["rows"] == 5
    assert audit["duplicate_timestamps"] == 1
    assert audit["missing_timestamps"] == 1
    assert audit["target_missing"] == 3
    assert audit["target_missing_rate"] == pytest.approx(3 / 5)
    # 01:00, the absent 02:00, and 03:00 form one gap on the hourly grid.
    assert audit["longest_target_gap_hours"] == 3
    assert bool(audit["sorted"]) is True


def test_audit_flags_unsorted_station_file():
    rows = [(2013, 3, 1, 1, 1.0), (2013, 3, 1, 0, 2.0)]
    frame = add_timestamp(pd.read_csv(io.StringIO(station_csv("A", rows))))

    audit = audit_stations(frame, target="PM2.5").loc["A"]

    assert bool(audit["sorted"]) is False
    assert audit["longest_target_gap_hours"] == 0


def station_frame(station, values, **other_columns):
    """Hourly records starting 2013-03-01 00:00 with a PM2.5 column."""
    timestamps = pd.date_range("2013-03-01", periods=len(values), freq="h")
    return pd.DataFrame(
        {"timestamp": timestamps, "station": station, "PM2.5": values, **other_columns}
    )


def test_audit_reports_share_of_missing_hours_in_long_gaps():
    # Gaps of 1 and 3 hours; with a 2-hour threshold only the 3-hour gap is long.
    values = [1.0, np.nan, 2.0, np.nan, np.nan, np.nan, 3.0]

    audit = audit_stations(station_frame("A", values), long_gap_hours=2).loc["A"]

    assert audit["long_gap_missing_share"] == pytest.approx(3 / 4)
    assert audit["long_gap_missing_hours"] == 3


def test_audit_treats_gap_equal_to_threshold_as_short():
    values = [1.0, np.nan, np.nan, 2.0]

    audit = audit_stations(station_frame("A", values), long_gap_hours=2).loc["A"]

    assert audit["long_gap_missing_share"] == 0.0
    assert audit["long_gap_missing_hours"] == 0


def test_audit_reports_zero_long_gap_share_without_missing_values():
    audit = audit_stations(station_frame("A", [1.0, 2.0])).loc["A"]

    assert audit["long_gap_missing_share"] == 0.0


def test_audit_columns_stacks_one_audit_per_variable():
    frame = pd.concat(
        [
            station_frame("A", [1.0, np.nan, 2.0], PM10=[1.0, 2.0, 3.0]),
            station_frame("B", [1.0, 2.0, 3.0], PM10=[np.nan, np.nan, 3.0]),
        ],
        ignore_index=True,
    )

    audit = audit_columns(frame, ["PM2.5", "PM10"])

    assert audit.index.names == ["variable", "station"]
    assert audit.loc[("PM2.5", "A"), "target_missing"] == 1
    assert audit.loc[("PM10", "B"), "longest_target_gap_hours"] == 2
    pd.testing.assert_frame_equal(
        audit.loc["PM10"], audit_stations(frame, target="PM10")
    )


def hourly(start, periods):
    index = pd.date_range(start, periods=periods, freq="h")
    return pd.Series(np.arange(periods, dtype=float), index=index)


def test_split_separates_intervals_at_boundaries():
    series = hourly("2016-01-01 00:00", 6)

    train, validation, test = chronological_split(
        series, validation_start="2016-01-01 02:00", test_start="2016-01-01 04:00"
    )

    assert train.index.max() < validation.index.min()
    assert validation.index.max() < test.index.min()
    assert len(train) + len(validation) + len(test) == len(series)
    assert test.index.min() == pd.Timestamp("2016-01-01 04:00")


def test_split_allows_empty_validation_interval():
    series = hourly("2016-01-01 00:00", 4)

    train, validation, test = chronological_split(
        series, validation_start="2016-01-01 02:00", test_start="2016-01-01 02:00"
    )

    assert (len(train), len(validation), len(test)) == (2, 0, 2)


def test_split_rejects_unsorted_index():
    series = hourly("2016-01-01 00:00", 4).iloc[[1, 0, 2, 3]]

    with pytest.raises(ValueError, match="increasing"):
        chronological_split(
            series, validation_start="2016-01-01 02:00", test_start="2016-01-01 03:00"
        )


def test_split_rejects_test_before_validation():
    series = hourly("2016-01-01 00:00", 4)

    with pytest.raises(ValueError, match="validation_start"):
        chronological_split(
            series, validation_start="2016-01-01 03:00", test_start="2016-01-01 02:00"
        )


def test_split_rejects_empty_test_interval():
    series = hourly("2016-01-01 00:00", 4)

    with pytest.raises(ValueError, match="empty"):
        chronological_split(
            series, validation_start="2016-01-01 02:00", test_start="2017-01-01"
        )


def test_wind_components_follow_meteorological_convention():
    direction = pd.Series(["N", "E", "SW", None, "S"])
    speed = pd.Series([2.0, 2.0, np.sqrt(2), 3.0, np.nan])
    result = wind_components(direction, speed)
    # Wind from the north blows southward: v is negative and u is zero.
    np.testing.assert_allclose(result.loc[0], [0, -2], atol=1e-12)
    np.testing.assert_allclose(result.loc[1], [-2, 0], atol=1e-12)
    np.testing.assert_allclose(result.loc[2], [1, 1], atol=1e-12)
    assert result.loc[[3, 4]].isna().all().all()


def test_wind_components_set_calm_hours_to_zero_without_a_label():
    direction = pd.Series([None, "E", None])
    speed = pd.Series([0.0, 0.0, 0.2])
    result = wind_components(direction, speed)
    # Calm air has no direction, so a missing label does not hide u = v = 0.
    assert (result.loc[[0, 1]] == 0).all().all()
    assert not np.signbit(result.loc[[0, 1]].to_numpy()).any()
    # Moving air without a label still has an unknown direction.
    assert result.loc[2].isna().all()


@pytest.mark.parametrize(
    "direction, speed",
    [
        (pd.Series(["N", "calm"]), pd.Series([1.0, 0.0])),
        (pd.Series(["N"]), pd.Series([-1.0])),
        (pd.Series(["N"]), pd.Series([1.0], index=[5])),
    ],
)
def test_wind_components_reject_invalid_input(direction, speed):
    with pytest.raises(ValueError):
        wind_components(direction, speed)


def test_download_tolerates_concurrent_writer(tmp_path):
    # Jupyter Book can execute notebooks 01 and 02 at the same time; both
    # download the archive into the same directory.
    from concurrent.futures import ThreadPoolExecutor

    source = write_uci_archive(tmp_path / "source.zip", {"A": station_csv("A", [])})
    raw = tmp_path / "raw"
    callers = 8

    def download(_):
        return download_air_quality(raw, url=source.as_uri(), sha256=sha256(source))

    with ThreadPoolExecutor(callers) as pool:
        paths = list(pool.map(download, range(callers)))

    assert all(path.read_bytes() == source.read_bytes() for path in paths)
    assert list(paths[0].parent.glob("*.part")) == []


def flaky_urlretrieve(source, failures):
    """Raise each error in ``failures`` in turn, then copy ``source``."""
    import shutil

    calls = []

    def fake(url, target):
        calls.append(url)
        if len(calls) <= len(failures):
            raise failures[len(calls) - 1]
        shutil.copyfile(source, target)

    return fake, calls


def http_error(code, msg):
    return HTTPError("https://example.test", code, msg, None, None)


def test_download_retries_transient_http_errors(tmp_path, monkeypatch):
    source = write_uci_archive(tmp_path / "source.zip", {"A": station_csv("A", [])})
    fake, calls = flaky_urlretrieve(source, [http_error(502, "Bad Gateway")] * 2)
    monkeypatch.setattr("preprocessing.air_quality.urlretrieve", fake)

    archive = download_air_quality(
        tmp_path / "raw",
        url="https://example.test",
        sha256=sha256(source),
        retry_delays=(0, 0),
    )

    assert archive.read_bytes() == source.read_bytes()
    assert len(calls) == 3


def test_download_gives_up_after_last_retry(tmp_path, monkeypatch):
    source = write_uci_archive(tmp_path / "source.zip", {"A": station_csv("A", [])})
    fake, calls = flaky_urlretrieve(source, [http_error(502, "Bad Gateway")] * 3)
    monkeypatch.setattr("preprocessing.air_quality.urlretrieve", fake)

    with pytest.raises(HTTPError, match="Bad Gateway"):
        download_air_quality(
            tmp_path / "raw",
            url="https://example.test",
            sha256=sha256(source),
            retry_delays=(0, 0),
        )

    assert len(calls) == 3
    assert list((tmp_path / "raw").rglob("*.part")) == []


def test_download_does_not_retry_client_errors(tmp_path, monkeypatch):
    source = write_uci_archive(tmp_path / "source.zip", {"A": station_csv("A", [])})
    fake, calls = flaky_urlretrieve(source, [http_error(404, "Not Found")])
    monkeypatch.setattr("preprocessing.air_quality.urlretrieve", fake)

    with pytest.raises(HTTPError, match="Not Found"):
        download_air_quality(
            tmp_path / "raw",
            url="https://example.test",
            sha256=sha256(source),
            retry_delays=(0, 0),
        )

    assert len(calls) == 1
