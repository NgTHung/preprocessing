"""Acquisition, audit, wind encoding, and splitting for the Beijing air-quality data.

The UCI archive (dataset 501) holds hourly readings from 12 stations between
2013-03-01 00:00 and 2017-02-28 23:00. Timestamps are local Beijing time
(UTC+8, no daylight saving) and are kept timezone-naive.
"""

import hashlib
import io
import os
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from preprocessing import RAW_DATA_DIR

AIR_QUALITY_URL = (
    "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
)
# SHA-256 of the archive downloaded on 2026-10-22 (8,192,212 bytes).
AIR_QUALITY_SHA256 = "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"
STATION_ARCHIVE = "PRSA2017_Data_20130301-20170228.zip"
TIMESTAMP_PARTS = ["year", "month", "day", "hour"]
# Seconds to wait before each retry of a failed download.
DOWNLOAD_RETRY_DELAYS = (5.0, 15.0, 45.0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_air_quality(
    raw_dir: Path = RAW_DATA_DIR,
    *,
    url: str = AIR_QUALITY_URL,
    sha256: str = AIR_QUALITY_SHA256,
    retry_delays: tuple[float, ...] = DOWNLOAD_RETRY_DELAYS,
) -> Path:
    """Download the UCI archive once and verify its checksum.

    Args:
        raw_dir: Raw-data root; the archive is stored at
            ``raw_dir / "beijing_air_quality" / "uci_501.zip"``.
        url: Source URL. Any scheme supported by ``urllib`` works.
        sha256: Expected hex digest of the archive.
        retry_delays: Seconds to wait before each retry after a transient
            failure: an HTTP 429 or 5xx response, a connection error, or a
            timeout. Other HTTP errors are raised at once.

    Returns:
        Path to the verified archive. An existing file is reused without network
        access.

    Raises:
        ValueError: If the existing or downloaded file does not match ``sha256``.
            A mismatching download is deleted; an existing file is left in place
            for inspection.
        urllib.error.URLError: If the download fails with a non-transient
            HTTP error, or still fails after the last retry.
    """
    path = Path(raw_dir) / "beijing_air_quality" / "uci_501.zip"
    if path.exists():
        if _sha256(path) != sha256:
            raise ValueError(f"SHA-256 of existing {path} does not match {sha256}")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    # Notebooks can execute in parallel, so each call downloads to its own
    # temporary file and only a verified archive is moved into place.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False
    ) as handle:
        partial = Path(handle.name)
    try:
        _retrieve(url, partial, retry_delays)
        digest = _sha256(partial)
        if digest != sha256:
            raise ValueError(f"SHA-256 of {url} is {digest}, expected {sha256}")
        _move_into_place(partial, path, sha256)
    finally:
        partial.unlink(missing_ok=True)
    return path


def _is_transient(error: OSError) -> bool:
    if isinstance(error, HTTPError):
        return error.code == 429 or error.code >= 500
    return isinstance(error, (URLError, ConnectionError, TimeoutError))


def _retrieve(url: str, target: Path, retry_delays: tuple[float, ...]) -> None:
    # The UCI server occasionally answers 502 Bad Gateway; a short backoff
    # keeps one bad response from failing the whole book build.
    for delay in (*retry_delays, None):
        try:
            urlretrieve(url, target)
            return
        except OSError as error:
            if delay is None or not _is_transient(error):
                raise
            time.sleep(delay)


def _move_into_place(partial: Path, path: Path, sha256: str, attempts: int = 50) -> None:
    # POSIX renames are atomic. Windows refuses to replace a file that a
    # concurrent call is renaming or reading; if that call has already stored
    # a verified archive, keep it, otherwise wait briefly and retry.
    for _ in range(attempts):
        try:
            os.replace(partial, path)
            return
        except PermissionError:
            try:
                if path.exists() and _sha256(path) == sha256:
                    return
            except PermissionError:
                pass
            time.sleep(0.1)
    raise PermissionError(f"could not store {path} after {attempts} attempts")


def read_stations(archive_path: Path) -> pd.DataFrame:
    """Read every station CSV from the nested station archive.

    The outer UCI archive also contains unrelated files (``data.csv``,
    ``test.csv``, and an image); only ``STATION_ARCHIVE`` is read.

    Args:
        archive_path: Path returned by :func:`download_air_quality`.

    Returns:
        Raw rows with the original columns, concatenated in station-file name
        order and in file row order within each station. No values are changed.
    """
    with zipfile.ZipFile(archive_path) as outer:
        inner_bytes = io.BytesIO(outer.read(STATION_ARCHIVE))
    with zipfile.ZipFile(inner_bytes) as inner:
        names = sorted(name for name in inner.namelist() if name.endswith(".csv"))
        frames = [pd.read_csv(inner.open(name)) for name in names]
    return pd.concat(frames, ignore_index=True)


def add_timestamp(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``raw`` with a ``timestamp`` column.

    The timestamp is built from the ``year``, ``month``, ``day``, and ``hour``
    columns as naive local time. Row order is unchanged so that the audit can
    detect unsorted or duplicated records.

    Raises:
        ValueError: If a row does not form a valid calendar date and hour.
    """
    result = raw.copy()
    result["timestamp"] = pd.to_datetime(raw[TIMESTAMP_PARTS])
    return result


def _run_lengths(mask: pd.Series) -> pd.Series:
    """Lengths of consecutive ``True`` runs in ``mask``."""
    blocks = (mask != mask.shift()).cumsum()
    lengths = mask.groupby(blocks).sum()
    return lengths[lengths > 0]


def audit_stations(
    frame: pd.DataFrame, target: str = "PM2.5", long_gap_hours: int = 24
) -> pd.DataFrame:
    """Summarize timestamp quality and target missingness for each station.

    Args:
        frame: Output of :func:`add_timestamp`, with a ``station`` column.
        target: Column whose missing values are counted.
        long_gap_hours: Gaps strictly longer than this many hours count as long.

    Returns:
        One row per station, indexed by station name, with columns:

        - ``rows``: records in the file.
        - ``start``, ``end``: first and last timestamp.
        - ``sorted``: whether file order is non-decreasing in time.
        - ``duplicate_timestamps``: records repeating an earlier timestamp.
        - ``missing_timestamps``: hours absent from the regular hourly grid
          between ``start`` and ``end``.
        - ``target_missing``, ``target_missing_rate``: missing target values
          among the records.
        - ``longest_target_gap_hours``: longest run of consecutive grid hours
          without a target value, counting absent hours as missing. For
          duplicated hours, the first record is used.
        - ``long_gap_missing_share``: fraction of those missing grid hours that
          lie in gaps longer than ``long_gap_hours``; 0.0 when none are missing.
        - ``long_gap_missing_hours``: number of missing grid hours that lie in
          gaps longer than ``long_gap_hours``.
    """
    rows = {}
    for station, group in frame.groupby("station", sort=True):
        timestamps = group["timestamp"]
        first = ~timestamps.duplicated()
        grid = pd.date_range(timestamps.min(), timestamps.max(), freq="h")
        on_grid = group.loc[first].set_index("timestamp")[target].reindex(grid)
        gaps = _run_lengths(on_grid.isna())
        missing = group[target].isna()
        rows[station] = {
            "rows": len(group),
            "start": timestamps.min(),
            "end": timestamps.max(),
            "sorted": timestamps.is_monotonic_increasing,
            "duplicate_timestamps": int((~first).sum()),
            "missing_timestamps": len(grid.difference(timestamps)),
            "target_missing": int(missing.sum()),
            "target_missing_rate": float(missing.mean()),
            "longest_target_gap_hours": int(gaps.max()) if len(gaps) else 0,
            "long_gap_missing_share": (
                float(gaps[gaps > long_gap_hours].sum() / gaps.sum()) if len(gaps) else 0.0
            ),
            "long_gap_missing_hours": int(gaps[gaps > long_gap_hours].sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("station")


def audit_columns(
    frame: pd.DataFrame, columns: list[str], long_gap_hours: int = 24
) -> pd.DataFrame:
    """Run :func:`audit_stations` for several columns and stack the results.

    Args:
        frame: Output of :func:`add_timestamp`, with a ``station`` column.
        columns: Columns to audit, such as both targets and the covariates.
        long_gap_hours: Passed to :func:`audit_stations`.

    Returns:
        The per-station audit columns, indexed by ``(variable, station)`` in the
        order of ``columns``. Timestamp measures repeat for every variable.
    """
    audits = {
        column: audit_stations(frame, target=column, long_gap_hours=long_gap_hours)
        for column in columns
    }
    return pd.concat(audits, names=["variable", "station"])


COMPASS_LABELS = (
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
)


def wind_components(direction: pd.Series, speed: pd.Series) -> pd.DataFrame:
    """Convert compass labels and wind speed into ``u`` and ``v`` components.

    Labels follow the meteorological convention: ``direction`` names where the
    wind blows from, and the 16 labels map to angles ``theta`` in 22.5-degree
    steps clockwise from north. The components are ``u = -speed * sin(theta)``
    (positive toward the east) and ``v = -speed * cos(theta)`` (positive toward
    the north), in the units of ``speed`` (m/s for WSPM).

    A zero speed gives ``u = v = 0`` whatever the label, because calm air has
    no direction; this covers calm hours without a recorded label. Otherwise a
    missing label or speed leaves both components missing, and no direction is
    inferred.

    Raises:
        ValueError: If the indexes differ, a label is not one of
            :data:`COMPASS_LABELS`, or a speed is negative.
    """
    if not direction.index.equals(speed.index):
        raise ValueError("direction and speed must share one index")
    unknown = sorted(set(direction.dropna()) - set(COMPASS_LABELS))
    if unknown:
        raise ValueError(f"unknown wind direction labels: {unknown}")
    if (speed < 0).any():
        raise ValueError("wind speed must be non-negative")
    degrees = {label: 22.5 * i for i, label in enumerate(COMPASS_LABELS)}
    theta = np.deg2rad(direction.map(degrees).astype(float))
    speed = speed.astype(float)
    calm = speed.eq(0)
    return pd.DataFrame(
        {
            "u": (-speed * np.sin(theta)).mask(calm, 0.0),
            "v": (-speed * np.cos(theta)).mask(calm, 0.0),
        }
    )


def chronological_split(data, *, validation_start, test_start):
    """Split time-indexed data into consecutive train, validation, and test parts.

    Intervals are half-open: train is ``[first, validation_start)``, validation
    is ``[validation_start, test_start)``, and test is ``[test_start, last]``.
    Passing equal boundaries gives an empty validation part.

    Args:
        data: Series or DataFrame with a strictly increasing ``DatetimeIndex``.
        validation_start, test_start: Boundaries accepted by ``pd.Timestamp``.

    Returns:
        ``(train, validation, test)`` slices of ``data``.

    Raises:
        TypeError: If the index is not a ``DatetimeIndex``.
        ValueError: If the index is not strictly increasing, the boundaries are
            out of order, or the train or test part is empty.
    """
    index = data.index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("data must have a DatetimeIndex")
    if not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError("index must be strictly increasing; sort and deduplicate first")
    validation_start = pd.Timestamp(validation_start)
    test_start = pd.Timestamp(test_start)
    if test_start < validation_start:
        raise ValueError("validation_start must not be later than test_start")

    train = data.loc[index < validation_start]
    validation = data.loc[(index >= validation_start) & (index < test_start)]
    test = data.loc[index >= test_start]
    for name, part in (("train", train), ("test", test)):
        if part.empty:
            raise ValueError(f"{name} interval is empty")
    return train, validation, test
