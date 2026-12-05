import base64
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from preprocessing.figures import (
    figure_alt_text,
    word_cloud_image,
    zoomable_figure_html,
)


def make_figure(title="PM2.5 & PM10 <hourly>"):
    fig, ax = plt.subplots(figsize=(2, 1))
    ax.plot([1, 3, 2])
    ax.set_title(title)
    return fig


def test_markup_pairs_hidden_toggle_with_label_and_png():
    fig = make_figure()
    html = zoomable_figure_html(fig)
    plt.close(fig)
    toggle = re.search(r'<input type="checkbox" id="(zoom-[0-9a-f]{12})" style="display:none">', html)
    assert toggle
    assert f'<label for="{toggle.group(1)}"' in html
    data = re.search(r'src="data:image/png;base64,([^"]+)"', html).group(1)
    assert base64.b64decode(data).startswith(b"\x89PNG")


def test_alt_text_comes_from_titles_and_is_escaped():
    fig = make_figure()
    fig.suptitle("Overview")
    assert figure_alt_text(fig) == "Overview; PM2.5 & PM10 <hourly>"
    html = zoomable_figure_html(fig)
    plt.close(fig)
    assert 'alt="Overview; PM2.5 &amp; PM10 &lt;hourly&gt;"' in html


def test_untitled_figure_gets_generic_alt_text():
    fig = make_figure(title="")
    assert figure_alt_text(fig) == "Figure"
    plt.close(fig)


def test_same_figure_gives_same_markup():
    first, second = make_figure(), make_figure()
    assert zoomable_figure_html(first) == zoomable_figure_html(second)
    plt.close("all")


WORDS = {"market": 50.0, "oil": 30.0, "stocks": 20.0, "trade": 10.0, "zero": 0.0}


def test_word_cloud_image_size_and_determinism():
    first = word_cloud_image(WORDS, width=300, height=160)
    second = word_cloud_image(WORDS, width=300, height=160)
    assert first.shape == (160, 300, 4) and first.dtype == np.uint8
    assert np.array_equal(first, second)
    assert not np.array_equal(first, word_cloud_image(WORDS, width=300, height=160, seed=1))


def test_word_cloud_image_draws_words_on_white():
    image = word_cloud_image(WORDS, width=300, height=160)
    background = (image[..., :3] == 255).all(axis=-1)
    assert background.mean() > 0.3 and (~background).any()


def test_word_cloud_image_without_positive_weights_is_blank():
    image = word_cloud_image({"zero": 0.0}, width=50, height=40)
    assert (image[..., :3] == 255).all()
