"""Display Matplotlib figures as click-to-enlarge images and draw word clouds with Matplotlib."""

import base64
import hashlib
import io
from html import escape

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from preprocessing import RANDOM_STATE


def figure_alt_text(fig: Figure) -> str:
    """Describe a figure by its suptitle and axes titles, for the image's ``alt`` text.

    Returns ``"Figure"`` when the figure has no titles.
    """
    titles = []
    if fig._suptitle is not None and fig._suptitle.get_text():
        titles.append(fig._suptitle.get_text())
    titles.extend(ax.get_title() for ax in fig.axes if ax.get_title())
    return "; ".join(titles) or "Figure"


def zoomable_figure_html(fig: Figure, alt: str | None = None, dpi: int = 100) -> str:
    """Render ``fig`` as an embedded PNG wrapped in a click-to-enlarge toggle.

    The markup is a hidden checkbox followed by a label that holds the image.
    Clicking the image toggles the checkbox, and ``book/zoom.css`` shows the
    checked label as a full-window overlay; clicking again closes it. Without
    that stylesheet, as in JupyterLab, the image displays normally and the click
    does nothing.

    Args:
        fig: The figure to render. It is not modified or closed.
        alt: Alternative text; defaults to :func:`figure_alt_text`.
        dpi: Resolution of the embedded PNG, in dots per inch.

    Returns:
        An HTML fragment. The checkbox id derives from the PNG bytes, so the same
        figure always gives the same markup.
    """
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    png = buffer.getvalue()
    toggle_id = "zoom-" + hashlib.sha1(png).hexdigest()[:12]
    data = base64.b64encode(png).decode("ascii")
    alt_text = escape(alt if alt is not None else figure_alt_text(fig), quote=True)
    return (
        f'<div class="zoom-figure">'
        f'<input type="checkbox" id="{toggle_id}" style="display:none">'
        f'<label for="{toggle_id}" title="Click to enlarge">'
        f'<img src="data:image/png;base64,{data}" alt="{alt_text}">'
        f"</label></div>"
    )


def show_figure(fig: Figure, alt: str | None = None, dpi: int = 100) -> None:
    """Display ``fig`` as a click-to-enlarge image and close it.

    Use in place of ``plt.show()``; closing the figure stops the inline backend
    from drawing it a second time.
    """
    # IPython comes with the notebook kernel (a dev dependency), not the package.
    from IPython.display import HTML, display

    display(HTML(zoomable_figure_html(fig, alt=alt, dpi=dpi)))
    plt.close(fig)


WORD_PADDING = 4


def _spiral_position(
    width: float, height: float, canvas: tuple[float, float], placed: np.ndarray, start: float
) -> tuple[float, float] | None:
    """First center on an Archimedean spiral where a ``width x height`` box fits.

    The spiral starts at the canvas center, at angle ``start``, and is
    stretched to the canvas aspect ratio. A box fits when it lies inside the
    canvas and overlaps none of the ``placed`` boxes (rows ``x0, y0, x1, y1``).
    Returns ``None`` when no position fits.
    """
    canvas_width, canvas_height = canvas
    angle = start + np.arange(0, 400 * np.pi, 0.1)
    radius = angle - start
    x = canvas_width / 2 + radius * np.cos(angle) * canvas_width / canvas_height
    y = canvas_height / 2 + radius * np.sin(angle)
    inside = (
        (x - width / 2 >= 0) & (x + width / 2 <= canvas_width)
        & (y - height / 2 >= 0) & (y + height / 2 <= canvas_height)
    )
    x, y = x[inside], y[inside]
    if len(x) == 0:
        return None
    if len(placed):
        overlap = (
            (x[:, None] - width / 2 < placed[None, :, 2]) & (x[:, None] + width / 2 > placed[None, :, 0])
            & (y[:, None] - height / 2 < placed[None, :, 3]) & (y[:, None] + height / 2 > placed[None, :, 1])
        ).any(axis=1)
        x, y = x[~overlap], y[~overlap]
    return (float(x[0]), float(y[0])) if len(x) else None


def word_cloud_image(
    frequencies: dict[str, float],
    width: int = 700,
    height: int = 380,
    max_words: int = 100,
    max_font_size: float = 60,
    min_font_size: float = 6,
    relative_scaling: float = 0.5,
    colormap: str = "viridis",
    seed: int = RANDOM_STATE,
) -> np.ndarray:
    """Lay out a word cloud with Matplotlib text and return it as an RGBA image.

    The ``max_words`` most frequent words are placed from largest to smallest.
    A word's font size is ``max_font_size * (relative_scaling * f / f_max + 1 -
    relative_scaling)``, so ``relative_scaling = 1`` makes size proportional to
    frequency and ``0`` gives every word the same size. Each word goes to the
    first position on a spiral from the center where its bounding box overlaps
    no earlier word; when none fits, its size shrinks by 10% until it fits or
    falls below ``min_font_size``, in which case the word is left out. Words are
    horizontal. Colors and spiral starting angles come from
    ``np.random.default_rng(seed)``, and ties in frequency are broken
    alphabetically, so the same input gives the same image.

    Args:
        frequencies: Weight of each word; only positive weights are drawn.
        width, height: Image size in pixels.
        max_words, max_font_size, min_font_size, relative_scaling: Layout
            settings described above. Font sizes are in points at 100 dpi.
        colormap: Matplotlib colormap the word colors are drawn from.
        seed: Seed for colors and spiral starting angles.

    Returns:
        A ``height x width x 4`` uint8 array, white where no word is drawn.
    """
    words = sorted(((w, f) for w, f in frequencies.items() if f > 0), key=lambda item: (-item[1], item[0]))
    words = words[:max_words]
    rng = np.random.default_rng(seed)
    figure = Figure(figsize=(width / 100, height / 100), dpi=100, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    renderer = canvas.get_renderer()
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    colors = plt.get_cmap(colormap)(rng.uniform(0.0, 0.85, size=len(words)))
    starts = rng.uniform(0, 2 * np.pi, size=len(words))
    placed = np.empty((0, 4))
    largest = words[0][1] if words else 1.0
    for (word, weight), color, start in zip(words, colors, starts):
        size = max_font_size * (relative_scaling * weight / largest + 1 - relative_scaling)
        # Measure once; a text box scales in proportion to its font size.
        probe = ax.text(0, 0, word, fontsize=size)
        extent = probe.get_window_extent(renderer)
        probe.remove()
        scale = 1.0
        while size * scale >= min_font_size:
            # WORD_PADDING pixels on each side keep neighboring words apart.
            box_width = extent.width * scale + 2 * WORD_PADDING
            box_height = extent.height * scale + 2 * WORD_PADDING
            position = _spiral_position(box_width, box_height, (width, height), placed, start)
            if position is not None:
                x, y = position
                ax.text(x, y, word, fontsize=size * scale, color=color, ha="center", va="center")
                placed = np.vstack([placed, [x - box_width / 2, y - box_height / 2, x + box_width / 2, y + box_height / 2]])
                break
            scale *= 0.9
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()
