"""Display Matplotlib figures as click-to-enlarge images in the rendered book."""

import base64
import hashlib
import io
from html import escape

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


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
