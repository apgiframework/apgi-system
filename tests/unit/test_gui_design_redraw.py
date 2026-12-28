"""Redraw tests for apps/apgi-design.py: repeated frames must not accumulate artists."""

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")

APP_PATH = Path(__file__).parents[2] / "apps" / "apgi-design.py"

pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def design_app():
    """Load the app from its hyphenated filename."""
    spec = importlib.util.spec_from_file_location("apgi_design", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["apgi_design"] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("apgi_design", None)


@pytest.fixture
def canvas(design_app):
    """An APGICanvas in a real Tk window, with the global rcParams restored afterwards."""
    try:
        root = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"No display available: {e}")
    with design_app.plt.rc_context():
        yield design_app.APGICanvas(root)
    root.destroy()


def frame(i):
    t_end = 0.1 * (i + 1)
    return {
        "bt": 3.0,
        "pi": 0.5,
        "eps": 1.5,
        "beta": 0.0,
        "t": np.linspace(0, t_end, 100),
    }


def history(n=6):
    rng = np.random.default_rng(1)
    keys = ("threshold", "precision", "prediction_error", "neuromodulator")
    return [dict(zip(keys, rng.random(4))) for _ in range(n)]


def test_redraw_keeps_axes_and_texts_constant(canvas):
    fig = canvas.fig
    n_axes, n_texts = len(fig.axes), len(fig.texts)
    assert n_axes == 4  # three plots and one colour bar
    assert n_texts == 3  # one footer per plot
    heat_width = canvas.ax_heat.get_position().width

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="constrained_layout not applied")
        for i in range(10):
            canvas.update_plot(frame(i))
            assert len(fig.axes) == n_axes
            assert len(fig.texts) == n_texts

    assert canvas.ax_heat.get_position().width == pytest.approx(heat_width, rel=0.05)


def test_colorbar_follows_the_current_heatmap(canvas):
    colorbar = canvas.heat_colorbar
    canvas.update_plot(frame(0), history=history())

    assert canvas.heat_colorbar is colorbar
    assert colorbar.mappable is canvas.ax_heat.images[0]
    assert (colorbar.vmin, colorbar.vmax) == (-1, 1)
    assert colorbar.ax.get_ylabel() == "Correlation"


@pytest.mark.parametrize("size", [(9, 7), (7.6, 6.9), (14, 10)])
def test_footers_do_not_overlap_each_other_or_the_plots(canvas, size):
    fig = canvas.fig
    fig.set_size_inches(*size)
    canvas.update_plot(frame(0))

    renderer = canvas.canvas.get_renderer()
    footers = [text.get_window_extent(renderer) for text in fig.texts]
    plots = [ax.get_tightbbox(renderer) for ax in fig.axes]
    for i, footer in enumerate(footers):
        assert footer.x0 >= 0 and footer.y0 >= 0 and footer.x1 <= fig.bbox.x1
        assert not any(footer.overlaps(other) for other in footers[i + 1 :])
        assert not any(footer.overlaps(plot) for plot in plots)
