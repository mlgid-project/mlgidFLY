"""_plot_result must not leave matplotlib figures open.

mlgidbase saves each per-frame PNG but never closes the figure; on a
long-lived Celery worker those figures pile up until the machine runs out
of memory. These tests use a fake analysis object that opens a figure the
same way, so they need neither mlgidbase nor a detector image.
"""
import pytest

plt = pytest.importorskip("matplotlib.pyplot")

from mlgidfly import mlgidBASE_untils as mbu


class _FakeAnalysis:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def plot_analysis_results(self, **kwargs):
        self.calls += 1
        plt.figure()
        if self.fail:
            raise RuntimeError("plotting broke halfway")


def _visualization(every_n=1):
    return {"png_every_n_frames": every_n}


def _frame_params(tmp_path, frame_idx=0):
    return {"frame_idx": frame_idx, "path_to_save_fig": str(tmp_path / "frame.png")}


@pytest.fixture(autouse=True)
def _no_open_figures():
    plt.close("all")
    yield
    plt.close("all")


def test_plot_result_closes_the_figures_it_opens(tmp_path):
    analysis = _FakeAnalysis()

    for frame_idx in range(5):
        mbu._plot_result(analysis, _visualization(), {}, _frame_params(tmp_path, frame_idx))

    assert analysis.calls == 5
    assert plt.get_fignums() == []


def test_plot_result_closes_figures_even_when_plotting_fails(tmp_path):
    with pytest.raises(RuntimeError):
        mbu._plot_result(_FakeAnalysis(fail=True), _visualization(), {}, _frame_params(tmp_path))

    assert plt.get_fignums() == []


def test_plot_result_leaves_figures_it_did_not_open(tmp_path):
    mine = plt.figure()

    mbu._plot_result(_FakeAnalysis(), _visualization(), {}, _frame_params(tmp_path))

    assert plt.get_fignums() == [mine.number]


def test_plot_result_skips_frames_between_pngs(tmp_path):
    analysis = _FakeAnalysis()

    mbu._plot_result(analysis, _visualization(every_n=10), {}, _frame_params(tmp_path, frame_idx=3))

    assert analysis.calls == 0
