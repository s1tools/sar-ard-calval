"""Tests of the correction of the CE90/CE95 of KARIOS for non-square pixels."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from coregistration import karios_run
from coregistration.karios_run import correct_ce_outputs, redo_ce_plot
from coregistration.params import KariosParams

REPORT = """<table>
<tr><th>CE90</th><td>0.492</td></tr>
<tr><th>CE95</th><td>0.562</td></tr>
</table>"""


def kairos_percentile(values, fraction):
    """The CE percentile as KARIOS computes it (GeometricStat.compute_percentile)."""
    v = np.sort(values)
    p = fraction * len(v)
    k = int(p)
    return v[k - 1] + (v[k] - v[k - 1]) * (p - k)


class FixedStats:
    def compute_percentile(self, fraction, factor):
        return {0.9: 0.793, 0.95: 0.9}[fraction] * factor


def make_edge_dir(tmp_path, report=REPORT):
    edge_dir = tmp_path / "karios"
    edge_dir.mkdir()
    summary = {"statistics": {"mean_x": 0.1, "ce90": 0.49177, "ce95": 0.56234}, "other": 1}
    (edge_dir / "summary.json").write_text(json.dumps(summary))
    (edge_dir / "report.html").write_text(report)
    return edge_dir


def test_correct_ce_outputs_rewrites_the_summary_and_the_report(tmp_path):
    edge_dir = make_edge_dir(tmp_path)

    correct_ce_outputs(edge_dir, FixedStats(), 5.0, 10.0)

    summary = json.loads((edge_dir / "summary.json").read_text())
    assert summary["statistics"]["ce90"] == 0.793 and summary["statistics"]["ce95"] == 0.9
    assert summary["statistics"]["mean_x"] == 0.1 and summary["other"] == 1  # untouched
    assert summary["ce_pixel_size"]["x_res"] == 5.0 and summary["ce_pixel_size"]["y_res"] == 10.0
    html = (edge_dir / "report.html").read_text()
    assert "<tr><th>CE90</th><td>0.793</td></tr>" in html
    assert "<tr><th>CE95</th><td>0.900</td></tr>" in html
    assert not list(edge_dir.glob("*.tmp"))


def test_correct_ce_outputs_warns_if_the_report_has_no_ce_cells(tmp_path):
    edge_dir = make_edge_dir(tmp_path, report="<p>no table</p>")

    with pytest.warns(RuntimeWarning, match="CE90 not found"):
        correct_ce_outputs(edge_dir, FixedStats(), 5.0, 10.0)

    # the summary is still corrected
    assert json.loads((edge_dir / "summary.json").read_text())["statistics"]["ce90"] == 0.793


def test_redo_ce_plot_uses_the_pixel_size_of_each_axis(monkeypatch):
    rng = np.random.default_rng(0)
    points = pd.DataFrame(
        {"dx": rng.normal(0, 0.05, 500), "dy": rng.normal(0, 0.05, 500), "score": 0.9}
    )
    monitored = SimpleNamespace(x_res=5.0, y_res=-10.0, have_pixel_resolution=lambda: True)
    match_result = SimpleNamespace(
        monitored_image=monitored, reference_image=None, points=points.copy()
    )
    pc = KariosParams().processing_configuration
    api = SimpleNamespace(
        _processing_configuration=pc,
        _runtime_configuration=SimpleNamespace(title_prefix=None),
    )
    accuracy = SimpleNamespace(statistics=SimpleNamespace(total_pixel=1000))
    plotted = {}

    class StubPlot:
        def __init__(self, config, mon, ref, stats, factor, title):
            plotted["factor"] = factor

        def plot(self, path):
            pass

    monkeypatch.setattr(karios_run, "CircularErrorPlotNoPixelSize", StubPlot)

    stats = redo_ce_plot(api, match_result, accuracy, "unused.png")

    expected = np.sqrt((5.0 * points["dx"]) ** 2 + (10.0 * points["dy"]) ** 2)
    np.testing.assert_allclose(
        stats.compute_percentile(0.9, 1.0), kairos_percentile(expected.to_numpy(), 0.9)
    )
    # with the x pixel size for both axes (what KARIOS does), the CE90 is different
    wrong = np.sqrt((5.0 * points["dx"]) ** 2 + (5.0 * points["dy"]) ** 2)
    assert not np.isclose(stats.compute_percentile(0.9, 1.0), kairos_percentile(wrong.to_numpy(), 0.9))
    assert plotted["factor"] == 1.0  # the offsets are already in meters
    assert match_result.points["dx"].equals(points["dx"])  # the input is not modified
