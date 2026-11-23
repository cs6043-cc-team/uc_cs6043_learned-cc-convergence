"""End-to-end: quick experiments + figures + CLI, on classic algorithms only."""

import json

from ccsim.cli import main
from ccsim.experiments import run_experiments
from ccsim.figures import Figures


def test_quick_experiments_and_figures(tmp_path):
    res, fig = tmp_path / "results", tmp_path / "figures"
    run_experiments(
        ["e1", "e3", "e4", "e5"],
        procs=1,
        quick=True,
        models_dir=str(tmp_path / "none"),
        traces_dir=str(tmp_path),
        results_dir=str(res),
    )
    summary = Figures(str(res), str(fig), str(tmp_path)).all()
    assert (fig / "e5_phase_plane.png").exists()
    assert summary["e4_same_jain"]["cubic"]["2"] > 0.9


def test_cli_sim(capsys):
    assert main(["sim", "--cc", "cubic", "vegas", "--duration", "30", "--stagger", "5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["flows"]) == 2
