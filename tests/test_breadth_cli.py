"""Exercise the actual offline reporting CLI without any provider request."""

import json
import subprocess
import sys

from engine.breadth.runtime import ROOT, Store


def test_offline_report_cli_keeps_empty_study_incomplete(tmp_path):
    store = Store(tmp_path / "jobs.sqlite")
    store.close()
    (tmp_path / "grid.json").write_text("[]")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "engine.breadth.analyze",
            "--outdir",
            str(tmp_path),
            "--draws",
            "10",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads((tmp_path / "analysis.json").read_text())
    assert report["study"]["study_complete"] is False
    assert report["coverage"]["planned_model_jobs"] == 0
    assert (tmp_path / "analysis.md").exists()
