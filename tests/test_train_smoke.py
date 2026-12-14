import sys
from pathlib import Path

import pytest

pytest.importorskip("sb3_contrib")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_agent  # noqa: E402
import train_ppo  # noqa: E402


def test_training_writes_a_model_and_progress(tmp_path, capsys):
    assert train_ppo.main(["--steps", "512", "--out", str(tmp_path), "--envs", "2"]) == 0
    assert (tmp_path / "model.zip").exists()
    rows = (tmp_path / "progress.csv").read_text().strip().splitlines()
    assert rows[0] == "steps,level,rolling_win_rate,episodes" and len(rows) >= 2
    capsys.readouterr()
    assert eval_agent.main(["--model", str(tmp_path / "model.zip"), "--levels", "0"]) == 0
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.split()[0] == "0" and line.endswith("/50")
