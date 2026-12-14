import subprocess
import sys

import pytest

from outbreak.bots import RandomBot, ScriptBot, play_game
from outbreak.gamelog import read_log
from outbreak.model import Status


def test_bots_are_deterministic():
    assert play_game(RandomBot(4), 6, 1) == play_game(RandomBot(4), 6, 1)
    assert play_game(ScriptBot(), 6, 1) == play_game(ScriptBot(), 6, 1)


def test_script_bot_buys_no_harm_before_full_spread(tmp_path):
    p = tmp_path / "g.json"
    play_game(ScriptBot(), 6, 0, log_path=p)
    turns = read_log(p)["turns"]
    bought = [x for t in turns for x in t["purchases"]["applied"]]
    assert bought
    previous_infected = 1
    for t in turns:
        if previous_infected < len(t["view"]["regions"]):
            assert not any(x.startswith(("severity", "lethality")) for x in t["purchases"]["applied"])
        previous_infected = t["view"]["world"]["regions_infected"]


def test_script_bot_never_sends_a_rejected_purchase(tmp_path):
    p = tmp_path / "g.json"
    play_game(ScriptBot(), 2, 3, log_path=p)
    assert all(t["purchases"]["rejected"] == [] for t in read_log(p)["turns"])


def test_random_bot_buys_things(tmp_path):
    p = tmp_path / "g.json"
    play_game(RandomBot(0), 2, 0, log_path=p)
    assert any(t["purchases"]["applied"] for t in read_log(p)["turns"])


@pytest.mark.parametrize("bot", [RandomBot(0), ScriptBot()], ids=["random", "script"])
def test_bots_finish_games_on_every_level(bot):
    for level in range(10):
        assert play_game(bot, seed=level, level=level) is not Status.RUNNING


def test_cli_play(tmp_path):
    out = subprocess.run(
        [sys.executable, "-m", "outbreak", "play", "--bot", "script", "--seed", "1",
         "--level", "0", "--out", str(tmp_path / "g.json")],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    assert out[0] in {s.value for s in Status} and (tmp_path / "g.json").exists()


def test_cli_sweep():
    lines = subprocess.run(
        [sys.executable, "-m", "outbreak", "sweep", "--bot", "random", "--levels", "0-1", "--seeds", "2"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()
    assert [line.split()[0] for line in lines] == ["0", "1"]
    assert all(line.split()[1].endswith("/2") for line in lines)


def test_cli_rejects_bad_level():
    result = subprocess.run(
        [sys.executable, "-m", "outbreak", "play", "--bot", "random", "--seed", "1", "--level", "42"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0 and "level" in result.stderr.lower()
    assert "Traceback" not in result.stderr
