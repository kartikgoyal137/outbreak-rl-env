import subprocess
import sys

from outbreak.bots import BOTS, ScriptBot, play_game
from outbreak.game import Game
from outbreak.gamelog import make_header
from outbreak.metrics import play_with_stats, summarise, sweep
from outbreak.model import Status
from outbreak.traits import TRAITS


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "outbreak", *args], capture_output=True, text=True, check=True
    ).stdout


def test_stats_fields():
    s = play_with_stats(ScriptBot(), 3, 0)
    assert s.seed == 3 and s.level == 0 and s.status in {x.value for x in Status}
    assert 1 <= s.turns <= 30 and 0.0 <= s.final_infected_share <= 1.0
    assert all(t in TRAITS for t in s.bought)


def test_parallel_equals_serial():
    a = sweep("random", [0, 5], list(range(4)), workers=1)
    b = sweep("random", [0, 5], list(range(4)), workers=2)
    assert a == b
    assert [(s.level, s.seed) for s in a] == [(lv, sd) for lv in (0, 5) for sd in range(4)]


def test_summarise_counts():
    rows = summarise(sweep("pass", [0], list(range(4))))
    assert rows[0]["level"] == 0 and rows[0]["games"] == 4 and rows[0]["wins"] == 0
    assert rows[0]["timeouts"] + rows[0]["cures"] + rows[0]["burnouts"] == 4


def test_cli_stats():
    out = run_cli("stats", "--bot", "pass", "--levels", "0", "--seeds", "2")
    assert out.strip().splitlines()[-1].split()[0] == "0"


def test_pass_bot_buys_nothing():
    assert play_with_stats(BOTS["pass"](0), 2, 0).bought == ()


def test_buy_then_end_turn_equals_step():
    a, b = Game.new(4, 9, 0), Game.new(4, 9, 0)
    a.world.pathogen.points = b.world.pathogen.points = 40.0
    ra = a.step(["severity_1", "nope", "land_1"])
    assert b.buy("severity_1") is None
    assert b.buy("nope") == "unknown_trait"
    assert b.buy("land_1") is None
    rb = b.end_turn()
    assert (ra.applied, ra.rejected, ra.status) == (rb.applied, rb.rejected, rb.status)
    assert a.world.pathogen.points == b.world.pathogen.points and a.world.day == b.world.day


def test_script_bot_sends_no_rejected_purchase_at_level_nine(tmp_path):
    from outbreak.gamelog import read_log

    p = tmp_path / "g.json"
    play_game(ScriptBot(), 2, 9, log_path=p)
    assert all(t["purchases"]["rejected"] == [] for t in read_log(p)["turns"])


def test_header_has_environment_version():
    import outbreak

    assert make_header(Game.new(1, 0, 0), "x")["env_version"] == outbreak.__version__


def test_seeded_infections_count_toward_income(two_regions):
    from outbreak.game import advance_day

    w = two_regions
    w.regions[0].infected, w.regions[0].healthy = 1_000_000, 0
    w.regions[0].ever_infected = True
    w.routes[0].exposure = 0.9
    w.pathogen.points = 0.0
    w.pathogen.income_mark = 10.0
    advance_day(w)
    expected_share = 10 / 2_000_000
    assert w.regions[1].infected >= 10
    assert w.pathogen.points >= 20.0 * expected_share + 1.5
