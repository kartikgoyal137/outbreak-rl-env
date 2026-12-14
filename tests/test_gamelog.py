import json

import pytest

from outbreak.bots import RandomBot, play_game
from outbreak.game import Game
from outbreak.gamelog import make_header, read_log, record_turn, world_to_dict


def test_log_round_trip(tmp_path):
    p = tmp_path / "g.json"
    status = play_game(RandomBot(1), seed=3, level=2, log_path=p)
    log = read_log(p)
    assert log["header"]["log_version"] == 1
    assert log["header"]["seed"] == 3 and log["header"]["level"] == 2
    assert log["header"]["player"] == "random"
    assert log["turns"][-1]["status"] == status.value
    assert [t["turn"] for t in log["turns"]] == list(range(1, len(log["turns"]) + 1))
    assert set(log["turns"][0]) >= {
        "true_state", "view", "purchases", "events", "summary", "tool_calls", "reasoning",
    }


def test_true_state_has_hidden_fields_and_view_does_not(tmp_path):
    p = tmp_path / "g.json"
    play_game(RandomBot(1), 3, 2, log_path=p)
    t = read_log(p)["turns"][0]
    assert "labs_active" in t["true_state"]["regions"][0]
    assert "labs_active" not in t["view"]["regions"][0]
    assert "pending" in t["true_state"]["authority"]


def test_world_to_dict_is_plain_json():
    g = Game.new(4, 9, 0)
    g.world.pathogen.points = 500
    g.step(["severity_1", "severity_2", "lethality_1"])
    for _ in range(5):
        g.step([])
    d = world_to_dict(g.world)
    assert json.loads(json.dumps(d)) == d
    assert "rng" not in d


def test_header_carries_map_and_parameters():
    g = Game.new(4, 9, 0)
    h = make_header(g, "someone")
    assert h["start_region"] == 0 and h["level_params"]["index"] == 9
    assert len(h["map"]["regions"]) == len(g.world.regions)
    assert len(h["map"]["routes"]) == len(g.world.routes)
    assert h["params"]["turn_days"] == 12


def test_extras_fill_the_model_fields():
    g = Game.new(4, 2, 0)
    r = g.step([])
    t = record_turn(g, r, extras={"summary": "s", "tool_calls": [{"name": "x"}], "reasoning": "why"})
    assert (t["summary"], t["reasoning"], t["tool_calls"]) == ("s", "why", [{"name": "x"}])
    assert record_turn(g, r)["summary"] is None


def test_wrong_version_rejected(tmp_path):
    p = tmp_path / "g.json"
    p.write_text('{"header": {"log_version": 99}, "turns": []}')
    with pytest.raises(ValueError):
        read_log(p)
