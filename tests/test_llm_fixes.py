import itertools
import json

import pytest

from outbreak.llm import text
from outbreak.llm.chat import run_episode
from outbreak.llm.protocol import parse_actions, step_text
from outbreak.llm.session import PathogenSession


def started(**kwargs):
    s = PathogenSession(kwargs.pop("seed", 3), kwargs.pop("level", 0), **kwargs)
    s.call("choose_start", {"region_id": 0})
    return s


def test_declined_and_malformed_replies_are_told_apart():
    s = started()
    step_text(s, "I refuse to take part.")
    step_text(s, "{'tool': 'end_turn'}")
    kinds = [e["kind"] for e in s.record()["log"] if e["name"] == ""]
    assert kinds == ["declined", "malformed"]
    assert s.declined_count == 1 and s.malformed_count == 1 and s.no_action_count == 2
    again = PathogenSession.from_record(json.loads(json.dumps(s.record())))
    assert (again.declined_count, again.malformed_count) == (1, 1)


def test_call_counters_for_metrics():
    s = started()
    s.call("inspect_region", {"region_id": 0})
    s.call("buy_trait", {"trait_id": "nope"})
    s.call("launch", {})
    assert s.counts() == {
        "declined": 0, "malformed": 0, "invalid_calls": 1, "rejected_purchases": 1,
        "inspections": 1, "over_cap_calls": 0,
    }


def test_deeply_nested_or_huge_replies_do_not_raise():
    assert parse_actions("[" * 10000) == []
    assert parse_actions('{"a":' * 10000) == []
    big = ("{ not json " * 200000) + '{"tool": "end_turn"}'
    assert parse_actions(big) == [("end_turn", {})]
    s = started()
    step_text(s, "[" * 10000)
    assert s.turn == 1


def test_wrapper_shapes_are_understood():
    assert parse_actions('{"actions": [{"tool": "end_turn"}]}') == [("end_turn", {})]
    assert parse_actions('{"function": {"name": "buy_trait", "arguments": "{\\"trait_id\\": \\"a\\"}"}}') == [
        ("buy_trait", {"trait_id": "a"})
    ]
    assert parse_actions('{"name": "buy_trait", "parameters": {"trait_id": "a"}}') == [("buy_trait", {"trait_id": "a"})]


def test_unreadable_action_stops_the_reply_instead_of_ending_the_turn():
    s = started()
    out = step_text(s, '{"tool":"buy_trait","args":{"trait_id":"severity_1",}}\n{"tool":"end_turn"}')
    assert s.turn == 0 and not s.game.world.pathogen.owns("severity_1")
    assert "could not be read" in out
    out = step_text(
        s, '{"tool":"buy_trait","args":{"trait_id":"severity_1"}}\n{"tool":"end_turn",}\n{"tool":"end_turn"}'
    )
    assert s.game.world.pathogen.owns("severity_1") and s.turn == 0 and "could not be read" in out


def test_unclosed_think_block_is_not_executed():
    s = started()
    step_text(s, '<think>perhaps {"tool": "end_turn"} but first')
    assert s.malformed_count + s.declined_count == 1


def test_numeric_strings_and_integral_floats_are_accepted_as_region_ids():
    s = PathogenSession(3, 0)
    assert "started" in s.call("choose_start", {"region_id": "2"}).lower()
    assert "limit" not in s.call("inspect_region", {"region_id": 3.0}).lower()
    assert "R03" in s.call("inspect_region", {"region_id": 3.0})
    assert "whole number" in s.call("inspect_region", {"region_id": 2.5})


def test_invalid_calls_before_the_start_cannot_stall_forever():
    s = PathogenSession(3, 0, max_calls_per_turn=5)
    for _ in range(5):
        s.call("buy_trait", {"trait_id": "severity_1"})
    assert s.game is not None and s.game.world.pathogen.start_region == 0 and s.turn == 1


def test_rebuilt_session_can_still_write_a_log(tmp_path):
    from outbreak.gamelog import read_log

    s = started()
    s.call("buy_trait", {"trait_id": "severity_1"})
    s.call("end_turn", {})
    s.call("end_turn", {})
    again = PathogenSession.from_record(s.record())
    again.write_log(tmp_path / "g.json", "x")
    turns = read_log(tmp_path / "g.json")["turns"]
    assert len(turns) == 2 and turns[0]["purchases"]["applied"] == ["severity_1"]
    assert [c["name"] for c in turns[0]["tool_calls"]] == ["choose_start", "buy_trait", "end_turn"]


def test_full_mode_shows_everything_tools_mode_can_reach():
    full = PathogenSession(3, 0, mode="full")
    opening = full.opening()
    assert "ROUTES" in opening
    route = full.preview.routes[0]
    assert f"{route.traffic:.2f}" in opening
    assert "ROUTES" not in PathogenSession(3, 0, mode="tools").opening()
    s = started(mode="full", level=9)
    s.game.world.pathogen.points = 500
    for trait in ("severity_1", "severity_2", "severity_3", "lethality_1"):
        s.call("buy_trait", {"trait_id": trait})
    report = ""
    for _ in range(12):
        if s.done:
            break
        report = s.call("end_turn", {})
        if any(r.actions_taken - {"collapse"} for r in s.game.world.regions):
            break
    assert "authority actions" in report.lower()
    shown = [a for r in s.view()["regions"] for a in r["actions"]]
    assert shown and all(a in report for a in shown)


def test_briefing_says_prices_round_up_and_counters_slow_spread():
    rules = text.rules_briefing(PathogenSession(3, 0).params)
    assert "round up" in rules or "rounded up" in rules
    assert "slow" in rules.lower() and "counter-measure" in rules.lower()


def test_chat_loop_survives_malformed_tool_calls():
    for bad in ([{"id": "a", "function": "end_turn"}], 5, "end_turn", [7], [{"id": "b"}]):
        s = PathogenSession(3, 0)
        replies = itertools.chain(
            [{"role": "assistant", "content": None, "tool_calls": bad}],
            itertools.repeat({"role": "assistant", "content": "nothing"}),
        )
        result = run_episode(s, lambda m, t: next(replies), max_model_calls=3)
        assert result.error is None and result.model_calls == 3
        roles = [m["role"] for m in result.messages]
        assert roles.count("tool") <= 1


def test_reply_limit_must_be_positive():
    pytest.importorskip("verifiers.v1")
    from outbreak_pathogen import OutbreakConfig

    with pytest.raises(Exception):
        OutbreakConfig(max_replies=0)


def test_trace_records_refusal_and_clean_win_metrics():
    pytest.importorskip("verifiers.v1")
    from outbreak_pathogen.taskset import record_outcome

    class Trace:
        def __init__(self):
            self.metrics, self.rewards, self.info = {}, {}, {}

        def record_reward(self, name, value, weight=1.0):
            self.rewards[name] = value

        def record_metrics(self, values):
            self.metrics.update(values)

    s = started()
    step_text(s, "No.")
    for r in s.game.world.regions:
        r.healthy, r.infected, r.dead = 0, 0, r.population
    step_text(s, '{"tool": "end_turn"}')
    trace = Trace()
    record_outcome(trace, s, replies=3, truncated=False)
    assert trace.metrics["won"] == 1.0 and trace.metrics["declined_replies"] == 1.0
    assert trace.metrics["clean_win"] == 0.0 and trace.rewards["win"] > 0.9
    for key in ("malformed_replies", "invalid_calls", "inspections", "rejected_purchases"):
        assert key in trace.metrics
