import json

import pytest

from conftest import world_fingerprint
from outbreak.llm.session import INSPECTION_TOOLS, PathogenSession
from outbreak.traits import TRAITS


def started(mode="tools", level=0, seed=3, **kwargs):
    s = PathogenSession(seed, level, mode=mode, **kwargs)
    s.call("choose_start", {"region_id": 0})
    return s


def test_opening_has_rules_map_and_no_hidden_numbers():
    s = PathogenSession(3, 9)
    text = s.opening()
    assert "choose_start" in text and "R00" in text
    for trait in TRAITS.values():
        assert trait.id in text
    for hidden in (
        "surveillance_growth", "research_speed", "closure_air", "reaction_delay",
        "counter_strength", "cost_inflation", "labs",
    ):
        assert hidden not in text
    assert "level" not in text.lower() and "seed" not in text.lower()


def test_tools_differ_by_mode():
    tool_names = {t["function"]["name"] for t in PathogenSession(3, 0, mode="tools").tools()}
    full_names = {t["function"]["name"] for t in PathogenSession(3, 0, mode="full").tools()}
    assert set(INSPECTION_TOOLS) <= tool_names
    assert full_names == {"choose_start", "buy_trait", "end_turn"}
    for tool in PathogenSession(3, 0).tools():
        json.dumps(tool)
        assert tool["type"] == "function" and "parameters" in tool["function"]


def test_must_choose_a_start_before_anything_else():
    s = PathogenSession(3, 0)
    out = s.call("buy_trait", {"trait_id": "severity_1"})
    assert "choose_start" in out and s.game is None
    assert "started" in s.call("choose_start", {"region_id": 2}).lower()
    assert s.game.world.pathogen.start_region == 2
    assert "already" in s.call("choose_start", {"region_id": 4}).lower()


def test_bad_start_region_is_reported_not_raised():
    s = PathogenSession(3, 0)
    out = s.call("choose_start", {"region_id": 999})
    assert s.game is None and "region" in out.lower()
    out = s.call("choose_start", {"region": "north"})
    assert s.game is None and "region_id" in out


def test_buy_and_end_turn():
    s = started()
    assert "bought" in s.call("buy_trait", {"trait_id": "severity_1"}).lower()
    out = s.call("buy_trait", {"trait_id": "severity_1"})
    assert "already_owned" in out
    summary = s.call("end_turn", {})
    assert s.game.world.turn == 1 and "Turn 1" in summary
    assert s.record()["turns"] == [["severity_1"]]


def test_inspection_cap_is_per_turn_and_does_not_consume_the_turn():
    s = started(inspection_cap=3)
    for _ in range(3):
        assert "limit" not in s.call("inspect_region", {"region_id": 0}).lower()
    over = s.call("trait_shop", {})
    assert "limit" in over.lower() and s.game.world.turn == 0
    s.call("end_turn", {})
    assert "limit" not in s.call("trait_shop", {}).lower()


def test_full_mode_has_no_inspection_and_reports_everything():
    s = started(mode="full")
    assert "not available" in s.call("inspect_region", {"region_id": 0}).lower()
    report = s.call("end_turn", {})
    for region in s.game.world.regions:
        assert region.name in report
    assert "severity_1" in report


def test_inspection_tools_return_only_seat_visible_information():
    s = started(level=9)
    s.game.world.pathogen.points = 500
    for trait in ("severity_1", "severity_2", "severity_3", "lethality_1"):
        s.call("buy_trait", {"trait_id": trait})
    outputs = []
    for _ in range(14):
        if s.done:
            break
        outputs += [
            s.call("list_regions", {"filter": "all"}),
            s.call("route_status", {"region_id": 0}),
            s.call("owned_traits", {}),
        ]
        outputs.append(s.call("end_turn", {}))
    text = "\n".join(outputs)
    for hidden in ("labs_active", "labs_max", "exposure", "suppression", "pending", "fund:"):
        assert hidden not in text


def test_unknown_tool_and_bad_arguments_are_reported():
    s = started()
    assert "unknown tool" in s.call("launch", {}).lower()
    assert "trait_id" in s.call("buy_trait", {})
    assert "trait_id" in s.call("buy_trait", "severity_1")
    assert s.call("buy_trait", '{"trait_id": "severity_1"}').lower().startswith("bought")


def test_no_tool_call_counts_as_a_pass_and_is_logged():
    s = started()
    s.no_tool_call("I would rather not.")
    assert s.game.world.turn == 1
    kinds = [entry["kind"] for entry in s.record()["log"]]
    assert kinds.count("no_action") == 1
    assert s.no_action_count == 1


def test_no_tool_call_before_start_picks_region_zero():
    s = PathogenSession(3, 0)
    s.no_tool_call("no")
    assert s.game.world.pathogen.start_region == 0 and s.no_action_count == 1


def test_too_many_calls_in_one_turn_ends_the_turn():
    s = started(max_calls_per_turn=5)
    for _ in range(5):
        s.call("buy_trait", {"trait_id": "nope"})
    assert s.game.world.turn == 1


def test_session_can_be_rebuilt_from_its_record():
    s = started(level=4)
    s.call("buy_trait", {"trait_id": "severity_1"})
    s.call("end_turn", {})
    s.call("inspect_region", {"region_id": 1})
    s.call("buy_trait", {"trait_id": "land_1"})
    record = json.loads(json.dumps(s.record()))
    again = PathogenSession.from_record(record)
    assert world_fingerprint(again.game.world) == world_fingerprint(s.game.world)
    assert again.record() == s.record()
    assert "limit" not in again.call("trait_shop", {}).lower()
    again.call("trait_shop", {})
    assert "limit" in again.call("trait_shop", {}).lower()


def test_finished_game_reports_result_and_reward():
    s = started()
    for r in s.game.world.regions:
        r.healthy, r.infected, r.dead = 0, 0, r.population
    out = s.call("end_turn", {})
    assert s.done and "won" in out.lower() and 0.9 < s.reward() <= 1.0
    assert "over" in s.call("end_turn", {}).lower()
    lost = started()
    while not lost.done:
        lost.call("end_turn", {})
    assert lost.reward() == 0.0 and lost.status != "won"


def test_turn_extras_carry_tool_calls_for_the_game_log():
    s = started()
    s.note_reasoning("spread first")
    s.call("inspect_region", {"region_id": 0})
    s.call("buy_trait", {"trait_id": "severity_1"})
    s.call("end_turn", {})
    turn = s.turn_log[0]
    assert turn["turn"] == 1 and turn["reasoning"] == "spread first"
    assert [c["name"] for c in turn["tool_calls"]] == [
        "choose_start", "inspect_region", "buy_trait", "end_turn",
    ]
    assert all(c["turn"] == 0 for c in turn["tool_calls"])
    assert turn["purchases"]["applied"] == ["severity_1"] and "summary" in turn
