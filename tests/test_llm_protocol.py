from outbreak.llm.protocol import parse_actions, step_text, text_opening
from outbreak.llm.session import PathogenSession


def test_parses_one_action_after_reasoning():
    reply = 'The hub looks best.\n{"tool": "choose_start", "args": {"region_id": 4}}'
    assert parse_actions(reply) == [("choose_start", {"region_id": 4})]


def test_parses_several_actions_fenced_or_inline():
    reply = (
        "Plan: buy then end.\n```json\n"
        '{"tool": "buy_trait", "args": {"trait_id": "sea_1"}}\n'
        '{"tool": "end_turn"}\n```'
    )
    assert parse_actions(reply) == [("buy_trait", {"trait_id": "sea_1"}), ("end_turn", {})]


def test_accepts_common_variants():
    assert parse_actions('{"tool": "buy_trait", "arguments": {"trait_id": "a"}}') == [("buy_trait", {"trait_id": "a"})]
    assert parse_actions('{"tool": "inspect_region", "region_id": 2}') == [("inspect_region", {"region_id": 2})]
    assert parse_actions('{"name": "end_turn", "args": {}}') == [("end_turn", {})]
    assert parse_actions('[{"tool": "end_turn"}]') == [("end_turn", {})]


def test_ignores_braces_that_are_not_actions():
    assert parse_actions("I think {this} is fine and {\"x\": 1} too.") == []
    assert parse_actions("") == [] and parse_actions(None) == []


def test_thinking_block_is_not_parsed_for_actions():
    reply = '<think>maybe {"tool": "end_turn"} later</think>{"tool": "choose_start", "args": {"region_id": 1}}'
    assert parse_actions(reply) == [("choose_start", {"region_id": 1})]


def test_nested_json_and_strings_with_braces():
    reply = '{"tool": "buy_trait", "args": {"trait_id": "sea_1", "note": "a } brace"}}'
    assert parse_actions(reply) == [("buy_trait", {"trait_id": "sea_1", "note": "a } brace"})]


def test_step_text_runs_actions_in_order_and_stops_at_end_turn():
    s = PathogenSession(3, 0)
    out = step_text(
        s,
        'Go.\n{"tool": "choose_start", "args": {"region_id": 0}}\n'
        '{"tool": "buy_trait", "args": {"trait_id": "severity_1"}}\n{"tool": "end_turn"}\n'
        '{"tool": "buy_trait", "args": {"trait_id": "land_1"}}',
    )
    assert s.game.world.turn == 1 and s.game.world.pathogen.owns("severity_1")
    assert not s.game.world.pathogen.owns("land_1")
    assert "Turn 1" in out and "ignored" in out.lower()
    assert s.turn_log[0]["reasoning"] == "Go."


def test_step_text_without_an_action_is_a_pass():
    s = PathogenSession(3, 0)
    out = step_text(s, "I will not play this.")
    assert s.no_action_count == 1 and s.game.world.turn == 1
    assert "without" in out.lower() and "Turn 1" in out


def test_step_text_after_the_game_is_over():
    s = PathogenSession(3, 0)
    step_text(s, '{"tool": "choose_start", "args": {"region_id": 0}}')
    while not s.done:
        step_text(s, '{"tool": "end_turn"}')
    assert "over" in step_text(s, '{"tool": "end_turn"}').lower()


def test_action_cap_per_reply():
    s = PathogenSession(3, 0)
    step_text(s, '{"tool": "choose_start", "args": {"region_id": 0}}')
    reply = "\n".join('{"tool": "trait_shop"}' for _ in range(50))
    out = step_text(s, reply, max_actions=5)
    assert len([e for e in s.record()["log"] if e["name"] == "trait_shop"]) == 5
    assert "ignored" in out.lower()


def test_text_opening_documents_every_tool_and_the_format():
    for mode in ("tools", "full"):
        s = PathogenSession(3, 0, mode=mode)
        text = text_opening(s)
        for tool in s.tools():
            assert tool["function"]["name"] in text
        assert '{"tool"' in text
        assert "level" not in text.lower() and "seed" not in text.lower()
