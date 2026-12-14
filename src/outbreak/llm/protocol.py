import json
import re

from outbreak.llm.session import PathogenSession

THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
NO_ACTION_NOTE = "You replied without an action, so your turn was passed."
MAX_ACTIONS_PER_REPLY = 30
_DECODER = json.JSONDecoder()

FORMAT_HELP = """HOW TO ACT
Write any reasoning first, then one JSON object per action, for example:
{"tool": "buy_trait", "args": {"trait_id": "sea_1"}}
{"tool": "end_turn"}
Several actions in one reply run in order. Anything after end_turn is ignored. A reply with no action passes your turn."""


def _as_action(value: object) -> tuple[str, dict] | None:
    if not isinstance(value, dict):
        return None
    name = value.get("tool", value.get("name"))
    if not isinstance(name, str) or not name:
        return None
    args = value.get("args", value.get("arguments"))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    if not isinstance(args, dict):
        args = {k: v for k, v in value.items() if k not in ("tool", "name", "args", "arguments")}
    return name, args


def _scan(text: str) -> tuple[list[tuple[str, dict]], int | None]:
    actions: list[tuple[str, dict]] = []
    first: int | None = None
    index = 0
    while index < len(text):
        if text[index] not in "{[":
            index += 1
            continue
        try:
            value, end = _DECODER.raw_decode(text, index)
        except ValueError:
            index += 1
            continue
        found = [a for a in (_as_action(v) for v in (value if isinstance(value, list) else [value])) if a]
        if found and first is None:
            first = index
        actions += found
        index = end
    return actions, first


def _split(reply: object) -> tuple[list[tuple[str, dict]], str | None]:
    if not isinstance(reply, str):
        return [], None
    thoughts = [t.strip() for t in THINK_BLOCK.findall(reply) if t.strip()]
    visible = THINK_BLOCK.sub("", reply)
    actions, first = _scan(visible)
    before = visible if first is None else visible[:first]
    before = before.replace("```json", "").replace("```", "").strip()
    reasoning = "\n".join(thoughts + ([before] if before else [])) or None
    return actions, reasoning


def parse_actions(reply: object) -> list[tuple[str, dict]]:
    return _split(reply)[0]


def step_text(session: PathogenSession, reply: object, max_actions: int = MAX_ACTIONS_PER_REPLY) -> str:
    if session.done:
        return session.call("end_turn")
    actions, reasoning = _split(reply)
    if not actions:
        report = session.no_tool_call(reply if isinstance(reply, str) else None)
        return f"{NO_ACTION_NOTE}\n\n{report}"
    session.note_reasoning(reasoning)
    outputs: list[str] = []
    for index, (name, args) in enumerate(actions):
        remaining = len(actions) - index
        if index >= max_actions:
            outputs.append(f"{remaining} further actions were ignored (at most {max_actions} per reply).")
            break
        turn_before = session.turn
        outputs.append(f"[{name}] {session.call(name, args)}")
        if session.done:
            break
        if session.turn != turn_before and remaining > 1:
            outputs.append(f"{remaining - 1} actions after the turn ended were ignored; send them in your next reply.")
            break
    return "\n\n".join(outputs)


def _tool_line(tool: dict) -> str:
    function = tool["function"]
    properties = function["parameters"].get("properties", {})
    parts = []
    for key, spec in properties.items():
        choices = spec.get("enum")
        parts.append(f"{key}: {' | '.join(choices) if choices else spec.get('type', 'value')}")
    return f"- {function['name']}({', '.join(parts)}): {function['description']}"


def text_opening(session: PathogenSession) -> str:
    tools = "\n".join(_tool_line(tool) for tool in session.tools())
    return f"{session.opening()}\n{FORMAT_HELP}\n\nTOOLS\n{tools}\n"
