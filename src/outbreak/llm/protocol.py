import json
import re

from outbreak.llm.session import PathogenSession

THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
ACTION_HINT = re.compile(r"""\{\s*["']?(tool|name|function|actions)["']?\s*:""")
OPENERS = re.compile(r"[\[{]")
NO_ACTION_NOTE = "You replied without an action, so your turn was passed."
UNREADABLE_NOTE = (
    "could not be read as JSON (check quotes, commas and braces); it and anything after it were not run."
)
MAX_ACTIONS_PER_REPLY = 30
MAX_SCAN_CHARS = 20_000
MAX_DECODE_ATTEMPTS = 3_000
ARG_KEYS = ("args", "arguments", "parameters")
_DECODER = json.JSONDecoder()

FORMAT_HELP = """HOW TO ACT
Write any reasoning first, then one JSON object per action, for example:
{"tool": "buy_trait", "args": {"trait_id": "sea_1"}}
{"tool": "end_turn"}
Several actions in one reply run in order. Anything after end_turn is ignored. A reply with no action passes your turn."""


def _as_actions(value: object) -> list[tuple[str, dict]]:
    if isinstance(value, list):
        return [action for item in value for action in _as_actions(item)]
    if not isinstance(value, dict):
        return []
    if isinstance(value.get("actions"), list):
        return _as_actions(value["actions"])
    if isinstance(value.get("function"), dict):
        return _as_actions(value["function"])
    name = value.get("tool", value.get("name"))
    if not isinstance(name, str) or not name:
        return []
    args = next((value[key] for key in ARG_KEYS if key in value), None)
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    if not isinstance(args, dict):
        args = {k: v for k, v in value.items() if k not in ("tool", "name", *ARG_KEYS)}
    return [(name, args)]


def _scan(text: str) -> tuple[list[tuple[str, dict] | None], int | None]:
    items: list[tuple[str, dict] | None] = []
    first: int | None = None
    index = 0
    attempts = 0
    while attempts < MAX_DECODE_ATTEMPTS:
        match = OPENERS.search(text, index)
        if match is None:
            break
        start = match.start()
        attempts += 1
        try:
            value, end = _DECODER.raw_decode(text, start)
        except RecursionError:
            break
        except ValueError:
            if ACTION_HINT.match(text, start):
                if first is None:
                    first = start
                items.append(None)
            index = start + 1
            continue
        found = _as_actions(value)
        if found and first is None:
            first = start
        items += found
        index = end
    return items, first


def _split(reply: object) -> tuple[list[tuple[str, dict] | None], str | None, bool]:
    if not isinstance(reply, str):
        return [], None, False
    thoughts = [t.strip() for t in THINK_BLOCK.findall(reply) if t.strip()]
    visible = THINK_BLOCK.sub("", reply)
    unclosed = visible.find("<think>")
    attempted = False
    if unclosed != -1:
        tail = visible[unclosed + len("<think>") :].strip()
        attempted = bool(ACTION_HINT.search(tail))
        if tail:
            thoughts.append(tail[:MAX_SCAN_CHARS])
        visible = visible[:unclosed]
    if len(visible) > MAX_SCAN_CHARS:
        visible = visible[-MAX_SCAN_CHARS:]
    items, first = _scan(visible)
    before = visible if first is None else visible[:first]
    before = before.replace("```json", "").replace("```", "").strip()
    reasoning = "\n".join(thoughts + ([before] if before else [])) or None
    return items, reasoning, attempted


def parse_actions(reply: object) -> list[tuple[str, dict]]:
    return [item for item in _split(reply)[0] if item is not None]


def step_text(session: PathogenSession, reply: object, max_actions: int = MAX_ACTIONS_PER_REPLY) -> str:
    if session.done:
        return session.call("end_turn")
    items, reasoning, attempted = _split(reply)
    text = reply if isinstance(reply, str) else None
    if not items:
        if attempted:
            return session.note_malformed(text)
        report = session.no_tool_call(text)
        return f"{NO_ACTION_NOTE}\n\n{report}"
    if items[0] is None:
        return session.note_malformed(text)
    session.note_reasoning(reasoning)
    outputs: list[str] = []
    for index, item in enumerate(items):
        remaining = len(items) - index
        if item is None:
            outputs.append(f"Action {index + 1} {UNREADABLE_NOTE}")
            session.note_malformed(text, quiet=True)
            break
        if index >= max_actions:
            outputs.append(f"{remaining} further actions were ignored (at most {max_actions} per reply).")
            break
        name, args = item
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
