import json
from pathlib import Path

from outbreak.game import Game
from outbreak.gamelog import make_header, record_turn, write_log
from outbreak.llm import text
from outbreak.model import Status
from outbreak.params import DEFAULT_PARAMS, Params, make_level
from outbreak.view import seat_view

MODES = ("tools", "full")
INSPECTION_TOOLS = ("inspect_region", "list_regions", "owned_traits", "trait_shop", "route_status")
REGION_FILTERS = ("all", "infected", "uninfected", "closed", "collapsed")


def _tool(name: str, description: str, properties: dict | None = None, required: tuple[str, ...] = ()) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


REGION_ID = {"region_id": {"type": "integer", "description": "Region id from the map table."}}

ACTION_TOOLS = [
    _tool("choose_start", "Choose the region where the outbreak begins. Only before the first turn.", REGION_ID, ("region_id",)),
    _tool(
        "buy_trait",
        "Buy one trait with your points. Takes effect over the following days.",
        {"trait_id": {"type": "string", "description": "A trait_id from the trait table."}},
        ("trait_id",),
    ),
    _tool("end_turn", "End your turn. The simulation advances and you receive the next report."),
]

INSPECTION_SPECS = [
    _tool("inspect_region", "Detailed state of one region. Uses one inspection.", REGION_ID, ("region_id",)),
    _tool(
        "list_regions",
        "Infected share, dead share and border state of regions matching a filter. Uses one inspection.",
        {"filter": {"type": "string", "enum": list(REGION_FILTERS)}},
        ("filter",),
    ),
    _tool("owned_traits", "Your traits and current statistics. Uses one inspection."),
    _tool("trait_shop", "Current prices of traits you do not own. Uses one inspection."),
    _tool("route_status", "Routes into and out of one region, with traffic and open or closed state. Uses one inspection.", REGION_ID, ("region_id",)),
]


class PathogenSession:
    def __init__(
        self,
        map_seed: int,
        level: int,
        mode: str = "tools",
        inspection_cap: int = 3,
        max_calls_per_turn: int = 40,
        params: Params = DEFAULT_PARAMS,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.map_seed = int(map_seed)
        self.level = make_level(level).index
        self.mode = mode
        self.inspection_cap = max(0, int(inspection_cap))
        self.max_calls_per_turn = max(1, int(max_calls_per_turn))
        self.params = params
        self.preview = Game.preview(self.map_seed, self.level, params)
        self.game: Game | None = None
        self.inspections_used = 0
        self.calls_this_turn = 0
        self.declined_count = 0
        self.malformed_count = 0
        self.turn_log: list[dict] = []
        self._log: list[dict] = []
        self._turns: list[list[str]] = []
        self._current: list[str] = []
        self._turn_calls: list[dict] = []
        self._reasoning: list[str] = []

    @classmethod
    def from_record(cls, record: dict, params: Params = DEFAULT_PARAMS) -> "PathogenSession":
        session = cls(
            record["map_seed"],
            record["level"],
            mode=record["mode"],
            inspection_cap=record["inspection_cap"],
            max_calls_per_turn=record["max_calls_per_turn"],
            params=params,
        )
        log = [dict(entry) for entry in record["log"]]
        if record["start_region"] is not None:
            session.game = Game.new(session.map_seed, session.level, record["start_region"], params)
            for number, purchases in enumerate(record["turns"]):
                for trait in purchases:
                    session.game.buy(trait)
                result = session.game.end_turn()
                session.turn_log.append(
                    record_turn(
                        session.game,
                        result,
                        extras={
                            "summary": None,
                            "tool_calls": [entry for entry in log if entry["turn"] == number],
                            "reasoning": None,
                        },
                    )
                )
            for trait in record["current"]:
                session.game.buy(trait)
        session._turns = [list(p) for p in record["turns"]]
        session._current = list(record["current"])
        session.inspections_used = record["inspections_used"]
        session.calls_this_turn = record["calls_this_turn"]
        session.declined_count = record["declined_count"]
        session.malformed_count = record["malformed_count"]
        session._log = log
        session._turn_calls = [entry for entry in log if entry["turn"] == session.turn]
        return session

    def record(self) -> dict:
        return {
            "map_seed": self.map_seed,
            "level": self.level,
            "mode": self.mode,
            "inspection_cap": self.inspection_cap,
            "max_calls_per_turn": self.max_calls_per_turn,
            "start_region": None if self.game is None else self.game.world.pathogen.start_region,
            "turns": [list(p) for p in self._turns],
            "current": list(self._current),
            "inspections_used": self.inspections_used,
            "calls_this_turn": self.calls_this_turn,
            "declined_count": self.declined_count,
            "malformed_count": self.malformed_count,
            "log": [dict(entry) for entry in self._log],
        }

    @property
    def no_action_count(self) -> int:
        return self.declined_count + self.malformed_count

    def counts(self) -> dict[str, int]:
        kinds = [entry["kind"] for entry in self._log]
        return {
            "declined": self.declined_count,
            "malformed": self.malformed_count,
            "invalid_calls": kinds.count("invalid"),
            "rejected_purchases": kinds.count("rejected"),
            "inspections": kinds.count("inspection"),
            "over_cap_calls": kinds.count("over_cap"),
        }

    @property
    def done(self) -> bool:
        return self.game is not None and self.game.done

    @property
    def status(self) -> str:
        return "not_started" if self.game is None else self.game.world.status.value

    def reward(self) -> float:
        if self.game is None or self.game.world.status is not Status.WON:
            return 0.0
        world = self.game.world
        turns_left = max(0, self.params.max_turns - world.turn)
        return 0.9 + 0.1 * turns_left / self.params.max_turns

    def view(self) -> dict:
        world = self.preview if self.game is None else self.game.world
        return seat_view(world, "pathogen")

    def tools(self) -> list[dict]:
        if self.mode == "full":
            return list(ACTION_TOOLS)
        return list(ACTION_TOOLS) + list(INSPECTION_SPECS)

    def opening(self) -> str:
        if self.mode == "tools":
            how = (
                f"Each turn you receive a short report. For detail, use the inspection tools; "
                f"you may make at most {self.inspection_cap} inspections per turn."
            )
        else:
            how = "Each turn you receive a full report of everything you are allowed to see."
        return (
            f"{text.rules_briefing(self.params)}\n"
            f"HOW TO PLAY\n{how}\n"
            "Act only through the tools: buy_trait as many times as you can afford, then end_turn.\n"
            "First, call choose_start with the id of the region where the outbreak begins.\n\n"
            f"MAP\n{text.map_overview(self.view())}\n"
            + (f"\nROUTES\n{text.route_table(self.view())}\n" if self.mode == "full" else "")
        )

    def write_log(self, path: str | Path, player: str) -> None:
        if self.game is None:
            raise ValueError("no game has started, so there is nothing to log")
        header = make_header(self.game, player)
        header.update(
            mode=self.mode,
            inspection_cap=self.inspection_cap,
            no_action_count=self.no_action_count,
            counts=self.counts(),
            reward=self.reward(),
            status=self.status,
        )
        write_log(path, header, self.turn_log)

    def note_reasoning(self, reasoning: str | None) -> None:
        if reasoning:
            self._reasoning.append(str(reasoning))

    @property
    def turn(self) -> int:
        return 0 if self.game is None else self.game.world.turn

    def _turn_number(self) -> int:
        return self.turn

    def _entry(self, name: str, args: object, kind: str, ok: bool) -> None:
        entry = {"turn": self._turn_number(), "name": name, "args": args, "kind": kind, "ok": ok}
        self._log.append(entry)
        self._turn_calls.append(entry)

    @staticmethod
    def _parse(args: object) -> dict | None:
        if args is None or args == "":
            return {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None
        return args if isinstance(args, dict) else None

    def _region_id(self, args: dict) -> int | str:
        value = args.get("region_id")
        count = len(self.preview.regions)
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            value = int(value.strip())
        elif isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            return f"region_id must be a whole number from 0 to {count - 1}."
        if not 0 <= value < count:
            return f"There is no region {value}; region_id must be from 0 to {count - 1}."
        return value

    def _game_over_text(self) -> str:
        reasons = {
            "won": "You won: the whole population was eliminated before the cure.",
            "lost_cure": "You lost: the cure was completed.",
            "lost_burnout": "You lost: no infected hosts remain and some people are still healthy.",
            "lost_timeout": "You lost: the turn limit was reached.",
        }
        return f"The game is over. {reasons.get(self.status, '')}".strip()

    def _report(self) -> str:
        view = self.view()
        body = text.full_report(view) if self.mode == "full" else text.turn_summary(view)
        if self.done:
            return f"{body}\n\n{self._game_over_text()}"
        return body

    def _end_turn(self) -> str:
        result = self.game.end_turn()
        self._turns.append(list(self._current))
        self._current = []
        report = self._report()
        self.turn_log.append(
            record_turn(
                self.game,
                result,
                extras={
                    "summary": report,
                    "tool_calls": self._turn_calls,
                    "reasoning": "\n".join(self._reasoning) or None,
                },
            )
        )
        self._turn_calls = []
        self._reasoning = []
        self.inspections_used = 0
        self.calls_this_turn = 0
        return report

    def _start(self, region_id: int) -> None:
        self.game = Game.new(self.map_seed, self.level, region_id, self.params)
        self.calls_this_turn = 0

    def no_tool_call(self, reply: str | None = None, kind: str = "declined") -> str:
        if self.done:
            return self._game_over_text()
        if kind == "malformed":
            self.malformed_count += 1
        else:
            kind = "declined"
            self.declined_count += 1
        self._entry("", {"reply": (reply or "")[:4000]}, kind, False)
        if self.game is None:
            self._start(0)
        return self._end_turn()

    def note_malformed(self, reply: str | None = None, quiet: bool = False) -> str:
        if self.done:
            return self._game_over_text()
        self.malformed_count += 1
        self._entry("", {"reply": (reply or "")[:4000]}, "malformed", False)
        message = (
            "Your action could not be read as JSON, so nothing was run. "
            'Use double quotes and no trailing commas, for example {"tool": "end_turn"}.'
        )
        if quiet:
            return message
        return f"{message}{self._after_call()}"

    def _after_call(self) -> str:
        self.calls_this_turn += 1
        if self.calls_this_turn < self.max_calls_per_turn or self.done:
            return ""
        if self.game is None:
            self._start(0)
            note = "Too many calls without choosing a start; the outbreak was started in region 0 and the turn ended."
        else:
            note = "Too many calls this turn; the turn was ended for you."
        return f"\n\n{note}\n{self._end_turn()}"

    def _inspect(self, name: str, args: dict) -> tuple[str, str, bool]:
        if self.mode == "full":
            return "Inspection tools are not available in this mode; the report already contains everything visible.", "invalid", False
        target: int | None = None
        if name in ("inspect_region", "route_status"):
            parsed = self._region_id(args)
            if isinstance(parsed, str):
                return parsed, "invalid", False
            target = parsed
        if name == "list_regions" and args.get("filter") not in REGION_FILTERS:
            return f"filter must be one of {', '.join(REGION_FILTERS)}.", "invalid", False
        if self.inspections_used >= self.inspection_cap:
            return (
                f"Inspection limit reached ({self.inspection_cap} per turn). "
                "Buy traits or call end_turn; inspections reset next turn.",
                "over_cap",
                False,
            )
        self.inspections_used += 1
        view = self.view()
        if name == "inspect_region":
            return text.region_detail(view, target), "inspection", True
        if name == "route_status":
            return text.route_rows(view, target), "inspection", True
        if name == "owned_traits":
            return text.owned_rows(view), "inspection", True
        if name == "trait_shop":
            return text.shop_rows(view), "inspection", True
        chosen = args["filter"]
        regions = [
            r
            for r in view["regions"]
            if chosen == "all"
            or (chosen == "infected" and r["infected"] > 0)
            or (chosen == "uninfected" and r["infected"] == 0 and r["dead"] == 0)
            or (chosen == "closed" and not (r["air_open"] and r["sea_open"] and r["land_open"]))
            or (chosen == "collapsed" and not r["standing"])
        ]
        if not regions:
            return f"No regions match '{chosen}'.", "inspection", True
        return text.region_rows(view, regions), "inspection", True

    def _dispatch(self, name: str, args: dict) -> tuple[str, str, bool]:
        if name == "choose_start":
            if self.game is not None:
                return "The outbreak has already started; choose_start can only be used once.", "invalid", False
            parsed = self._region_id(args)
            if isinstance(parsed, str):
                return parsed, "invalid", False
            self._start(parsed)
            region = self.game.world.regions[parsed]
            return (
                f"Outbreak started in {region.name} (region {parsed}).\n{self._report()}\n"
                "Buy traits if you wish, then call end_turn.",
                "action",
                True,
            )
        if self.game is None:
            return "Choose a starting region first with choose_start.", "invalid", False
        if name == "end_turn":
            return self._end_turn(), "action", True
        if name == "buy_trait":
            trait = args.get("trait_id")
            if not isinstance(trait, str):
                return "buy_trait needs a trait_id from the trait table.", "invalid", False
            reason = self.game.buy(trait)
            if reason is not None:
                return f"Not bought ({reason}): {trait}.", "rejected", False
            self._current.append(trait)
            return f"Bought {trait}. Points left: {self.game.world.pathogen.points:.1f}.", "action", True
        if name in INSPECTION_TOOLS:
            return self._inspect(name, args)
        return f"Unknown tool '{name}'. Available tools: {', '.join(t['function']['name'] for t in self.tools())}.", "invalid", False

    def call(self, name: str, args: object = None) -> str:
        if self.done:
            return self._game_over_text()
        parsed = self._parse(args)
        name = str(name)
        if parsed is None:
            self._entry(name, repr(args), "invalid", False)
            output = f"Arguments for {name} must be a JSON object, for example {{\"trait_id\": \"severity_1\"}} or {{\"region_id\": 3}}."
        else:
            turn = self._turn_number()
            calls = self._turn_calls
            output, kind, ok = self._dispatch(name, parsed)
            entry = {"turn": turn, "name": name, "args": parsed, "kind": kind, "ok": ok}
            self._log.append(entry)
            calls.append(entry)
            if name == "end_turn" and ok:
                return output
        return f"{output}{self._after_call()}"
