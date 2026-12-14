import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from outbreak.llm.chat import FIRST_USER_MESSAGE
from outbreak.llm.protocol import step_text, text_opening
from outbreak.llm.session import PathogenSession


class Table:
    def __init__(self, games: list[tuple[int, int]], mode: str, cap: int, out: Path, player: str) -> None:
        self.specs = {f"g{index + 1}": spec for index, spec in enumerate(games)}
        self.sessions: dict[str, PathogenSession] = {}
        self.mode = mode
        self.cap = cap
        self.out = out
        self.player = player
        self.lock = threading.Lock()

    def listing(self) -> list[dict]:
        rows = []
        for game_id in self.specs:
            session = self.sessions.get(game_id)
            if session is None:
                rows.append({"game": game_id, "state": "not started"})
            elif session.done:
                rows.append({"game": game_id, "state": "finished", "result": session.status})
            else:
                rows.append({"game": game_id, "state": "in progress", "turn": session.turn})
        return rows

    def new(self, game_id: str) -> tuple[int, str]:
        if game_id not in self.specs:
            return 404, f"Unknown game '{game_id}'. Games: {', '.join(self.specs)}."
        if game_id in self.sessions:
            return 409, f"Game {game_id} has already been started. Send actions to /act?game={game_id}."
        seed, level = self.specs[game_id]
        session = PathogenSession(seed, level, mode=self.mode, inspection_cap=self.cap)
        self.sessions[game_id] = session
        return 200, f"{text_opening(session)}\n{FIRST_USER_MESSAGE}\n"

    def act(self, game_id: str, reply: str) -> tuple[int, str]:
        session = self.sessions.get(game_id)
        if session is None:
            return 404, f"Game '{game_id}' has not been started. Start it with POST /new?game={game_id}."
        was_done = session.done
        report = step_text(session, reply)
        if session.done and not was_done:
            self.out.mkdir(parents=True, exist_ok=True)
            session.write_log(self.out / f"{game_id}.json", self.player)
            (self.out / f"{game_id}.result.json").write_text(
                json.dumps(
                    {
                        "game": game_id,
                        "map_seed": session.map_seed,
                        "level": session.level,
                        "status": session.status,
                        "reward": session.reward(),
                        "turns": session.turn,
                        "counts": session.counts(),
                    }
                )
            )
        return 200, report


def handler_for(table: Table):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, text: str) -> None:
            body = text.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if urlparse(self.path).path == "/games":
                with table.lock:
                    self._send(200, json.dumps(table.listing(), indent=1) + "\n")
            else:
                self._send(404, "Use GET /games, POST /new?game=ID, POST /act?game=ID.\n")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            game_id = (parse_qs(parsed.query).get("game") or [""])[0]
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length).decode(errors="replace") if length else ""
            with table.lock:
                if parsed.path == "/new":
                    code, text = table.new(game_id)
                elif parsed.path == "/act":
                    code, text = table.act(game_id, body)
                else:
                    code, text = 404, "Use POST /new?game=ID or POST /act?game=ID."
            self._send(code, text + "\n")

        def log_message(self, *args) -> None:
            pass

    return Handler


def _games(text: str) -> list[tuple[int, int]]:
    out = []
    for part in text.split(","):
        seed, _, level = part.partition(":")
        out.append((int(seed), int(level)))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=_games, required=True, help="seed:level,seed:level")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mode", choices=("tools", "full"), default="tools")
    parser.add_argument("--inspection-cap", type=int, default=3)
    parser.add_argument("--out", default="runs/agent-games")
    parser.add_argument("--player", default="agent")
    args = parser.parse_args(argv)
    table = Table(args.games, args.mode, args.inspection_cap, Path(args.out), args.player)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(table))
    print(f"serving {len(args.games)} games on http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
