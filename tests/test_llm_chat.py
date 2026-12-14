import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from outbreak.gamelog import read_log
from outbreak.llm.chat import openai_chat, run_episode
from outbreak.llm.session import PathogenSession
from outbreak.model import Status


def call(name, args=None, call_id="c1"):
    arguments = args if isinstance(args, str) else json.dumps(args or {})
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def assistant(*calls, content=None, reasoning=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    if reasoning:
        message["reasoning_content"] = reasoning
    return message


def scripted(first, then):
    state = {"n": 0}

    def chat(messages, tools):
        state["n"] += 1
        return first if state["n"] == 1 else then

    return chat


def test_scripted_model_plays_a_whole_game():
    session = PathogenSession(3, 0)
    result = run_episode(
        session,
        scripted(assistant(call("choose_start", {"region_id": 0})), assistant(call("end_turn"))),
    )
    assert result.status in {s.value for s in Status} and result.status != "running"
    assert not result.truncated and result.reward == session.reward()
    assert result.messages[0]["role"] == "system" and result.messages[1]["role"] == "user"
    ids = [c["id"] for m in result.messages if m["role"] == "assistant" for c in m.get("tool_calls", [])]
    answered = [m["tool_call_id"] for m in result.messages if m["role"] == "tool"]
    assert ids == answered


def test_text_only_replies_are_passes():
    session = PathogenSession(3, 0)
    result = run_episode(session, lambda messages, tools: assistant(content="I decline."))
    assert session.done and session.no_action_count == session.game.world.turn
    assert result.reward == 0.0


def test_malformed_arguments_are_answered_not_raised():
    session = PathogenSession(3, 0)
    replies = iter(
        [
            assistant(call("choose_start", "{not json")),
            assistant(call("choose_start", {"region_id": 1})),
        ]
    )
    result = run_episode(
        session, lambda messages, tools: next(replies, assistant(call("end_turn")))
    )
    assert session.game.world.pathogen.start_region == 1
    assert "JSON object" in [m for m in result.messages if m["role"] == "tool"][0]["content"]


def test_several_tool_calls_in_one_reply_each_get_an_answer():
    session = PathogenSession(3, 0)
    first = assistant(
        call("choose_start", {"region_id": 0}, "a"),
        call("buy_trait", {"trait_id": "severity_1"}, "b"),
        call("end_turn", None, "c"),
    )
    result = run_episode(session, scripted(first, assistant(call("end_turn"))), max_model_calls=1)
    tools = [m for m in result.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tools] == ["a", "b", "c"]
    assert session.game.world.turn == 1 and result.truncated


def test_model_call_limit_truncates():
    session = PathogenSession(3, 0)
    result = run_episode(
        session,
        scripted(assistant(call("choose_start", {"region_id": 0})), assistant(call("trait_shop"))),
        max_model_calls=5,
    )
    assert result.truncated and result.model_calls == 5 and result.reward == 0.0
    assert result.status == "running"


def test_reasoning_and_calls_reach_the_game_log(tmp_path):
    session = PathogenSession(3, 0)
    first = assistant(call("choose_start", {"region_id": 0}), content="Start central.", reasoning="hub first")
    run_episode(session, scripted(first, assistant(call("end_turn"))), max_model_calls=4)
    path = tmp_path / "game.json"
    session.write_log(path, player="test-model")
    log = read_log(path)
    turn = log["turns"][0]
    assert log["header"]["player"] == "test-model" and log["header"]["mode"] == "tools"
    assert "hub first" in turn["reasoning"] and "Start central." in turn["reasoning"]
    assert [c["name"] for c in turn["tool_calls"]] == ["choose_start", "end_turn"]
    assert turn["summary"].startswith("Turn 1") and "true_state" in turn


def test_chat_function_errors_stop_the_episode_cleanly():
    session = PathogenSession(3, 0)

    def broken(messages, tools):
        raise RuntimeError("connection refused")

    result = run_episode(session, broken)
    assert result.truncated and "connection refused" in result.error


class _Handler(BaseHTTPRequestHandler):
    reply = {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
    status = 200
    seen = {}

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        _Handler.seen = json.loads(self.rfile.read(length))
        _Handler.seen["_path"] = self.path
        body = json.dumps(self.reply).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


def test_openai_chat_posts_messages_and_tools(server):
    _Handler.status = 200
    chat = openai_chat(server, "some-model", temperature=0.5)
    message = chat([{"role": "user", "content": "x"}], [{"type": "function", "function": {"name": "t"}}])
    assert message["content"] == "hi"
    assert _Handler.seen["model"] == "some-model" and _Handler.seen["temperature"] == 0.5
    assert _Handler.seen["tools"][0]["function"]["name"] == "t"
    assert _Handler.seen["_path"] == "/v1/chat/completions"


def test_openai_chat_reports_http_errors(server):
    _Handler.status = 500
    chat = openai_chat(server, "some-model", retry_wait=0.01)
    with pytest.raises(RuntimeError, match="500"):
        chat([{"role": "user", "content": "x"}], [])
    _Handler.status = 200


def test_openai_chat_retries_a_failing_endpoint(server):
    calls = {"n": 0}
    original = _Handler.do_POST

    def flaky(self):
        calls["n"] += 1
        _Handler.status = 503 if calls["n"] < 3 else 200
        original(self)

    _Handler.do_POST = flaky
    try:
        chat = openai_chat(server, "some-model", retries=2, retry_wait=0.01)
        assert chat([{"role": "user", "content": "x"}], [])["content"] == "hi"
        assert calls["n"] == 3
    finally:
        _Handler.do_POST = original
        _Handler.status = 200


def test_openai_chat_does_not_retry_a_client_error(server):
    _Handler.status = 400
    chat = openai_chat(server, "some-model", retries=2, retry_wait=0.01)
    with pytest.raises(RuntimeError, match="400"):
        chat([{"role": "user", "content": "x"}], [])
    _Handler.status = 200
