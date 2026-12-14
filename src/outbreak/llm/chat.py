import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from outbreak.llm.session import PathogenSession

ChatFn = Callable[[list[dict], list[dict]], dict]

FIRST_USER_MESSAGE = "Choose your starting region with choose_start."
NO_TOOL_NOTE = "You replied without calling a tool, so your turn was passed. Act only through the tools."


@dataclass
class EpisodeResult:
    status: str
    reward: float
    model_calls: int
    truncated: bool
    error: str | None = None
    messages: list[dict] = field(default_factory=list)


def _reasoning(message: dict) -> str | None:
    parts = []
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content.strip())
    return "\n".join(parts) or None


def run_episode(session: PathogenSession, chat: ChatFn, max_model_calls: int = 600) -> EpisodeResult:
    messages: list[dict] = [
        {"role": "system", "content": session.opening()},
        {"role": "user", "content": FIRST_USER_MESSAGE},
    ]
    tools = session.tools()
    model_calls = 0
    error: str | None = None
    while not session.done and model_calls < max_model_calls:
        try:
            reply = chat(messages, tools)
        except Exception as problem:
            error = f"{type(problem).__name__}: {problem}"
            break
        model_calls += 1
        if not isinstance(reply, dict):
            error = f"the chat function returned {type(reply).__name__}, expected a message dict"
            break
        reply = dict(reply)
        reply.setdefault("role", "assistant")
        messages.append(reply)
        calls = reply.get("tool_calls") or []
        if not calls:
            report = session.no_tool_call(reply.get("content") if isinstance(reply.get("content"), str) else None)
            messages.append({"role": "user", "content": f"{NO_TOOL_NOTE}\n\n{report}"})
            continue
        session.note_reasoning(_reasoning(reply))
        for index, item in enumerate(calls):
            function = item.get("function") or {} if isinstance(item, dict) else {}
            call_id = item.get("id") if isinstance(item, dict) else None
            output = session.call(function.get("name", ""), function.get("arguments"))
            messages.append(
                {"role": "tool", "tool_call_id": call_id or f"call_{model_calls}_{index}", "content": output}
            )
    status = session.status if session.game is not None else "not_started"
    return EpisodeResult(
        status=status,
        reward=session.reward(),
        model_calls=model_calls,
        truncated=not session.done,
        error=error,
        messages=messages,
    )


def openai_chat(
    base_url: str,
    model: str,
    api_key: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: float = 300.0,
    extra: dict | None = None,
) -> ChatFn:
    url = base_url.rstrip("/") + "/chat/completions"

    def chat(messages: list[dict], tools: list[dict]) -> dict:
        payload: dict = {"model": model, "messages": messages}
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        payload.update(extra or {})
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read())
        except urllib.error.HTTPError as problem:
            detail = problem.read().decode(errors="replace")[:500]
            raise RuntimeError(f"model endpoint returned HTTP {problem.code}: {detail}") from None
        except urllib.error.URLError as problem:
            raise RuntimeError(f"could not reach the model endpoint at {url}: {problem.reason}") from None
        try:
            return body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(f"unexpected response from the model endpoint: {str(body)[:500]}") from None

    return chat
