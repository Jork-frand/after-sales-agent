from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from app.config import Settings


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResult:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    provider: str = ""
    latency_ms: float = 0.0
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatClient(Protocol):
    model: str
    provider: str

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tools: list[dict] | None = None,
    ) -> LLMResult: ...


def _tool_call_parts(call: ToolCall | dict) -> tuple[str, str, dict]:
    if isinstance(call, ToolCall):
        return call.id, call.name, call.arguments
    arguments = call.get("arguments") or {}
    if not isinstance(arguments, dict):
        arguments = {"_raw": arguments}
    return str(call.get("id") or ""), str(call.get("name") or ""), arguments


def to_ollama_messages(messages: list[dict]) -> list[dict]:
    converted: list[dict] = []
    for message in messages:
        role = message.get("role")
        tool_calls = message.get("tool_calls") or []
        if role == "assistant" and tool_calls:
            calls = []
            for call in tool_calls:
                call_id, name, arguments = _tool_call_parts(call)
                item: dict = {"function": {"name": name, "arguments": arguments}}
                if call_id:
                    item["id"] = call_id
                calls.append(item)
            converted.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": calls,
                }
            )
        elif role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "content": message.get("content") or "",
                    "tool_name": message.get("name") or message.get("tool_name") or "",
                }
            )
        else:
            converted.append({"role": role, "content": message.get("content") or ""})
    return converted


def to_openai_messages(messages: list[dict]) -> list[dict]:
    converted: list[dict] = []
    for message in messages:
        role = message.get("role")
        tool_calls = message.get("tool_calls") or []
        if role == "assistant" and tool_calls:
            calls = []
            for call in tool_calls:
                call_id, name, arguments = _tool_call_parts(call)
                calls.append(
                    {
                        "id": call_id or f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        },
                    }
                )
            converted.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or None,
                    "tool_calls": calls,
                }
            )
        elif role == "tool":
            item = {
                "role": "tool",
                "content": message.get("content") or "",
                "tool_call_id": message.get("tool_call_id") or "",
            }
            name = message.get("name") or message.get("tool_name")
            if name:
                item["name"] = name
            converted.append(item)
        else:
            converted.append({"role": role, "content": message.get("content") or ""})
    return converted


def _parse_arguments(raw_arguments) -> dict:
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if raw_arguments in (None, ""):
        return {}
    if isinstance(raw_arguments, str):
        try:
            parsed = json.loads(raw_arguments)
        except json.JSONDecodeError:
            return {"_raw": raw_arguments}
        return parsed if isinstance(parsed, dict) else {"_raw": parsed}
    return {"_raw": raw_arguments}


def parse_ollama_tool_calls(message: dict) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for item in message.get("tool_calls") or []:
        function = item.get("function") or {}
        name = function.get("name")
        if not name:
            continue
        calls.append(
            ToolCall(
                id=str(item.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                name=str(name),
                arguments=_parse_arguments(function.get("arguments")),
            )
        )
    return calls


def parse_openai_tool_calls(message: dict) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for item in message.get("tool_calls") or []:
        function = item.get("function") or {}
        name = function.get("name")
        if not name:
            continue
        calls.append(
            ToolCall(
                id=str(item.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                name=str(name),
                arguments=_parse_arguments(function.get("arguments")),
            )
        )
    return calls


class OllamaChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.provider = "ollama"
        self.timeout_seconds = timeout_seconds

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tools: list[dict] | None = None,
    ) -> LLMResult:
        options: dict = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        payload = {
            "model": self.model,
            "messages": to_ollama_messages(messages),
            "stream": False,
            "options": options,
        }
        if tools is not None:
            payload["tools"] = tools
        start = time.perf_counter()
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        latency_ms = (time.perf_counter() - start) * 1000
        message = data.get("message") or {}
        content = str(message.get("content") or "").strip()
        return LLMResult(
            content=content,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            model=self.model,
            provider=self.provider,
            latency_ms=latency_ms,
            tool_calls=parse_ollama_tool_calls(message),
        )


class OpenAIChatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 180.0,
    ) -> None:
        if not base_url:
            raise ValueError("OPENAI_BASE_URL is required for the openai chat provider")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for the openai chat provider")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.provider = "openai"
        self.timeout_seconds = timeout_seconds

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tools: list[dict] | None = None,
    ) -> LLMResult:
        payload: dict = {
            "model": self.model,
            "messages": to_openai_messages(messages),
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools is not None:
            payload["tools"] = tools
        headers = {"Authorization": f"Bearer {self.api_key}"}
        start = time.perf_counter()
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        latency_ms = (time.perf_counter() - start) * 1000
        choices = data.get("choices") or []
        content = ""
        message: dict = {}
        if choices:
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "").strip()
        usage = data.get("usage") or {}
        return LLMResult(
            content=content,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            model=self.model,
            provider=self.provider,
            latency_ms=latency_ms,
            tool_calls=parse_openai_tool_calls(message),
        )


def build_chat_client(settings: Settings) -> ChatClient | None:
    provider = settings.llm_provider.strip().lower()
    if provider in {"", "none", "off", "disabled"}:
        return None
    if provider == "ollama":
        return OllamaChatClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_chat_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if provider == "openai":
        return OpenAIChatClient(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_chat_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider!r}")
