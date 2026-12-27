import json

from app.llm import (
    LLMResult,
    OllamaChatClient,
    OpenAIChatClient,
    ToolCall,
    parse_ollama_tool_calls,
    parse_openai_tool_calls,
    to_ollama_messages,
    to_openai_messages,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "查询订单",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]

CANONICAL_MESSAGES = [
    {"role": "user", "content": "帮我查订单"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            ToolCall(
                id="call_1",
                name="get_order",
                arguments={"order_id": "ORD-1001", "email_last4": "1234"},
            )
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "get_order",
        "content": '{"ok": true}',
    },
]


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeHttpClient:
    captured: list[dict] = []
    response_payload: dict = {}

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, json=None, headers=None, **kwargs):
        type(self).captured.append({"url": url, "json": json, "headers": headers or {}})
        return FakeResponse(type(self).response_payload)


def test_tool_call_and_result_defaults():
    result = LLMResult(content="hello")
    assert result.tool_calls == []
    call = ToolCall(id="c1", name="get_order", arguments={"order_id": "ORD-1001"})
    assert call.name == "get_order"


def test_to_ollama_messages_converts_tool_calls_and_results():
    converted = to_ollama_messages(CANONICAL_MESSAGES)
    assert converted[1]["role"] == "assistant"
    assert converted[1]["tool_calls"][0]["function"]["name"] == "get_order"
    assert converted[1]["tool_calls"][0]["function"]["arguments"] == {
        "order_id": "ORD-1001",
        "email_last4": "1234",
    }
    assert converted[2]["role"] == "tool"
    assert converted[2]["tool_name"] == "get_order"
    assert converted[2]["content"] == '{"ok": true}'


def test_to_openai_messages_serializes_arguments_and_ids():
    messages = [
        {"role": "user", "content": "帮我查订单"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                ToolCall(
                    id="call_1",
                    name="get_order",
                    arguments={"order_id": "ORD-1001", "email_last4": "1234"},
                )
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "get_order",
            "content": '{"ok": true}',
        },
    ]
    converted = to_openai_messages(messages)
    call = converted[1]["tool_calls"][0]
    assert call["id"] == "call_1"
    assert call["type"] == "function"
    assert json.loads(call["function"]["arguments"]) == {
        "order_id": "ORD-1001",
        "email_last4": "1234",
    }
    assert converted[2]["tool_call_id"] == "call_1"


def test_parse_ollama_tool_calls():
    message = {
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "function": {
                    "name": "get_order",
                    "arguments": {"order_id": "ORD-1001", "email_last4": "1234"},
                },
            }
        ],
    }
    calls = parse_ollama_tool_calls(message)
    assert calls == [
        ToolCall(
            id="call_1",
            name="get_order",
            arguments={"order_id": "ORD-1001", "email_last4": "1234"},
        )
    ]


def test_parse_openai_tool_calls_and_invalid_json():
    message = {
        "tool_calls": [
            {
                "id": "call_2",
                "function": {
                    "name": "get_shipment",
                    "arguments": '{"order_id": "ORD-1001", "email_last4": "1234"}',
                },
            }
        ]
    }
    calls = parse_openai_tool_calls(message)
    assert calls[0].id == "call_2"
    assert calls[0].name == "get_shipment"
    assert calls[0].arguments["email_last4"] == "1234"

    invalid = parse_openai_tool_calls(
        {"tool_calls": [{"id": "call_3", "function": {"name": "get_order", "arguments": "{bad"}}]}
    )
    assert invalid[0].arguments == {"_raw": "{bad"}


def test_ollama_client_sends_tools_and_parses_tool_calls(monkeypatch):
    FakeHttpClient.captured = []
    FakeHttpClient.response_payload = {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {
                        "name": "get_order",
                        "arguments": {"order_id": "ORD-1001", "email_last4": "1234"},
                    },
                }
            ],
        },
        "prompt_eval_count": 11,
        "eval_count": 3,
    }
    monkeypatch.setattr("app.llm.httpx.Client", lambda *a, **k: FakeHttpClient())
    client = OllamaChatClient("http://localhost:11434", "test-model")
    result = client.chat(CANONICAL_MESSAGES, tools=TOOLS)
    assert FakeHttpClient.captured[0]["json"]["tools"] == TOOLS
    assert result.tool_calls == [
        ToolCall(
            id="call_1",
            name="get_order",
            arguments={"order_id": "ORD-1001", "email_last4": "1234"},
        )
    ]


def test_openai_client_sends_tools_and_parses_tool_calls(monkeypatch):
    FakeHttpClient.captured = []
    FakeHttpClient.response_payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "get_shipment",
                                "arguments": '{"order_id": "ORD-1001", "email_last4": "1234"}',
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3},
    }
    monkeypatch.setattr("app.llm.httpx.Client", lambda *a, **k: FakeHttpClient())
    client = OpenAIChatClient("https://example.test/v1", "key", "test-model")
    result = client.chat(CANONICAL_MESSAGES, tools=TOOLS)
    body = FakeHttpClient.captured[0]["json"]
    assert body["tools"] == TOOLS
    assert body["messages"][1]["tool_calls"][0]["function"]["name"] == "get_order"
    assert result.tool_calls[0].name == "get_shipment"
    assert result.tool_calls[0].arguments["order_id"] == "ORD-1001"
