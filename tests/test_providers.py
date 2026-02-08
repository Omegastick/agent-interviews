from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent_interviews.models import Message, ProviderConfig, ToolCall
from agent_interviews.providers import create_provider
from agent_interviews.providers.anthropic import AnthropicProvider
from agent_interviews.providers.openai import OpenAIProvider
from agent_interviews.providers.openrouter import OpenRouterProvider


@pytest.fixture
def openai_provider():
    config = ProviderConfig(provider="openai", model="gpt-4o", api_key="sk-test")
    return OpenAIProvider(config)


@pytest.fixture
def anthropic_provider():
    config = ProviderConfig(
        provider="anthropic", model="claude-sonnet-4-20250514", api_key="sk-ant-test"
    )
    return AnthropicProvider(config)


class TestOpenAIBuildMessages:
    def test_interviewer_perspective(self, openai_provider):
        transcript = [
            Message(role="interviewer", content="How are you?"),
            Message(role="interviewee", content="I'm fine."),
        ]
        msgs = openai_provider.build_messages(transcript, role="interviewer")
        assert msgs == [
            {"role": "assistant", "content": "How are you?"},
            {"role": "user", "content": "I'm fine."},
        ]

    def test_interviewee_perspective(self, openai_provider):
        transcript = [
            Message(role="interviewer", content="How are you?"),
            Message(role="interviewee", content="I'm fine."),
        ]
        msgs = openai_provider.build_messages(transcript, role="interviewee")
        assert msgs == [
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "I'm fine."},
        ]

    def test_with_tool_call(self, openai_provider):
        transcript = [
            Message(role="interviewer", content="Thanks"),
        ]
        tc = ToolCall(
            tool_name="end_session",
            tool_call_id="call_abc",
            arguments={"rating": 5},
        )
        msgs = openai_provider.build_messages(
            transcript, role="interviewer", tool_call=tc
        )
        assert len(msgs) == 2
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["tool_calls"][0]["id"] == "call_abc"
        assert msgs[1]["tool_calls"][0]["function"]["name"] == "end_session"


class TestOpenAIBuildToolDefinition:
    def test_tool_format(self, openai_provider):
        schema = {"type": "object", "properties": {"rating": {"type": "integer"}}}
        tools = openai_provider.build_tool_definition(schema)
        assert len(tools) == 1
        assert tools[0]["type"] == "function"
        assert tools[0]["function"]["name"] == "end_session"
        assert tools[0]["function"]["parameters"] == schema


class TestOpenAIParseResponse:
    def test_text_response(self, openai_provider):
        mock_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="Hello!", tool_calls=None),
                )
            ]
        )
        result = openai_provider._parse_response(mock_response)
        assert result.content == "Hello!"
        assert result.tool_call is None

    def test_tool_call_response(self, openai_provider):
        import json

        mock_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                id="call_123",
                                function=SimpleNamespace(
                                    name="end_session",
                                    arguments=json.dumps({"rating": 5}),
                                ),
                            )
                        ],
                    ),
                )
            ]
        )
        result = openai_provider._parse_response(mock_response)
        assert result.tool_call is not None
        assert result.tool_call.tool_name == "end_session"
        assert result.tool_call.arguments == {"rating": 5}
        assert result.tool_call.tool_call_id == "call_123"


class TestAnthropicBuildMessages:
    def test_interviewer_perspective(self, anthropic_provider):
        transcript = [
            Message(role="interviewer", content="How are you?"),
            Message(role="interviewee", content="I'm fine."),
        ]
        msgs = anthropic_provider.build_messages(transcript, role="interviewer")
        assert msgs == [
            {"role": "assistant", "content": "How are you?"},
            {"role": "user", "content": "I'm fine."},
        ]

    def test_with_tool_call(self, anthropic_provider):
        transcript = [
            Message(role="interviewer", content="Thanks"),
        ]
        tc = ToolCall(
            tool_name="end_session",
            tool_call_id="toolu_abc",
            arguments={"rating": 5},
        )
        msgs = anthropic_provider.build_messages(
            transcript, role="interviewer", tool_call=tc
        )
        assert len(msgs) == 2
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["content"][0]["type"] == "tool_use"
        assert msgs[1]["content"][0]["id"] == "toolu_abc"


class TestAnthropicBuildToolDefinition:
    def test_tool_format(self, anthropic_provider):
        schema = {"type": "object", "properties": {"rating": {"type": "integer"}}}
        tools = anthropic_provider.build_tool_definition(schema)
        assert len(tools) == 1
        assert tools[0]["name"] == "end_session"
        assert tools[0]["input_schema"] == schema


class TestAnthropicParseResponse:
    def test_text_response(self, anthropic_provider):
        mock_response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Hello!")]
        )
        result = anthropic_provider._parse_response(mock_response)
        assert result.content == "Hello!"
        assert result.tool_call is None

    def test_tool_call_response(self, anthropic_provider):
        mock_response = SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="Let me fill that out."),
                SimpleNamespace(
                    type="tool_use",
                    id="toolu_123",
                    name="end_session",
                    input={"rating": 5},
                ),
            ]
        )
        result = anthropic_provider._parse_response(mock_response)
        assert result.content == "Let me fill that out."
        assert result.tool_call is not None
        assert result.tool_call.tool_name == "end_session"
        assert result.tool_call.arguments == {"rating": 5}


class TestOpenRouterProvider:
    def test_uses_openrouter_base_url(self):
        config = ProviderConfig(
            provider="openrouter", model="some/model", api_key="sk-or-test"
        )
        provider = OpenRouterProvider(config)
        assert str(provider.client.base_url).startswith("https://openrouter.ai/api/v1")

    def test_is_openai_subclass(self):
        assert issubclass(OpenRouterProvider, OpenAIProvider)


class TestCreateProvider:
    def test_creates_openai(self):
        config = ProviderConfig(provider="openai", model="gpt-4o", api_key="sk-test")
        provider = create_provider(config)
        assert isinstance(provider, OpenAIProvider)

    def test_creates_anthropic(self):
        config = ProviderConfig(
            provider="anthropic",
            model="claude-sonnet-4-20250514",
            api_key="sk-ant-test",
        )
        provider = create_provider(config)
        assert isinstance(provider, AnthropicProvider)

    def test_creates_openrouter(self):
        config = ProviderConfig(
            provider="openrouter", model="some/model", api_key="sk-or-test"
        )
        provider = create_provider(config)
        assert isinstance(provider, OpenRouterProvider)
