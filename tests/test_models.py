from datetime import UTC

import pytest
import yaml

from agent_interviews.models import (
    ExperimentConfig,
    InterviewResult,
    Message,
    ProviderConfig,
    ProviderResponse,
    ToolCall,
    load_config,
)


class TestMessage:
    def test_interviewer_message(self):
        msg = Message(role="interviewer", content="Hello")
        assert msg.role == "interviewer"
        assert msg.content == "Hello"

    def test_interviewee_message(self):
        msg = Message(role="interviewee", content="Hi there")
        assert msg.role == "interviewee"

    def test_invalid_role(self):
        with pytest.raises(Exception):
            Message(role="moderator", content="test")


class TestToolCall:
    def test_tool_call(self):
        tc = ToolCall(
            tool_name="end_session",
            tool_call_id="call_123",
            arguments={"rating": 5},
        )
        assert tc.tool_name == "end_session"
        assert tc.arguments == {"rating": 5}


class TestProviderResponse:
    def test_text_response(self):
        resp = ProviderResponse(content="Hello")
        assert resp.content == "Hello"
        assert resp.tool_call is None

    def test_tool_call_response(self):
        tc = ToolCall(
            tool_name="end_session", tool_call_id="call_1", arguments={"q": "a"}
        )
        resp = ProviderResponse(tool_call=tc)
        assert resp.content is None
        assert resp.tool_call is not None

    def test_both_content_and_tool_call(self):
        tc = ToolCall(tool_name="end_session", tool_call_id="call_1", arguments={})
        resp = ProviderResponse(content="Wrapping up", tool_call=tc)
        assert resp.content == "Wrapping up"
        assert resp.tool_call is not None


class TestProviderConfig:
    def test_with_api_key(self):
        cfg = ProviderConfig(provider="openai", model="gpt-4o", api_key="sk-test")
        assert cfg.api_key == "sk-test"

    def test_with_api_key_env(self, monkeypatch):
        monkeypatch.setenv("TEST_API_KEY", "sk-from-env")
        cfg = ProviderConfig(
            provider="anthropic",
            model="claude-sonnet-4-20250514",
            api_key_env="TEST_API_KEY",
        )
        assert cfg.api_key == "sk-from-env"

    def test_api_key_env_missing(self, monkeypatch):
        monkeypatch.delenv("MISSING_KEY", raising=False)
        with pytest.raises(ValueError, match="is not set"):
            ProviderConfig(
                provider="openai",
                model="gpt-4o",
                api_key_env="MISSING_KEY",
            )

    def test_no_key_or_env(self):
        with pytest.raises(ValueError, match="must be provided"):
            ProviderConfig(provider="openai", model="gpt-4o")

    def test_invalid_provider(self):
        with pytest.raises(Exception):
            ProviderConfig(provider="invalid", model="test", api_key="sk-test")


class TestExperimentConfig:
    def _make_config(self, **overrides):
        defaults = {
            "interviewer": {
                "provider": {
                    "provider": "openai",
                    "model": "gpt-4o",
                    "api_key": "sk-test",
                },
                "system_prompt": "You are an interviewer.",
            },
            "interviewee": {
                "provider": {
                    "provider": "anthropic",
                    "model": "claude-sonnet-4-20250514",
                    "api_key": "sk-ant-test",
                },
                "system_prompt": "You are being interviewed.",
            },
            "topic_guide": "Ask about their experience.",
            "questionnaire_schema": {
                "type": "object",
                "properties": {"rating": {"type": "integer"}},
            },
            "num_interviews": 10,
        }
        defaults.update(overrides)
        return ExperimentConfig(**defaults)

    def test_defaults(self):
        cfg = self._make_config()
        assert cfg.max_concurrency == 50
        assert cfg.max_turns == 20
        assert cfg.output_dir == "./output"

    def test_overrides(self):
        cfg = self._make_config(max_concurrency=10, max_turns=5)
        assert cfg.max_concurrency == 10
        assert cfg.max_turns == 5


class TestLoadConfig:
    def test_load_valid_yaml(self, tmp_path):
        config_data = {
            "interviewer": {
                "provider": {
                    "provider": "openai",
                    "model": "gpt-4o",
                    "api_key": "sk-test",
                },
                "system_prompt": "You are an interviewer.",
            },
            "interviewee": {
                "provider": {
                    "provider": "openai",
                    "model": "gpt-4o",
                    "api_key": "sk-test",
                },
                "system_prompt": "You are being interviewed.",
            },
            "topic_guide": "Ask about AI.",
            "questionnaire_schema": {"type": "object"},
            "num_interviews": 5,
        }
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump(config_data))

        cfg = load_config(config_file)
        assert cfg.num_interviews == 5
        assert cfg.interviewer.system_prompt == "You are an interviewer."

    def test_load_invalid_yaml(self, tmp_path):
        config_file = tmp_path / "bad.yaml"
        config_file.write_text("not: valid: yaml: [")
        with pytest.raises(Exception):
            load_config(config_file)


class TestInterviewResult:
    def test_serialization_roundtrip(self):
        from datetime import datetime

        result = InterviewResult(
            interview_index=0,
            interviewer_model="gpt-4o",
            interviewee_model="claude-sonnet-4-20250514",
            transcript=[
                Message(role="interviewer", content="Hello"),
                Message(role="interviewee", content="Hi"),
            ],
            questionnaire={"rating": 5},
            started_at=datetime(2024, 1, 1, tzinfo=UTC),
            completed_at=datetime(2024, 1, 1, 0, 5, tzinfo=UTC),
            num_turns=2,
            end_reason="end_session",
        )
        data = result.model_dump()
        roundtripped = InterviewResult(**data)
        assert roundtripped.interview_index == 0
        assert len(roundtripped.transcript) == 2
        assert roundtripped.questionnaire == {"rating": 5}
        assert roundtripped.end_reason == "end_session"

    def test_error_result(self):
        from datetime import datetime

        result = InterviewResult(
            interview_index=1,
            interviewer_model="gpt-4o",
            interviewee_model="claude-sonnet-4-20250514",
            transcript=[],
            started_at=datetime(2024, 1, 1, tzinfo=UTC),
            completed_at=datetime(2024, 1, 1, 0, 1, tzinfo=UTC),
            num_turns=0,
            end_reason="error",
            error="Connection failed",
        )
        assert result.error == "Connection failed"
        assert result.questionnaire is None
