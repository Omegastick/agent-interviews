from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_interviews.models import (
    ExperimentConfig,
    ModelConfig,
    ProviderConfig,
    ProviderResponse,
    ToolCall,
)
from agent_interviews.runner import run_experiment


@pytest.fixture
def experiment_config(tmp_path):
    return ExperimentConfig(
        interviewer=ModelConfig(
            provider=ProviderConfig(provider="openai", model="gpt-4o", api_key="fake"),
            system_prompt="You are an interviewer.",
        ),
        interviewee=ModelConfig(
            provider=ProviderConfig(
                provider="openai", model="gpt-4o-mini", api_key="fake"
            ),
            system_prompt="You are being interviewed.",
        ),
        topic_guide="Ask about Python.",
        questionnaire_schema={"type": "object"},
        num_interviews=3,
        max_turns=5,
        output_dir=str(tmp_path / "output"),
    )


def _make_fake_provider_class(responses_per_instance):
    """Create a FakeProvider class that can be instantiated by the factory."""
    from helpers import FakeProvider

    call_count = {"n": 0}

    def fake_factory(config):
        idx = call_count["n"]
        call_count["n"] += 1
        if idx < len(responses_per_instance):
            return FakeProvider(responses_per_instance[idx])
        return FakeProvider([])

    return fake_factory


class TestRunExperiment:
    async def test_correct_number_of_interviews(self, experiment_config):
        """All interviews run and produce results."""
        # Each interview: interviewer asks, interviewee responds, interviewer ends
        interview_provider_responses = [
            ProviderResponse(content="Hello?"),
            ProviderResponse(content="Thanks."),
            ProviderResponse(
                tool_call=ToolCall(
                    tool_name="end_session",
                    tool_call_id="call_1",
                    arguments={"result": "ok"},
                )
            ),
        ]

        interviewee_provider_responses = [
            ProviderResponse(content="Hi!"),
            ProviderResponse(content="You're welcome."),
        ]

        # We need 3 interviewer + 3 interviewee providers (one per interview)
        all_responses = []
        for _ in range(3):
            all_responses.append(interview_provider_responses)
            all_responses.append(interviewee_provider_responses)

        factory = _make_fake_provider_class(all_responses)

        with patch("agent_interviews.runner.create_provider", side_effect=factory):
            results = await run_experiment(experiment_config)

        assert len(results) == 3
        for result in results:
            assert result.end_reason == "end_session"

    async def test_output_files_written(self, experiment_config):
        """Each result is written to disk immediately."""
        interview_provider_responses = [
            ProviderResponse(
                tool_call=ToolCall(
                    tool_name="end_session",
                    tool_call_id="call_1",
                    arguments={},
                )
            ),
        ]

        all_responses = []
        for _ in range(3):
            all_responses.append(interview_provider_responses)
            all_responses.append([])  # interviewee not called

        factory = _make_fake_provider_class(all_responses)

        with patch("agent_interviews.runner.create_provider", side_effect=factory):
            await run_experiment(experiment_config)

        output_dir = Path(experiment_config.output_dir)
        files = sorted(output_dir.glob("interview_*.json"))
        assert len(files) == 3
        for f in files:
            data = json.loads(f.read_text())
            assert "end_reason" in data

    async def test_one_failure_does_not_cancel_others(self, experiment_config):
        """If one interview fails, others still complete."""
        experiment_config.num_interviews = 3

        # First interview succeeds, second will fail, third succeeds
        success_responses = [
            ProviderResponse(
                tool_call=ToolCall(
                    tool_name="end_session",
                    tool_call_id="call_1",
                    arguments={},
                )
            ),
        ]

        call_count = {"n": 0}

        from helpers import FakeProvider

        def factory(config):
            idx = call_count["n"]
            call_count["n"] += 1
            interview_idx = idx // 2
            is_interviewer = idx % 2 == 0

            if interview_idx == 1 and is_interviewer:
                # This one will raise
                provider = FakeProvider([])

                # Override send_interviewer_message to raise
                async def exploding_send(*args, **kwargs):
                    raise RuntimeError("Boom!")

                provider.send_interviewer_message = exploding_send
                return provider

            if is_interviewer:
                return FakeProvider(success_responses)
            return FakeProvider([])

        with patch("agent_interviews.runner.create_provider", side_effect=factory):
            results = await run_experiment(experiment_config)

        # At least the non-failing interviews should succeed
        successful = [r for r in results if r.end_reason == "end_session"]
        errored = [r for r in results if r.end_reason == "error"]
        assert len(successful) == 2
        assert len(errored) == 1
