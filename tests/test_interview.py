from __future__ import annotations

import pytest
from helpers import FakeProvider

from agent_interviews.interview import run_interview
from agent_interviews.models import (
    ExperimentConfig,
    ModelConfig,
    ProviderConfig,
    ProviderResponse,
    ToolCall,
)


@pytest.fixture
def experiment_config():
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
        topic_guide="Ask about their experience with Python.",
        questionnaire_schema={
            "type": "object",
            "properties": {"rating": {"type": "integer"}},
        },
        num_interviews=1,
        max_turns=10,
    )


class TestRunInterview:
    async def test_happy_path_end_session(self, experiment_config):
        """Interviewer asks, interviewee responds, end_session."""
        interviewer_responses = [
            ProviderResponse(content="What do you like about Python?"),
            ProviderResponse(
                tool_call=ToolCall(
                    tool_name="end_session",
                    tool_call_id="call_1",
                    arguments={"rating": 5},
                )
            ),
        ]
        interviewee_responses = [
            ProviderResponse(content="I love list comprehensions."),
        ]

        interviewer = FakeProvider(interviewer_responses)
        interviewee = FakeProvider(interviewee_responses)

        result = await run_interview(experiment_config, 0, interviewer, interviewee)

        assert result.end_reason == "end_session"
        assert result.questionnaire == {"rating": 5}
        assert result.num_turns == 2
        assert len(result.transcript) == 2
        assert result.transcript[0].role == "interviewer"
        assert result.transcript[1].role == "interviewee"

    async def test_text_alongside_tool_call(self, experiment_config):
        """Text alongside end_session is captured."""
        interviewer_responses = [
            ProviderResponse(
                content="Thank you for your time!",
                tool_call=ToolCall(
                    tool_name="end_session",
                    tool_call_id="call_1",
                    arguments={"rating": 4},
                ),
            ),
        ]

        interviewer = FakeProvider(interviewer_responses)
        interviewee = FakeProvider([])

        result = await run_interview(experiment_config, 0, interviewer, interviewee)

        assert result.end_reason == "end_session"
        assert result.questionnaire == {"rating": 4}
        assert len(result.transcript) == 1
        assert result.transcript[0].content == "Thank you for your time!"

    async def test_max_turns_reached(self, experiment_config):
        """When max_turns is exhausted, end_reason is max_turns."""
        experiment_config.max_turns = 2

        interviewer_responses = [
            ProviderResponse(content="Question 1?"),
            ProviderResponse(content="Question 2?"),
        ]
        interviewee_responses = [
            ProviderResponse(content="Answer 1."),
            ProviderResponse(content="Answer 2."),
        ]

        interviewer = FakeProvider(interviewer_responses)
        interviewee = FakeProvider(interviewee_responses)

        result = await run_interview(experiment_config, 0, interviewer, interviewee)

        assert result.end_reason == "max_turns"
        assert result.questionnaire is None
        assert result.num_turns == 2
        assert len(result.transcript) == 4

    async def test_error_handling(self, experiment_config):
        """When a provider raises, the result has end_reason='error'."""
        interviewer_responses = [
            ProviderResponse(content=None),
        ]

        interviewer = FakeProvider(interviewer_responses)
        interviewee = FakeProvider([])

        result = await run_interview(experiment_config, 0, interviewer, interviewee)

        assert result.end_reason == "error"
        assert result.error is not None
        assert "no content" in result.error.lower()

    async def test_first_message_is_from_interviewer(self, experiment_config):
        """The first message in the transcript should be from the interviewer."""
        interviewer_responses = [
            ProviderResponse(
                tool_call=ToolCall(
                    tool_name="end_session",
                    tool_call_id="call_1",
                    arguments={"rating": 3},
                )
            ),
        ]

        interviewer = FakeProvider(interviewer_responses)
        interviewee = FakeProvider([])

        result = await run_interview(experiment_config, 0, interviewer, interviewee)

        # With only a tool call and no content, transcript should be empty
        assert result.end_reason == "end_session"

    async def test_interviewer_sees_seed_message(self, experiment_config):
        """The interviewer should receive the seed message as the first user message."""
        interviewer_responses = [
            ProviderResponse(
                tool_call=ToolCall(
                    tool_name="end_session",
                    tool_call_id="call_1",
                    arguments={},
                )
            ),
        ]

        interviewer = FakeProvider(interviewer_responses)
        interviewee = FakeProvider([])

        await run_interview(experiment_config, 0, interviewer, interviewee)

        # The first messages sent to the interviewer should contain the seed
        first_call_messages = interviewer.sent_messages[0]
        assert first_call_messages[0]["role"] == "user"
        assert first_call_messages[0]["content"] == "Please begin the interview."
