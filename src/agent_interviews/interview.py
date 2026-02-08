from __future__ import annotations

import logging
from datetime import UTC, datetime

from agent_interviews.models import (
    ExperimentConfig,
    InterviewResult,
    Message,
)
from agent_interviews.providers.base import Provider

logger = logging.getLogger(__name__)


async def run_interview(
    config: ExperimentConfig,
    interview_index: int,
    interviewer_provider: Provider,
    interviewee_provider: Provider,
) -> InterviewResult:
    started_at = datetime.now(UTC)
    transcript: list[Message] = []

    interviewer_system = (
        f"{config.interviewer.system_prompt}\n\n"
        f"## Topic Guide\n{config.topic_guide}\n\n"
        f"When you have gathered enough information, call the `end_session` tool "
        f"to submit the completed questionnaire and end the interview."
    )
    interviewee_system = config.interviewee.system_prompt

    tools = interviewer_provider.build_tool_definition(config.questionnaire_schema)

    # The interviewer API expects alternating roles starting with "user"
    seed_message = Message(role="interviewee", content="Please begin the interview.")

    try:
        for turn in range(config.max_turns):
            # Interviewer turn
            interviewer_messages = [seed_message, *transcript]
            response = await interviewer_provider.send_interviewer_message(
                interviewer_messages, interviewer_system, tools
            )

            tool_call = response.tool_call
            if tool_call is not None and tool_call.tool_name == "end_session":
                if response.content:
                    transcript.append(
                        Message(role="interviewer", content=response.content)
                    )
                return InterviewResult(
                    interview_index=interview_index,
                    interviewer_model=config.interviewer.provider.model,
                    interviewee_model=config.interviewee.provider.model,
                    transcript=transcript,
                    questionnaire=tool_call.arguments,
                    started_at=started_at,
                    completed_at=datetime.now(UTC),
                    num_turns=turn + 1,
                    end_reason="end_session",
                )

            if response.content is None:
                raise RuntimeError(
                    f"Interviewer returned no content and no tool call on turn {turn}"
                )
            transcript.append(Message(role="interviewer", content=response.content))

            # Interviewee turn
            interviewee_messages = [seed_message, *transcript]
            response = await interviewee_provider.send_interviewee_message(
                interviewee_messages, interviewee_system
            )

            if response.content is None:
                raise RuntimeError(f"Interviewee returned no content on turn {turn}")
            transcript.append(Message(role="interviewee", content=response.content))

        # Exhausted max_turns
        return InterviewResult(
            interview_index=interview_index,
            interviewer_model=config.interviewer.provider.model,
            interviewee_model=config.interviewee.provider.model,
            transcript=transcript,
            questionnaire=None,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            num_turns=config.max_turns,
            end_reason="max_turns",
        )

    except Exception as exc:
        logger.exception("Interview %d failed", interview_index)
        return InterviewResult(
            interview_index=interview_index,
            interviewer_model=config.interviewer.provider.model,
            interviewee_model=config.interviewee.provider.model,
            transcript=transcript,
            questionnaire=None,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            num_turns=len(transcript) // 2,
            end_reason="error",
            error=str(exc),
        )
