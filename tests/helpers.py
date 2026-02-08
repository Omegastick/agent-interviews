from __future__ import annotations

from typing import Any

from agent_interviews.models import (
    Message,
    ProviderConfig,
    ProviderResponse,
    ToolCall,
)
from agent_interviews.providers.base import Provider


class FakeProvider(Provider):
    """A provider that returns scripted responses in order."""

    def __init__(self, responses: list[ProviderResponse]) -> None:
        config = ProviderConfig(
            provider="openai", model="fake-model", api_key="fake-key"
        )
        super().__init__(config)
        self.responses = list(responses)
        self._call_index = 0
        self.sent_messages: list[list[dict[str, Any]]] = []

    def _next_response(self) -> ProviderResponse:
        if self._call_index >= len(self.responses):
            raise RuntimeError(
                f"FakeProvider exhausted: received call {self._call_index + 1} "
                f"but only {len(self.responses)} responses were scripted"
            )
        response = self.responses[self._call_index]
        self._call_index += 1
        return response

    async def send_interviewer_message(
        self,
        messages: list[Message],
        system_prompt: str,
        tools: list[dict[str, Any]],
    ) -> ProviderResponse:
        api_messages = self.build_messages(messages, role="interviewer")
        self.sent_messages.append(api_messages)
        return self._next_response()

    async def send_interviewee_message(
        self,
        messages: list[Message],
        system_prompt: str,
    ) -> ProviderResponse:
        api_messages = self.build_messages(messages, role="interviewee")
        self.sent_messages.append(api_messages)
        return self._next_response()

    def build_tool_definition(self, schema: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"name": "end_session", "input_schema": schema}]

    def build_messages(
        self,
        transcript: list[Message],
        role: str,
        tool_call: ToolCall | None = None,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for msg in transcript:
            if msg.role == role:
                messages.append({"role": "assistant", "content": msg.content})
            else:
                messages.append({"role": "user", "content": msg.content})
        return messages
