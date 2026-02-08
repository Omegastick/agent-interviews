from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from agent_interviews.models import (
    Message,
    ProviderConfig,
    ProviderResponse,
    ToolCall,
)


class Provider(ABC):
    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @abstractmethod
    async def send_interviewer_message(
        self,
        messages: list[Message],
        system_prompt: str,
        tools: list[dict[str, Any]],
    ) -> ProviderResponse:
        """Send a message as the interviewer, with tools available."""

    @abstractmethod
    async def send_interviewee_message(
        self,
        messages: list[Message],
        system_prompt: str,
    ) -> ProviderResponse:
        """Send a message as the interviewee, without tools."""

    @abstractmethod
    def build_tool_definition(self, schema: dict[str, Any]) -> list[dict[str, Any]]:
        """Convert a questionnaire JSON Schema into provider-native tool format."""

    @abstractmethod
    def build_messages(
        self,
        transcript: list[Message],
        role: str,
        tool_call: ToolCall | None = None,
    ) -> list[dict[str, Any]]:
        """Convert internal transcript to provider-native message format.

        Args:
            transcript: The conversation transcript.
            role: Either "interviewer" or "interviewee" — the perspective
                  from which to build the messages. Messages from this role
                  become "assistant", and messages from the other role become
                  "user".
            tool_call: If provided, append a tool result message at the end.
        """
