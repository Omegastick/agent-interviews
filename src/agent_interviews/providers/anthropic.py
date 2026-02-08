from __future__ import annotations

from typing import Any

import anthropic

from agent_interviews.models import (
    Message,
    ProviderConfig,
    ProviderResponse,
    ToolCall,
)
from agent_interviews.providers.base import Provider


class AnthropicProvider(Provider):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.client = anthropic.AsyncAnthropic(api_key=config.api_key, max_retries=5)

    async def send_interviewer_message(
        self,
        messages: list[Message],
        system_prompt: str,
        tools: list[dict[str, Any]],
    ) -> ProviderResponse:
        api_messages = self.build_messages(messages, role="interviewer")
        response = await self.client.messages.create(
            model=self.config.model,
            system=system_prompt,
            messages=api_messages,  # type: ignore[arg-type]
            tools=tools,  # type: ignore[arg-type]
            max_tokens=self.config.max_tokens,
        )
        return self._parse_response(response)

    async def send_interviewee_message(
        self,
        messages: list[Message],
        system_prompt: str,
    ) -> ProviderResponse:
        api_messages = self.build_messages(messages, role="interviewee")
        response = await self.client.messages.create(
            model=self.config.model,
            system=system_prompt,
            messages=api_messages,  # type: ignore[arg-type]
            max_tokens=self.config.max_tokens,
        )
        return self._parse_response(response)

    def build_tool_definition(self, schema: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "name": "end_session",
                "description": (
                    "Submit the completed questionnaire and end the interview session."
                ),
                "input_schema": schema,
            }
        ]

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

        if tool_call is not None:
            messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": tool_call.tool_call_id,
                            "name": tool_call.tool_name,
                            "input": tool_call.arguments,
                        }
                    ],
                }
            )

        return messages

    def _parse_response(self, response: Any) -> ProviderResponse:
        content_text = None
        tool_call = None

        for block in response.content:
            if block.type == "text":
                content_text = block.text
            elif block.type == "tool_use":
                tool_call = ToolCall(
                    tool_name=block.name,
                    tool_call_id=block.id,
                    arguments=block.input,
                )

        return ProviderResponse(content=content_text, tool_call=tool_call)
