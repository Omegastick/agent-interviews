from __future__ import annotations

import json
from typing import Any

import openai

from agent_interviews.models import (
    Message,
    ProviderConfig,
    ProviderResponse,
    ToolCall,
)
from agent_interviews.providers.base import Provider


class OpenAIProvider(Provider):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.client = openai.AsyncOpenAI(api_key=config.api_key)

    async def send_interviewer_message(
        self,
        messages: list[Message],
        system_prompt: str,
        tools: list[dict[str, Any]],
    ) -> ProviderResponse:
        api_messages = self.build_messages(messages, role="interviewer")
        all_messages = [
            {"role": "system", "content": system_prompt},
            *api_messages,
        ]
        response = await self.client.chat.completions.create(
            model=self.config.model,
            messages=all_messages,  # type: ignore[arg-type]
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
        all_messages = [
            {"role": "system", "content": system_prompt},
            *api_messages,
        ]
        response = await self.client.chat.completions.create(
            model=self.config.model,
            messages=all_messages,  # type: ignore[arg-type]
            max_tokens=self.config.max_tokens,
        )
        return self._parse_response(response)

    def build_tool_definition(self, schema: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "end_session",
                    "description": (
                        "Submit the completed questionnaire"
                        " and end the interview session."
                    ),
                    "parameters": schema,
                },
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
                    "content": None,
                    "tool_calls": [
                        {
                            "id": tool_call.tool_call_id,
                            "type": "function",
                            "function": {
                                "name": tool_call.tool_name,
                                "arguments": str(tool_call.arguments),
                            },
                        }
                    ],
                }
            )

        return messages

    def _parse_response(self, response: Any) -> ProviderResponse:
        choice = response.choices[0]
        if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
            tc = choice.message.tool_calls[0]
            arguments = json.loads(tc.function.arguments)
            return ProviderResponse(
                content=choice.message.content,
                tool_call=ToolCall(
                    tool_name=tc.function.name,
                    tool_call_id=tc.id,
                    arguments=arguments,
                ),
            )
        return ProviderResponse(content=choice.message.content)
