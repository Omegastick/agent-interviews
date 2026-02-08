from __future__ import annotations

import openai

from agent_interviews.models import ProviderConfig
from agent_interviews.providers.openai import OpenAIProvider


class OpenRouterProvider(OpenAIProvider):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.client = openai.AsyncOpenAI(
            api_key=config.api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://github.com/agent-interviews",
                "X-Title": "Agent Interviews",
            },
        )
