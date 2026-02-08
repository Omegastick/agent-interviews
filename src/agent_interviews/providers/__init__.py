from __future__ import annotations

from typing import TYPE_CHECKING

from agent_interviews.providers.anthropic import AnthropicProvider
from agent_interviews.providers.base import Provider
from agent_interviews.providers.openai import OpenAIProvider
from agent_interviews.providers.openrouter import OpenRouterProvider

if TYPE_CHECKING:
    from agent_interviews.models import ProviderConfig

__all__ = [
    "AnthropicProvider",
    "OpenAIProvider",
    "OpenRouterProvider",
    "Provider",
    "create_provider",
]


def create_provider(config: ProviderConfig) -> Provider:
    match config.provider:
        case "anthropic":
            return AnthropicProvider(config)
        case "openai":
            return OpenAIProvider(config)
        case "openrouter":
            return OpenRouterProvider(config)
        case _:
            raise ValueError(f"Unknown provider: {config.provider}")
