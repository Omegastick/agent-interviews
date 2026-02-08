from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, model_validator


class Message(BaseModel):
    role: Literal["interviewer", "interviewee"]
    content: str


class ToolCall(BaseModel):
    tool_name: str
    tool_call_id: str
    arguments: dict[str, Any]


class ProviderResponse(BaseModel):
    content: str | None = None
    tool_call: ToolCall | None = None


class ProviderConfig(BaseModel):
    provider: Literal["anthropic", "openai", "openrouter"]
    model: str
    api_key: str | None = None
    api_key_env: str | None = None
    max_tokens: int = 4096

    @model_validator(mode="after")
    def resolve_api_key(self) -> ProviderConfig:
        if self.api_key is None and self.api_key_env is not None:
            self.api_key = os.environ.get(self.api_key_env)
            if self.api_key is None:
                raise ValueError(
                    f"Environment variable '{self.api_key_env}' is not set"
                )
        if self.api_key is None and self.api_key_env is None:
            raise ValueError("Either 'api_key' or 'api_key_env' must be provided")
        return self


class ModelConfig(BaseModel):
    provider: ProviderConfig
    system_prompt: str


class ExperimentConfig(BaseModel):
    interviewer: ModelConfig
    interviewee: ModelConfig
    topic_guide: str
    questionnaire_schema: dict[str, Any]
    num_interviews: int
    max_concurrency: int = 50
    max_turns: int = 20
    output_dir: str = "./output"


class InterviewResult(BaseModel):
    interview_index: int
    interviewer_model: str
    interviewee_model: str
    transcript: list[Message]
    questionnaire: dict[str, Any] | None = None
    started_at: datetime
    completed_at: datetime
    num_turns: int
    end_reason: Literal["end_session", "max_turns", "error"]
    error: str | None = None


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path) as f:
        data = yaml.safe_load(f)
    return ExperimentConfig(**data)
