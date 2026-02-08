from __future__ import annotations

import pytest
import yaml
from typer.testing import CliRunner

from agent_interviews.cli import app

runner = CliRunner()


@pytest.fixture
def valid_config_file(tmp_path):
    config_data = {
        "interviewer": {
            "provider": {
                "provider": "openai",
                "model": "gpt-4o",
                "api_key": "sk-test",
            },
            "system_prompt": "You are an interviewer.",
        },
        "interviewee": {
            "provider": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "api_key": "sk-test",
            },
            "system_prompt": "You are being interviewed.",
        },
        "topic_guide": "Ask about AI.",
        "questionnaire_schema": {
            "type": "object",
            "properties": {"rating": {"type": "integer"}},
        },
        "num_interviews": 5,
    }
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.dump(config_data))
    return config_file


class TestCLI:
    def test_dry_run(self, valid_config_file):
        result = runner.invoke(app, [str(valid_config_file), "--dry-run"])
        assert result.exit_code == 0
        assert "Configuration valid" in result.output
        assert "gpt-4o" in result.output
        assert "gpt-4o-mini" in result.output
        assert "5" in result.output

    def test_dry_run_with_overrides(self, valid_config_file):
        result = runner.invoke(
            app,
            [
                str(valid_config_file),
                "--dry-run",
                "--output-dir",
                "/tmp/test-output",
                "--max-concurrency",
                "10",
            ],
        )
        assert result.exit_code == 0
        assert "/tmp/test-output" in result.output
        assert "10" in result.output

    def test_invalid_config(self, tmp_path):
        bad_config = tmp_path / "bad.yaml"
        bad_config.write_text("not_valid: true")
        result = runner.invoke(app, [str(bad_config), "--dry-run"])
        assert result.exit_code != 0

    def test_missing_config_file(self):
        result = runner.invoke(app, ["/nonexistent/config.yaml", "--dry-run"])
        assert result.exit_code != 0
