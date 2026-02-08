#!/usr/bin/env bash
set -euo pipefail

echo "=== ruff check ==="
uv run ruff check src/ tests/

echo "=== ruff format ==="
uv run ruff format --check src/ tests/

echo "=== ty ==="
uv run ty check src/

echo "All checks passed!"
