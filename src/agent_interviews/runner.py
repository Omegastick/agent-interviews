from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from agent_interviews.models import ExperimentConfig, InterviewResult
from agent_interviews.providers import create_provider

logger = logging.getLogger(__name__)


async def run_experiment(config: ExperimentConfig) -> list[InterviewResult]:
    from agent_interviews.interview import run_interview

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    semaphore = asyncio.Semaphore(config.max_concurrency)

    async def _run_one(index: int) -> InterviewResult:
        async with semaphore:
            interviewer_provider = create_provider(config.interviewer.provider)
            interviewee_provider = create_provider(config.interviewee.provider)
            result = await run_interview(
                config, index, interviewer_provider, interviewee_provider
            )
            # Persist each result individually so completed interviews survive a crash
            result_path = output_dir / f"interview_{index:04d}.json"
            result_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
            logger.info(
                "Interview %d completed: %s (%d turns)",
                index,
                result.end_reason,
                result.num_turns,
            )
            return result

    tasks = [_run_one(i) for i in range(config.num_interviews)]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    results: list[InterviewResult] = []
    for i, raw_result in enumerate(raw_results):
        if isinstance(raw_result, BaseException):
            logger.error("Interview %d raised an exception: %s", i, raw_result)
        else:
            results.append(raw_result)

    logger.info(
        "Experiment complete: %d/%d interviews succeeded",
        len(results),
        config.num_interviews,
    )
    return results
