# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Instrumented recovery probes for the shared LingBot CUDA stability case."""

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.e2e.online_serving import test_lingbot_world_v2_stepwise as lifecycle
from vllm_omni.benchmarks.realtime_video.eval import write_json
from vllm_omni.platforms import current_omni_platform as platform


@dataclass(frozen=True)
class _Endpoint:
    host: str
    port: int
    model: str


def run_lifecycle_checks(host: str, port: int, model: str, image: Path, output: Path, *, memory_threshold: int) -> None:
    """Require usable follow-up sessions and record device-wide memory observations."""
    if type(memory_threshold) is not int or memory_threshold < 0:
        raise ValueError("Lifecycle memory threshold must be a nonnegative integer")
    if not image.is_file():
        raise ValueError("Lifecycle checks require a local image file")
    dies = platform.get_device_count()
    if dies < 1:
        raise ValueError("Lifecycle memory checks require visible devices")
    server = _Endpoint(host, port, model)
    cases = [
        (
            "stop_and_recover",
            lambda: lifecycle.test_lingbot_world_v2_stepwise_stop_during_paced_wait_releases_session(server),
        ),
        (
            "close_and_recover",
            lambda: lifecycle.test_lingbot_world_v2_stepwise_disconnect_releases_session(server, False),
        ),
        (
            "transport_loss_and_recover",
            lambda: lifecycle.test_lingbot_world_v2_stepwise_disconnect_releases_session(server, True),
        ),
    ]
    report: dict[str, object] = {"passed": False, "device_memory_growth_threshold_bytes": memory_threshold}
    verdicts: dict[str, dict[str, object]] = {name: {"status": "not_run"} for name, _ in cases}
    report["cases"] = verdicts

    def memory_used() -> list[int]:
        samples = []
        for device in range(dies):
            with platform.device(device):
                free, total = platform.get_device_memory()
            samples.append(total - free)
        return samples

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(lifecycle, "_IMAGE_PATH_OVERRIDE", str(image))
            for name, check in cases:
                verdicts[name] = {"status": "failed"}
                try:
                    baseline = memory_used()
                    verdicts[name]["baseline_bytes"] = baseline
                    check()
                    used = memory_used()
                    growth = [after - before for before, after in zip(baseline, used)]
                    verdicts[name].update(
                        used_bytes=used,
                        growth_bytes=growth,
                        growth_above_threshold=any(delta > memory_threshold for delta in growth),
                    )
                    verdicts[name]["status"] = "passed"
                finally:
                    write_json(output, report)
        report["passed"] = True
    finally:
        if error := sys.exc_info()[1]:
            report["error"] = f"{type(error).__name__}: {error}"
        write_json(output, report)
