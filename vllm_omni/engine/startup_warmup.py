# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Attach a registered pipeline's startup warmup to the local serving process."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from filelock import AsyncFileLock
from vllm.utils.import_utils import resolve_obj_by_qualname

if TYPE_CHECKING:
    from vllm_omni.config.omni_config import StageConfigType
    from vllm_omni.config.stage_config import PipelineConfig


@dataclass(frozen=True)
class StartupWarmup:
    paths: dict[int, Path]
    run: Callable[[Any, dict[int, Path]], Awaitable[None]]

    async def execute(self, engine: Any, *, shared_dir: str | None = None) -> None:
        if shared_dir is None:
            await self.run(engine, self.paths)
            return
        directory = Path(shared_dir)
        done = directory / "startup-warmup.done"
        async with AsyncFileLock(directory / "startup-warmup.lock"):
            if not done.exists():
                await self.run(engine, self.paths)
                done.touch()


def configure_startup_warmup(
    pipeline: "PipelineConfig | None",
    stages: "Sequence[StageConfigType]",
    directory: Callable[[], str],
    *,
    local_stage_id: int | None = None,
) -> StartupWarmup | None:
    hook = getattr(pipeline, "startup_warmup", None)
    if hook is None:
        return None
    plugin = resolve_obj_by_qualname(hook)
    stages = [stage for stage in stages if local_stage_id is None or stage.stage_id == local_stage_id]
    stage_ids = plugin.select_stages(stages)
    if not stage_ids:
        return None
    root = Path(directory())
    paths = {stage_id: root / f"stage-{stage_id}-warmup" for stage_id in stage_ids}
    for stage in stages:
        if stage.stage_id in paths:
            stage.runtime_config.startup_warmup_path = str(paths[stage.stage_id])
    return StartupWarmup(paths, plugin.run)
