# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Reuse MAGI-2 video KV while recomputing audio and text on Cache-DiT hits."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F
from vllm.logger import init_logger

from .cache_modes import SuffixPrediction
from .kv_storage import KVMode, KVPolicy, load_kv, store_kv
from .parallel import gather_sequence

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    from .modeling import Magi2Transformer

logger = init_logger(__name__)


class VideoCachePlan:
    """Keep the original middle blocks available when Cache-DiT wraps the stack."""

    def __init__(
        self, model: Magi2Transformer, config: DiffusionCacheConfig, *, policy: KVPolicy | None = KVPolicy("gpu")
    ) -> None:
        self.policy = policy
        layout = model.layout
        if layout.tp.world_size != 1 or layout.outer.world_size != 1 or layout.overlap or layout.advanced:
            raise ValueError("MAGI-2 modality caching requires TP1 and pure Ulysses without overlap chunks")
        if (
            not config.scm_steps_mask
            or config.scm_steps_policy != "static"
            or config.force_refresh_step_hint is not None
        ):
            raise ValueError("MAGI-2 modality caching requires a static scm_steps_mask without forced refresh")
        self.mask = tuple(config.scm_steps_mask)
        self.first = config.Fn_compute_blocks
        self.end = len(model.layers) - config.Bn_compute_blocks
        if not 0 < self.first < self.end < len(model.layers):
            raise ValueError("MAGI-2 modality caching requires nonempty front, middle and back blocks")
        self.layers = tuple(model.layers)[self.first : self.end]
        self.copy_engine = layout.copy_engine
        model.layers[self.end].register_forward_pre_hook(self._before_back)

    def _before_back(self, module: torch.nn.Module, args: tuple) -> None:
        """Replay in layer order before the back block's offload wrapper waits for its weights."""
        hidden, _, ctx = args
        cache = ctx.video_cache
        if cache is not None and cache.plan is self:
            cache.finish_middle(hidden, ctx.step_index)


class VideoCache:
    """Cache video KV per Ulysses head and shard the last rank's audio/text suffix for replay."""

    def __init__(
        self,
        model: Magi2Transformer,
        plan: VideoCachePlan,
        coords: torch.Tensor,
        modality: torch.Tensor,
        valid: int,
        video_rows: int,
    ) -> None:
        from .modeling import AUDIO, TEXT, VIDEO, ForwardContext

        self.plan = plan
        self.group = group = model.layout.sp
        self.video_rows = video_rows
        self.rows = valid - video_rows
        self.offset = video_rows - (group.world_size - 1) * (len(modality) // group.world_size)
        if self.offset < 0 or self.rows <= 0:
            raise ValueError("MAGI-2 modality caching requires the audio/text suffix to fit on the last rank")
        ids = modality[video_rows:valid]
        if (ids == VIDEO).any() or (ids[1:] < ids[:-1]).any():
            raise ValueError("MAGI-2 modality caching requires video followed by audio and text without references")
        self.storage: KVMode | None = "disabled" if plan.policy is None else None
        self.predictor: SuffixPrediction | None = None
        if group.rank == group.world_size - 1 and (plan.policy is None or plan.policy.offload == "never"):
            self.predictor = SuffixPrediction(int((ids == AUDIO).sum()))
        self.pad = -self.rows % group.world_size
        share = (self.rows + self.pad) // group.world_size
        local = slice(group.rank * share, (group.rank + 1) * share)
        self.ctx = ForwardContext(F.pad(ids, (0, self.pad), value=TEXT)[local], self.rows, [share] * group.world_size)
        self.rope = model.pre_adapter.rope(F.pad(coords[video_rows:valid], (0, 0, 0, self.pad))[local])
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.suffix: torch.Tensor | None = None

    def before_layer(self, index: int, step: int) -> tuple[VideoCache, int] | None:
        """Capture the last full step before each run of cache hits."""
        plan = self.plan
        if not plan.mask[step]:
            if index == plan.first:
                raise RuntimeError(f"MAGI-2 expected a Cache-DiT hit at step {step}")
        elif (
            self.storage != "disabled"
            and plan.first <= index < plan.end
            and step + 1 < len(plan.mask)
            and not plan.mask[step + 1]
        ):
            return self, index
        return None

    def capture(self, index: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Own the post-RoPE prefix before the copy engine reuses its temporary buffers."""
        if self.storage is None:
            policy = self.plan.policy
            assert policy is not None
            self.storage = policy.select(k, v, self.video_rows, len(self.plan.layers), self.group)
            if self.storage != "disabled":
                self.predictor = None
                self.suffix = None
            if self.group.rank == 0:
                logger.info("MAGI-2 video KV storage selected: %s", self.storage)
        if self.storage != "disabled":
            self.kv[index] = store_kv(k, v, self.video_rows, self.storage)

    def save_suffix(self, hidden: torch.Tensor, step: int) -> None:
        if self.group.rank == self.group.world_size - 1 and (self.predictor is not None or not self.plan.mask[step]):
            self.suffix = hidden[self.offset : self.offset + self.rows].clone()

    def finish_middle(self, hidden: torch.Tensor, step: int) -> None:
        """Overwrite only the non-video prediction before the back blocks consume it."""
        if self.predictor is not None:
            assert self.suffix is not None
            rows = hidden[self.offset : self.offset + self.rows]
            if self.plan.mask[step]:
                self.predictor.update(step, rows - self.suffix)
            else:
                rows.copy_(self.suffix + self.predictor.predict(step))
                logger.info("MAGI-2 predicted audio with ts_o1 and text with plain at step %d", step)
            self.suffix = None
        elif not self.plan.mask[step] and self.storage != "disabled":
            self.replay(hidden, step)

    def replay(self, hidden: torch.Tensor, step: int) -> None:
        """Replace the predicted non-video rows before the first back block."""
        group = self.group
        owner = group.world_size - 1
        suffix = self.suffix
        self.suffix = None
        if group.world_size > 1:
            assert group.group is not None
            if suffix is None:
                suffix = hidden.new_empty((self.rows, hidden.shape[1]))
            dist.broadcast(suffix, src=dist.get_global_rank(group.group, owner), group=group.group)
        assert suffix is not None
        local = F.pad(suffix, (0, 0, 0, self.pad)).chunk(group.world_size)[group.rank]
        # Full-length back blocks replace the short CE plans after every hit.
        # Keep the same sharding and avoid synchronizing to capture transient graphs.
        if self.plan.copy_engine:
            from vllm_omni.diffusion.distributed.a2a_permute import eager_ce_transfers

            transfers = eager_ce_transfers()
        else:
            transfers = nullcontext()
        with transfers:
            try:
                for index, layer in enumerate(self.plan.layers, self.plan.first):
                    self.ctx.replay_kv = load_kv(self.kv[index], hidden.device)
                    local = layer(local, self.rope, self.ctx)
            finally:
                self.ctx.replay_kv = None
        updated = gather_sequence(local, self.ctx.split_sizes, group)
        if group.rank == owner:
            hidden[self.offset : self.offset + self.rows].copy_(updated[: self.rows])
        if group.rank == 0:
            logger.info("MAGI-2 recomputed %d audio/text rows against cached video KV at step %d", self.rows, step)
        if step + 1 == len(self.plan.mask) or self.plan.mask[step + 1]:
            self.kv.clear()
