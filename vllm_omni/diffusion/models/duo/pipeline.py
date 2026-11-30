# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native Omni step pipeline for causal Realization latent blocks.

One public execution segment is one block; persistent pages belong to a fenced
session, not to the transient segment/request. This is the latent stage only:
codec and AR condition connectors must supply the typed layout below.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

from .attention import RealizationPagedAttentionPlan
from .checkpoint import load_training_adapter
from .contracts import RealizationSequence
from .kernels import new_kv_finite
from .paged_cache import RealizationPagedCachePool
from .parallel import all_ranks_finite
from .transformer import DuoTransformer


@dataclass(frozen=True)
class RealizationBlockCondition:
    session_id: str
    fence: int
    block: int
    sequence: RealizationSequence
    seed: int
    prefix: RealizationSequence | None = None
    final: bool = False
    tenant: str = "local"


@dataclass
class _Session:
    fence: int
    next_block: int
    cache: object
    active: str | None = None
    tenant: str = "local"


class DuoPipeline(nn.Module):
    dummy_run_num_frames = 0
    supports_step_execution = True
    _dit_modules = ["transformer"]
    _encoder_modules = []
    _vae_modules = []

    def __init__(self, od_config, quant_config=None):
        super().__init__()
        if (
            od_config.cache_backend != "none"
            or od_config.enable_cpu_offload
            or od_config.enable_layerwise_offload
            or od_config.enable_distributed_layerwise_offload
            or od_config.parallel_config.use_hsdp
            or od_config.lora_path
        ):
            raise ValueError("Duo requires fixed adapter and resident weights; general quantization hooks disabled")
        if not od_config.step_execution:
            raise ValueError("Duo requires native step_execution=True")
        if od_config.enable_sleep_mode or od_config.host_weight_runtime_mode != "disabled":
            raise ValueError("Duo page/graph lifetimes do not support sleep or HWR")
        self.od_config = od_config
        self.options = od_config.model_config["duo"]
        if quant_config is not None or od_config.quantization_config is not None:
            raise ValueError("Duo requires BF16 Realization weights")
        self.transformer = DuoTransformer(od_config)
        model = Path(od_config.model)
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(model),
                subfolder="transformer",
                revision=od_config.revision,
                prefix="transformer.",
                fall_back_to_pt=False,
            )
        ]
        self.pool = None
        self.sessions = {}
        self.retired_fences = {}

    def load_weights(self, weights):
        loaded = self.transformer.load_weights((name.removeprefix("transformer."), value) for name, value in weights)
        if not loaded:
            raise ValueError("Missing Duo Realization backbone weights")
        load_training_adapter(
            self.transformer, self.options["adapter_path"], target_modules=self.options["adapter_modules"]
        )
        # The loader snapshots backbone names before LoRA wraps the linears.
        return {f"transformer.{name}" for name in loaded} | {name for name, _ in self.named_parameters()}

    def _pool(self):
        if self.pool is None:
            attn = self.transformer.blocks[0].attn
            self.pool = RealizationPagedCachePool(
                layers=len(self.transformer.blocks),
                heads=attn.num_kv_heads,
                head_dim=attn.head_dim,
                num_blocks=self.options.get("num_blocks", 512),
                page_size=self.options.get("page_size", 32),
                device=next(self.transformer.parameters()).device,
            )
        return self.pool

    def close_session(self, session_id, fence):
        session = self.sessions.get(session_id)
        if session is not None:
            if session.fence != fence:
                raise ValueError("Stale Realization session fence")
            self._pool().release(session.cache)
            self.sessions.pop(session_id)
            self.retired_fences[session_id] = fence

    def _commit_eager(self, sequence, cache):
        pool = self._pool()
        tx = pool.reserve(cache, sequence.groups)
        try:
            plan = RealizationPagedAttentionPlan(
                sequence.groups,
                cache,
                pool,
                capacity=self.options.get("kv_capacity", 32768),
                device=sequence.device,
            )
            self.transformer(
                sequence,
                torch.ones(1, device=sequence.device),
                cache=cache,
                commit=True,
                paged_runtime=(plan, pool, tx),
            )
            return pool.publish(tx, acknowledged=True, finite=self._finite_cache_write(pool, tx, sequence.device))
        except Exception:
            if tx.pending:
                pool.abort(tx)
            raise

    @staticmethod
    def _finite_cache_write(pool, tx, device):
        finite = new_kv_finite(pool.storage, tx.slots)
        return all_ranks_finite(finite, device)

    def prepare_encode(self, state, **kwargs):
        c = state.prepared_layout
        validate_condition(c)
        steps = state.sampling.num_inference_steps
        if steps is None:
            steps = 4
        if steps != 4 or state.sampling.guidance_scale not in (None, 1.0):
            raise ValueError("Duo Distill requires four steps and no CFG")
        from .sampling import sampling_grid

        grid, dts, next_times = sampling_grid(steps)
        device = next(self.transformer.parameters()).device
        c = replace(c, sequence=c.sequence.to(device), prefix=None if c.prefix is None else c.prefix.to(device))
        if self.options.get("compact_padding", False):
            from .contracts import compact_trailing_padding

            c = replace(
                c,
                sequence=compact_trailing_padding(c.sequence),
                prefix=None if c.prefix is None else compact_trailing_padding(c.prefix),
            )
        state.prepared_layout = c
        # Official duplex manager owns admission/expiry and invokes worker
        # lifecycle RPCs. Do not expire clean KV using an independent timer.
        c.sequence.validate()
        live = [g for g in c.sequence.groups if g.kind != "padding"]
        if (
            not live
            or not any(g.kind == "noisy" for g in live)
            or any(g.kind not in ("text", "noisy") or g.block != c.block for g in live)
            or len({g.sample for g in live}) != 1
            or torch.any(c.sequence.time_ids[c.sequence.text_indices] != 0)
            or any(
                torch.any(c.sequence.time_ids[ids] != 1) for ids in (c.sequence.video_indices, c.sequence.audio_indices)
            )
        ):
            raise ValueError("Invalid current Realization block domain/time ownership")
        pool = self._pool()
        session = self.sessions.get(c.session_id)
        # The official manager fences cancellation before admitting a new epoch.
        # Retire the interrupted epoch if its last chunk already completed.
        if session is not None and c.block == 0 and c.fence > session.fence:
            self.close_session(c.session_id, session.fence)
            session = None
        if session is None:
            if c.block != 0 or c.fence <= self.retired_fences.get(c.session_id, -1):
                raise ValueError("New Realization session needs block zero and fresh fence")
            if len(self.sessions) >= self.options.get("max_sessions", 4):
                raise MemoryError("Realization session capacity exhausted")
            # Retired IDs are bounded by rejecting further new IDs, never by
            # forgetting a fence and accidentally accepting stale conditions.
            if c.session_id not in self.retired_fences and len(
                set(self.retired_fences) | set(self.sessions)
            ) >= self.options.get("max_retired_sessions", 4096):
                raise MemoryError("Realization fence registry full; restart with a new engine epoch")
            cache = pool.empty()
            try:
                if c.prefix is not None:
                    c.prefix.validate()
                    if any(g.sample != live[0].sample for g in c.prefix.groups if g.kind != "padding"):
                        raise ValueError("Prefix sample differs from current condition")
                    cache = self._commit_eager(c.prefix, cache)
                session = _Session(c.fence, 0, cache, tenant=c.tenant)
                self.sessions[c.session_id] = session
            except Exception:
                pool.release(cache)
                raise
        if (
            session.fence != c.fence
            or session.tenant != c.tenant
            or session.next_block != c.block
            or session.active is not None
        ):
            raise ValueError("Duplicate/out-of-order Realization block or stale fence")
        rng = torch.Generator(device=c.sequence.device).manual_seed(c.seed % (2**63 - 1))
        video = torch.randn(c.sequence.video.shape, generator=rng, device=c.sequence.device, dtype=torch.float32)
        audio = torch.randn(c.sequence.audio.shape, generator=rng, device=c.sequence.device, dtype=torch.float32)
        noises = tuple(
            (
                torch.randn(video.shape, generator=rng, device=device, dtype=torch.float32),
                torch.randn(audio.shape, generator=rng, device=device, dtype=torch.float32),
            )
            for _ in range(steps - 1)
        )
        state.extra.update(
            realization_grid=grid,
            realization_dts=dts,
            realization_next_times=next_times,
            realization_noises=noises,
        )
        state.latents = torch.cat((video.flatten(), audio.flatten())).view(1, -1)
        state.prompt_embeds = c.sequence.refiner_text
        state.timesteps = torch.arange(steps + 1, device=c.sequence.device)  # separate clean segment
        state.extra.update(
            realization_condition=c,
            realization_session=session,
            realization_steps=steps,
            realization_ack=False,
            realization_history_rows_before=session.cache.length,
        )
        session.active = state.request_id
        return state

    def _sequence(self, state, clean=False):
        c = state.extra["realization_condition"]
        seq = c.sequence
        n = seq.video.numel()
        seq = seq.with_media(state.latents[0, :n].view_as(seq.video), state.latents[0, n:].view_as(seq.audio))
        return seq.as_clean() if clean else seq

    def denoise_step(self, input_batch, *, states=None, **kwargs):
        if not states:
            raise ValueError("Realization step needs runner states")
        outputs = {}
        for state in states:
            c = state.extra["realization_condition"]
            try:
                pool = self._pool()
                session = state.extra["realization_session"]
                steps = state.extra["realization_steps"]
                commit = state.step_index == steps
                seq = self._sequence(state, commit)
                times = (
                    torch.ones(1, device=seq.device)
                    if commit
                    else torch.tensor([1.0, state.extra["realization_grid"][state.step_index]], device=seq.device)
                )
                tx = pool.reserve(session.cache, seq.groups) if commit else None
                try:
                    plan = RealizationPagedAttentionPlan(
                        seq.groups,
                        session.cache,
                        pool,
                        capacity=self.options.get("kv_capacity", 32768),
                        device=seq.device,
                    )
                    (v, a), _ = self.transformer(
                        seq, times, cache=session.cache, commit=commit, paged_runtime=(plan, pool, tx)
                    )
                    if commit:
                        video, audio = seq.video, seq.audio
                    else:
                        dt = state.extra["realization_dts"][state.step_index]
                        video, audio = seq.video + v.float() * dt, seq.audio + a.float() * dt
                        if state.step_index < len(state.extra["realization_noises"]):
                            from .sampling import renoise

                            renoise(
                                (video, audio),
                                state.extra["realization_noises"][state.step_index],
                                state.extra["realization_next_times"][state.step_index],
                            )
                        if not all_ranks_finite(torch.isfinite(video).all() & torch.isfinite(audio).all(), seq.device):
                            raise FloatingPointError("Nonfinite Realization latent")
                    if commit:
                        finite = self._finite_cache_write(pool, tx, seq.device)
                        session.cache = pool.publish(tx, acknowledged=True, finite=finite)
                        window = self.options.get("history_blocks", 36)
                        session.cache = pool.evict(session.cache, c.block - window + 1)
                        state.extra["realization_ack"] = True
                    outputs[state.request_id] = torch.cat((video.flatten(), audio.flatten())).view(1, -1)
                except Exception:
                    if tx is not None and tx.pending:
                        pool.abort(tx)
                    raise
            except Exception:
                self.close_session(c.session_id, c.fence)
                raise
        return torch.cat([outputs[state.request_id] for state in states])

    def step_scheduler(self, state, noise_pred, **kwargs):
        # Runner result already includes the sampling update. Do NOT apply it a second time.
        if noise_pred is None or noise_pred.shape != state.latents.shape:
            raise ValueError("Realization runner output shape mismatch")
        state.latents = noise_pred.clone()
        state.step_index += 1

    def post_decode(self, state, **kwargs):
        c = state.extra["realization_condition"]
        session = state.extra["realization_session"]
        if not state.extra["realization_ack"] or state.step_index != state.extra["realization_steps"] + 1:
            raise RuntimeError("Realization output before mandatory clean GPU acknowledgement")
        seq = self._sequence(state)
        result = DiffusionOutput(
            custom_output={
                "payload": {
                    "video_latent": seq.video.detach().cpu().clone(),
                    "audio_latent": seq.audio.detach().cpu().clone(),
                },
                "metadata": {
                    **output_metadata(state, c),
                    "commit_nfe": 1,
                    "phase": "clean_committed",
                    "clean_committed": True,
                },
            }
        )
        session.next_block += 1
        session.active = None
        if c.final:
            self.close_session(c.session_id, c.fence)
        return result

    def release_step_request(self, state):
        # Official runner retirement hook; clean-completed requests have already
        # cleared session.active, so only interrupted work closes its KV.
        self.release_request(state.request_id)

    def release_request(self, request_id):
        for sid, session in tuple(self.sessions.items()):
            if session.active == request_id:
                self.close_session(sid, session.fence)

    def close(self):
        self.sessions.clear()
        if self.pool is not None:
            self.pool.close()


def validate_condition(c):
    """Cold admission checks, before session allocation or GPU execution."""
    if (
        not isinstance(c, RealizationBlockCondition)
        or not isinstance(c.session_id, str)
        or not c.session_id
        or not isinstance(c.tenant, str)
        or not c.tenant
        or type(c.fence) is not int
        or c.fence < 0
        or type(c.block) is not int
        or c.block < 0
        or type(c.seed) is not int
        or type(c.final) is not bool
    ):
        raise ValueError("Duo requires a typed fenced block condition")
    c.sequence.validate()
    if c.prefix is not None:
        if c.block != 0:
            raise ValueError("Realization prefix only allowed at initialization")
        c.prefix.validate()
        if any(g.kind not in ("reference", "shared", "padding") for g in c.prefix.groups):
            raise ValueError("Realization prefix contains mutable domains")
        if torch.any(c.prefix.time_ids != 0):
            raise ValueError("Realization prefix must use clean time zero")


def get_duo_pre_process_func(od_config):
    def preprocess(request):
        if request.prepared_layout is None:
            from .wire import condition_from_wire

            request.prepared_layout = condition_from_wire(request.prompt["additional_information"]["duo_condition"])

        validate_condition(request.prepared_layout)
        c = request.prepared_layout
        s = c.sequence
        # Runner InputBatch stacks latents/text. Model-specific geometry must
        # be part of native scheduler admission, not discovered after stacking.
        request.batch_compatibility_key = (
            "duo",
            tuple(
                (name, tuple(t.shape), str(t.dtype))
                for name in s.__dataclass_fields__
                if isinstance(t := getattr(s, name), torch.Tensor)
            ),
        )
        return request

    return preprocess


def output_metadata(state, c):
    return {
        "session_id": c.session_id,
        "fence": c.fence,
        "block": c.block,
        "denoise_nfe": state.extra["realization_steps"],
    }
