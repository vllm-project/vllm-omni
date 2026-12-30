# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native Omni step pipeline for BF16 causal-base Realization latent blocks."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn
from vllm.distributed import get_tp_group

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

from . import assembly, contracts, paged_cache
from .attention import RealizationPagedAttentionPlan
from .bundle import DuoBundlePlan, resolve_duo_bundle, resolve_weights_subfolder
from .checkpoint import load_training_adapter
from .contracts import RealizationSequence
from .kernels import new_kv_finite
from .paged_cache import RealizationPagedCache, RealizationPagedCachePool
from .transformer import DuoTransformer

CAUSAL_STAGE, CAUSAL_STEPS, CAUSAL_SHIFT = "causal", 50, 1.0
_FP32_GRID = torch.linspace(0.0, 1.0, CAUSAL_STEPS + 1, dtype=torch.float32)
CAUSAL_TIMES: tuple[float, ...] = tuple(_FP32_GRID[:-1].tolist())
CAUSAL_DTS: tuple[float, ...] = tuple((_FP32_GRID[1:] - _FP32_GRID[:-1]).tolist())


def _is_unit_real(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and float(v) == 1.0


def validate_sampling_schedule(*, stage: Any = None, steps: Any = None, shift: Any = None, guidance_scale: Any = None):
    """Enforce the sole supported causal-base schedule: ('causal', 50, 1.0) with no CFG."""
    if guidance_scale is not None and not _is_unit_real(guidance_scale):
        raise ValueError(f"Duo does not support CFG; guidance_scale must be None or 1.0, got {guidance_scale!r}")
    if stage is not None and (type(stage) is not str or stage != CAUSAL_STAGE):
        raise ValueError(f"Duo causal-base only supports sampling_stage='causal', got {stage!r}")
    if steps is not None and (type(steps) is not int or steps != CAUSAL_STEPS):
        raise ValueError(f"Duo causal-base requires sampling_steps={CAUSAL_STEPS}, got {steps!r}")
    if shift is not None and not _is_unit_real(shift):
        raise ValueError(f"Duo causal-base requires flow_shift={CAUSAL_SHIFT}, got {shift!r}")
    return CAUSAL_STAGE, CAUSAL_STEPS, CAUSAL_SHIFT


def sampling_grid(steps: Any = None, stage: Any = CAUSAL_STAGE, shift: Any = None) -> tuple[tuple[float, ...], ...]:
    validate_sampling_schedule(stage=stage, steps=steps, shift=shift)
    return CAUSAL_TIMES, CAUSAL_DTS


def make_time_tensor(values: tuple[float, ...] | list[float], *, device: Any, schedule_key: Any) -> torch.Tensor:
    """Create FP32 time vector annotated with an exact host key (no D2H sync)."""
    if not values or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values
    ):
        raise ValueError(f"Realization time values must be non-empty finite reals, got {values!r}")
    floats = [float(v) for v in values]
    tensor = torch.tensor(floats, dtype=torch.float32, device=device)
    setattr(tensor, "_h3_host_key", (schedule_key, tuple(struct.pack("!f", v) for v in floats)))
    return tensor


def all_ranks_finite(finite, device) -> bool:
    """Every rank acknowledges GPU completion before any rank publishes KV."""
    group = get_tp_group()
    status = torch.as_tensor(finite, dtype=torch.int32, device=device).reshape(1)
    if group.world_size > 1:
        torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MIN, group=group.device_group)
    return bool(status.item())


@dataclass
class _Session:
    fence: int
    next_block: int
    cache: RealizationPagedCache
    active: str | None = None
    tenant: str = "local"
    prefix_id: str | None = None
    history_costs: list[tuple[int, int]] = field(default_factory=list)
    budget_shared_rows: int = 0
    media_rows: int | None = None
    ordinary_history_cap: int | None = None
    pending_commit_pages: int = 0


def _text_rows(seq: RealizationSequence) -> int:
    return int(seq.text_valid_rows.item()) if seq.text_valid_rows is not None else seq.text_indices.numel()


def _ord_blocks(cache: RealizationPagedCache, anchors: int) -> set[int]:
    return {s.group.block for s in cache.spans if s.group.kind == "clean" and s.group.block >= anchors}


class DuoPipeline(nn.Module):
    dummy_run_num_frames = 0
    supports_step_execution = True
    _dit_modules: list[str] = ["transformer"]
    _encoder_modules: list[str] = []
    _vae_modules: list[str] = []

    def __init__(self, od_config, quant_config=None) -> None:
        super().__init__()
        off_attrs = ("enable_cpu_offload", "enable_layerwise_offload", "enable_distributed_layerwise_offload")
        bad = (
            od_config.cache_backend != "none"
            or od_config.parallel_config.use_hsdp
            or od_config.lora_path
            or not od_config.step_execution
            or od_config.enable_sleep_mode
            or od_config.host_weight_runtime_mode != "disabled"
            or any(getattr(od_config, a) for a in off_attrs)
        )
        if bad:
            raise ValueError("Duo requires resident step_execution=True without offload, sleep, HWR, or LoRA hooks")
        if quant_config is not None or getattr(od_config, "quantization_config", None) is not None:
            raise ValueError("Duo causal-base requires BF16 Realization weights")

        self.od_config = od_config
        opts = self.options = dict((od_config.model_config or {}).get("duo", {}))
        if opts.get("joint_execution") or opts.get("fp8_gemm"):
            raise ValueError("Duo does not support joint execution or online FP8 conversion")
        for key, lo in (("text_graph_buckets", 128), ("shared_graph_buckets", 1)):
            if opts.get(key) is not None:
                opts[key] = list(assembly._validate_boundaries(opts[key], name=key, min_last=lo))
        if opts.get("shared_graph_buckets") is not None and opts.get("text_graph_buckets") is None:
            raise ValueError("Shared graph buckets require text buckets")

        stage, steps, shift = validate_sampling_schedule(
            stage=opts.get("sampling_stage"), steps=opts.get("sampling_steps"), shift=opts.get("flow_shift")
        )
        opts.update(sampling_stage=stage, sampling_steps=steps, flow_shift=shift)
        for flag, default in (("compact_padding", False), ("merge_adapter", True)):
            if type(opts.setdefault(flag, default)) is not bool:
                raise ValueError(f"Realization {flag} must be explicit bool")
        int_specs = (
            ("first_gen_ref_chunks", 0, 10),
            ("kv_reset_chunks", 0, 20),
            ("reference_window_chunks", 0, None),
            ("history_blocks", 1, 36),
            ("max_sessions", 1, 4),
            ("clean_history_chunks", 0, None),
            ("training_token_budget", 128, None),
            ("kv_token_budget", 128, None),
        )
        for k, lo, df in int_specs:
            val = opts.setdefault(k, df) if df is not None else opts.get(k)
            if (df is not None or val is not None) and (type(val) is not int or val < lo):
                raise ValueError(f"Realization {k} must be an integer >={lo}, got {val!r}")
        if opts.get("clean_history_chunks") is not None and (opts["first_gen_ref_chunks"] or opts["kv_reset_chunks"]):
            raise ValueError("Realization clean_history_chunks cannot be combined with anchored KV or kv_reset")
        if opts.get("training_token_budget") is not None and opts.get("kv_token_budget") is not None:
            raise ValueError("Choose kv_token_budget or training_token_budget")

        self._bundle_plan: DuoBundlePlan | None = None
        mpath = opts.get("adapter_manifest_path")
        plan_root = opts.get("bundle_root") or (Path(mpath).parent if mpath else None)
        if plan_root is not None:
            vh = opts.get("verify_bundle_hashes", True)
            plan = resolve_duo_bundle(plan_root, verify_hashes=vh, require_duplex_assets=False)
            if (cid := opts.get("checkpoint_id")) is not None and cid != plan.release_name:
                raise ValueError(f"Adapter checkpoint_id {cid!r} disagrees with bundle {plan.release_name!r}")
            self._bundle_plan = plan

        self.transformer = DuoTransformer(od_config)
        model = self._bundle_plan.backbone_dir if self._bundle_plan is not None else Path(od_config.model)
        sub = resolve_weights_subfolder(model) if model.is_dir() else "transformer"
        src = DiffusersPipelineLoader.ComponentSource(str(model), sub, od_config.revision, "transformer.", False)
        self.weights_sources = [src]
        self.pool: RealizationPagedCachePool | None = None
        self.sessions: dict[str, _Session] = {}
        self.admitted_sessions: set[str] = set()
        self._time_table_cache: dict[tuple[Any, ...], tuple[tuple[torch.Tensor, ...], torch.Tensor]] = {}

    def load_weights(self, weights):
        loaded = self.transformer.load_weights((n.removeprefix("transformer."), v) for n, v in weights)
        if not loaded:
            raise ValueError("Missing Duo Realization backbone weights")
        opts = self.options
        kw: dict[str, Any] = {"plan": self._bundle_plan, "merge": opts.get("merge_adapter", True)}
        if self._bundle_plan is None:
            kw["target_modules"] = opts.get("adapter_modules")
            if (cid := opts.get("checkpoint_id")) is not None:
                kw["expected_checkpoint_id"] = cid
            if (msha := opts.get("source_manifest_sha256")) is not None:
                kw["expected_manifest_sha256"] = msha
        load_training_adapter(self.transformer, opts["adapter_path"], **kw)
        return {f"transformer.{n}" for n in loaded} | {n for n, _ in self.named_parameters()}

    def _pool(self) -> RealizationPagedCachePool:
        if self.pool is None:
            a, o = self.transformer.blocks[0].attn, self.options
            w = a.qkv_proj.weight
            self.pool = RealizationPagedCachePool(
                layers=len(self.transformer.blocks),
                heads=a.num_kv_heads,
                head_dim=a.head_dim,
                num_blocks=o.get("num_blocks", 1024),
                page_size=o.get("page_size", 32),
                dtype=w.dtype,
                device=w.device,
            )
        return self.pool

    def _plan(self, seq: RealizationSequence, cache: RealizationPagedCache, ch_chunks=None):
        cap = self.options.get("kv_capacity", 32768)
        return RealizationPagedAttentionPlan(
            seq.groups,
            cache,
            self._pool(),
            capacity=cap,
            device=seq.device,
            clean_history_chunks=ch_chunks,
            text_valid_rows=seq.text_valid_rows,
        )

    def _time_tables(self, device: torch.device, stage: str, steps: int, shift: float, grid: tuple[float, ...]):
        key = (device, stage, steps, float(shift))
        if (cached := self._time_table_cache.get(key)) is None:
            tag = (stage, steps, float(shift))
            denoise = tuple(make_time_tensor((1.0, t), device=device, schedule_key=(*tag, False)) for t in grid)
            cached = (denoise, make_time_tensor((1.0,), device=device, schedule_key=(*tag, True)))
            self._time_table_cache[key] = cached
        return cached

    def close_session(self, session_id: str, fence: int) -> None:
        if (session := self.sessions.get(session_id)) is not None:
            if session.fence != fence:
                raise ValueError("Stale Realization session fence")
            self._pool().release(session.cache)
            self.sessions.pop(session_id)
        self.admitted_sessions.discard(session_id)

    def _commit_kv(self, seq, cache, clean_time, *, clean_history_chunks=None, block_cache=None):
        pool = self._pool()
        tx = pool.reserve(cache, seq.groups)
        try:
            plan = self._plan(seq, cache, clean_history_chunks)
            rt = (plan, pool, tx)
            self.transformer(
                seq, clean_time, cache=cache, commit=True, paged_runtime=rt, validate=False, block_cache=block_cache
            )
            fin = all_ranks_finite(new_kv_finite(pool.storage, tx.slots), seq.device)
            return pool.publish(tx, acknowledged=True, finite=fin)
        except Exception:
            if tx.pending:
                pool.abort(tx)
            raise

    def _prospective_keep(self, c, sess, pool, blk_cost, ord_cap, anchors, need_pages, max_past) -> set[int]:
        """Compute ordinary clean blocks to keep (policy + physical/logical cap) BEFORE mutating cache."""
        opts, kept = self.options, _ord_blocks(sess.cache, anchors)
        if c.reset_media_cache and c.block:
            if c.prefix is None or sess.prefix_id is None:
                raise ValueError("Media reset needs the original reference/shared prefix")
            c.prefix.validate()
            if paged_cache.prefix_identity(c.prefix, namespace=f"{c.tenant}/duo/frame-v5") != sess.prefix_id:
                raise ValueError("Media reset cannot change prefix within an epoch; open a new session epoch")
            kept.clear()
        if (reset := opts.get("kv_reset_chunks", 20)) and c.block and c.block % reset == 0:
            kept = {b for b in kept if b == c.block - 1}
        if ref_win := opts.get("reference_window_chunks"):
            kept = {b for b in kept if b >= max(0, c.block + 1 - ref_win)}
        if ord_cap is not None and len(kept) > ord_cap:
            kept = set(sorted(kept)[-ord_cap:]) if ord_cap > 0 else set()
        if (t_budget := opts.get("training_token_budget")) is not None:
            anchor_cost = sum((cost for blk, cost in sess.history_costs if blk < anchors), 0)
            ord_e = [(blk, cost) for blk, cost in sess.history_costs if blk >= anchors and blk in kept]
            if drop := paged_cache.budget_drop_count(
                sess.budget_shared_rows + anchor_cost, [v for _, v in ord_e], blk_cost, t_budget
            ):
                kept -= {blk for blk, _ in ord_e[:drop]}
        spans = [
            s for s in sess.cache.spans if s.group.kind != "clean" or s.group.block < anchors or s.group.block in kept
        ]
        reclaimed = sum(len(s.block_ids) for s in sess.cache.spans if s not in spans)
        p_def = max(0, need_pages - (pool.native.get_num_free_blocks() + reclaimed))
        s_def = max(0, sum(s.group.end - s.group.start for s in spans) - max_past)
        return kept - paged_cache.select_capacity_drops(spans, anchors, p_def, s_def)

    def prepare_encode(self, state, **kwargs):
        c, opts = state.prepared_layout, self.options
        contracts.validate_condition(c)
        if c.session_id not in self.admitted_sessions:
            raise ValueError("Realization epoch is not admitted")
        ex = getattr(state.sampling, "extra_args", None) or {}
        if any(ex.get(k) is not None or getattr(state.sampling, k, None) is not None for k in ("sigmas", "timesteps")):
            raise ValueError("Duo causal-base does not accept custom sigmas or timesteps overrides")
        rs, ps = ex.get("realization_sampling_stage"), ex.get("sampling_stage")
        req_s, s_s = ex.get("sampling_steps"), state.sampling.num_inference_steps
        if (rs is not None and ps is not None and rs != ps) or (req_s is not None and s_s is not None and req_s != s_s):
            raise ValueError("Conflicting Realization sampling_stage or sampling_steps")
        stage, steps, shift = validate_sampling_schedule(
            stage=rs if rs is not None else ps,
            steps=s_s if s_s is not None else req_s,
            shift=ex.get("flow_shift"),
            guidance_scale=state.sampling.guidance_scale,
        )
        grid, dts = sampling_grid(steps, stage, shift)

        raw_seq, dev = c.sequence, self.transformer.blocks[0].attn.qkv_proj.weight.device
        seq = raw_seq
        if buckets := opts.get("text_graph_buckets"):
            if shared := opts.get("shared_graph_buckets"):
                seq = assembly.bucket_shared_sequence(seq, shared)
            seq = assembly.bucket_text_sequence(seq, buckets)
        seq, pre = seq.to(dev), (None if c.prefix is None else c.prefix.to(dev))
        if opts.get("compact_padding", False):
            seq = contracts.compact_trailing_padding(seq)
            pre = None if pre is None else contracts.compact_trailing_padding(pre)
        c = replace(c, sequence=seq, prefix=pre)
        contracts.validate_condition(c)
        live = [g for g in seq.groups if g.kind != "padding"]
        bad_dom = (
            not live
            or not any(g.kind == "noisy" for g in live)
            or any(g.kind not in ("text", "noisy") or g.block != c.block for g in live)
            or len({g.sample for g in live}) != 1
            or torch.any(seq.time_ids[seq.text_indices] != 0)
            or any(torch.any(seq.time_ids[i] != 1) for i in (seq.video_indices, seq.audio_indices))
        )
        if bad_dom:
            raise ValueError("Invalid current Realization block domain/time ownership")

        pool, sess = self._pool(), self.sessions.get(c.session_id)
        created, media_rows = sess is None, seq.video.shape[1] + seq.audio.shape[1]
        if created:
            if c.block != 0:
                raise ValueError("New Realization session needs block zero and fresh fence")
            if len(self.sessions) >= opts.get("max_sessions", 4):
                raise MemoryError("Realization session capacity exhausted")
            cache, prefix_id = pool.empty(), None
            try:
                if c.prefix is not None:
                    if any(g.sample != live[0].sample for g in c.prefix.groups if g.kind != "padding"):
                        raise ValueError("Prefix sample differs from current condition")
                    prefix_id = paged_cache.prefix_identity(c.prefix, namespace=f"{c.tenant}/duo/frame-v5")
                    pt = make_time_tensor((1.0,), device=dev, schedule_key=("prefix_commit", True))
                    cache = self._commit_kv(c.prefix, cache, pt)
                sess = _Session(c.fence, 0, cache, None, c.tenant, prefix_id, [], cache.length, media_rows)
            except Exception:
                pool.release(cache)
                raise
        else:
            assert sess is not None
            if (sess.fence, sess.tenant, sess.next_block, sess.active) != (c.fence, c.tenant, c.block, None):
                raise ValueError("Duplicate/out-of-order Realization block or stale fence")
            if sess.media_rows is not None and sess.media_rows != media_rows:
                raise ValueError(f"Realization media geometry changed mid-session: {media_rows} != {sess.media_rows}")

        mutated = False
        try:
            anchors, kv_cap = opts.get("first_gen_ref_chunks", 10), opts.get("kv_capacity", 32768)
            kv_b = opts.get("kv_token_budget")
            t_cap = max(128, seq.text_indices.numel())
            ord_cap = (
                None
                if kv_b is None
                else paged_cache.kv_ordinary_history_blocks(
                    sess.budget_shared_rows, media_rows, kv_b, anchor_blocks=anchors, text_rows=t_cap
                )
            )
            blk_cost, cur_vis = 2 * media_rows + _text_rows(raw_seq), media_rows + _text_rows(seq)
            if cur_vis > kv_cap:
                raise ValueError(f"Current block visible rows ({cur_vis}) exceed kv_capacity ({kv_cap})")
            req_pages = pool.pages_required(seq.as_clean().groups)
            need = req_pages + sum(s.pending_commit_pages for s in self.sessions.values() if s.active is not None)
            keep = self._prospective_keep(c, sess, pool, blk_cost, ord_cap, anchors, need, kv_cap - cur_vis)

            rng = torch.Generator(device=dev).manual_seed(c.seed % (2**63 - 1))
            video = torch.randn(seq.video.shape, generator=rng, device=dev, dtype=torch.float32)
            audio = torch.randn(seq.audio.shape, generator=rng, device=dev, dtype=torch.float32)
            tables, clean_t = self._time_tables(dev, stage, steps, shift, grid)
            bcache = None
            if hasattr(self.transformer, "prepare_block_cache") and not self.transformer.training:
                with torch.no_grad():
                    bcache = self.transformer.prepare_block_cache(seq)

            sess.cache = pool.retain(sess.cache, first_gen_ref_chunks=anchors, keep_ordinary=keep.__contains__)
            mutated = not created
            live_blks = {s.group.block for s in sess.cache.spans if s.group.kind == "clean"}
            sess.history_costs = [(blk, cost) for blk, cost in sess.history_costs if blk in live_blks]
            plan = self._plan(seq, sess.cache, opts.get("clean_history_chunks"))
            state.prepared_layout = c
            state.extra.update(
                realization_sampling_stage=stage,
                realization_flow_shift=shift,
                realization_denoise_plan=plan,
                realization_condition=c,
                realization_session=sess,
                realization_steps=steps,
                realization_ack=False,
                _run=(dts, tables, clean_t, bcache, blk_cost),
            )
            state.latents = torch.cat((video.flatten(), audio.flatten())).view(1, -1)
            state.prompt_embeds, state.timesteps = seq.refiner_text, torch.arange(steps + 1, device=dev)
        except Exception:
            if created:
                pool.release(sess.cache)
            elif mutated:
                self.close_session(c.session_id, c.fence)
            raise

        if created:
            self.sessions[c.session_id] = sess
        sess.ordinary_history_cap, sess.active, sess.pending_commit_pages = ord_cap, state.request_id, req_pages
        return state

    def _sequence(self, state, clean: bool = False) -> RealizationSequence:
        seq = state.extra["realization_condition"].sequence
        n = seq.video.numel()
        seq = seq.with_media(state.latents[0, :n].view_as(seq.video), state.latents[0, n:].view_as(seq.audio))
        return seq.as_clean() if clean else seq

    def denoise_step(self, input_batch, *, states=None, **kwargs):
        if not states:
            raise ValueError("Realization step needs runner states")
        outputs, opts = [], self.options
        anchors, ch_chunks = opts.get("first_gen_ref_chunks", 10), opts.get("clean_history_chunks")
        for state in states:
            ex = state.extra
            c, sess = ex["realization_condition"], ex["realization_session"]
            try:
                pool = self._pool()
                dts, tables, clean_t, raw_bc, blk_cost = ex["_run"]
                commit = state.step_index == ex["realization_steps"]
                seq, bc = self._sequence(state, commit), (raw_bc if not torch.is_grad_enabled() else None)
                if commit:
                    sess.cache = self._commit_kv(
                        seq, sess.cache, clean_t, clean_history_chunks=ch_chunks, block_cache=bc
                    )
                    sess.pending_commit_pages = 0
                    if opts.get("training_token_budget") is not None:
                        sess.history_costs.append((c.block, blk_cost))
                    elif (max_ord := sess.ordinary_history_cap) is not None:
                        blks = sorted(_ord_blocks(sess.cache, anchors))
                        if len(blks) > max_ord:
                            keep = set(blks[-max_ord:]) if max_ord > 0 else set()
                            sess.cache = pool.retain(
                                sess.cache, first_gen_ref_chunks=anchors, keep_ordinary=keep.__contains__
                            )
                    else:
                        first_b = c.block - opts.get("history_blocks", 36) + 1
                        sess.cache = pool.evict(sess.cache, first_b, first_gen_ref_chunks=anchors)
                    ex["realization_ack"] = True
                    video, audio = seq.video, seq.audio
                else:
                    rt = (ex["realization_denoise_plan"], pool, None)
                    t_step, dt = tables[state.step_index], dts[state.step_index]
                    (v, a), _ = self.transformer(
                        seq, t_step, cache=sess.cache, commit=False, paged_runtime=rt, validate=False, block_cache=bc
                    )
                    video, audio = seq.video + v.float() * dt, seq.audio + a.float() * dt
                    if not all_ranks_finite(torch.isfinite(video).all() & torch.isfinite(audio).all(), seq.device):
                        raise FloatingPointError("Nonfinite Realization latent")
                outputs.append(torch.cat((video.flatten(), audio.flatten())).view(1, -1))
            except Exception:
                self.close_session(c.session_id, c.fence)
                raise
        return torch.cat(outputs)

    def step_scheduler(self, state, noise_pred, **kwargs) -> None:
        if noise_pred is None or noise_pred.shape != state.latents.shape:
            raise ValueError("Realization runner output shape mismatch")
        state.latents, state.step_index = noise_pred.clone(), state.step_index + 1

    def post_decode(self, state, **kwargs) -> DiffusionOutput:
        ex = state.extra
        c, sess = ex["realization_condition"], ex["realization_session"]
        if (
            not ex.get("realization_ack")
            or state.step_index != ex["realization_steps"] + 1
            or sess.active != state.request_id
            or sess.next_block != c.block
        ):
            raise RuntimeError("Realization output before mandatory clean GPU acknowledgement")
        ex["realization_ack"] = False
        seq = self._sequence(state)
        payload = {"video_latent": seq.video.detach().cpu().clone(), "audio_latent": seq.audio.detach().cpu().clone()}
        meta = {
            "session_id": c.session_id,
            "fence": c.fence,
            "block": c.block,
            "denoise_nfe": ex["realization_steps"],
            "sampling_stage": ex.get("realization_sampling_stage", "causal"),
            "flow_shift": ex.get("realization_flow_shift", 1.0),
            "media_cache_reset": c.reset_media_cache,
            "commit_nfe": 1,
            "phase": "clean_committed",
            "clean_committed": True,
        }
        sess.next_block, sess.active = sess.next_block + 1, None
        if c.final:
            self.close_session(c.session_id, c.fence)
        return DiffusionOutput(custom_output={"payload": payload, "metadata": meta})

    def release_step_request(self, state) -> None:
        self.release_request(state.request_id)

    def release_request(self, request_id: str) -> None:
        for sid, s in tuple(self.sessions.items()):
            if s.active == request_id:
                self.close_session(sid, s.fence)

    def close(self) -> None:
        self.sessions.clear()
        self.admitted_sessions.clear()
        if self.pool is not None:
            self.pool.close()


def get_duo_pre_process_func(od_config):
    def preprocess(request):
        if request.prepared_layout is None:
            request.prepared_layout = contracts.condition_from_wire(
                request.prompt["additional_information"]["duo_condition"]
            )
        contracts.validate_condition(request.prepared_layout)
        s = request.prepared_layout.sequence
        key = tuple(
            (n, tuple(t.shape), str(t.dtype))
            for n in s.__dataclass_fields__
            if isinstance(t := getattr(s, n), torch.Tensor)
        )
        request.batch_compatibility_key = ("duo", key)
        return request

    return preprocess
