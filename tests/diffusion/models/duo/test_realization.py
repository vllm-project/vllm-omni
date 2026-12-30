# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract and P0 regression tests for Duo causal-base Realization."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace as Ns

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.duo import assembly, attention, contracts, paged_cache, pipeline, transformer
from vllm_omni.diffusion.models.minimax_h3.adaln_cache import MiniMaxH3RuntimeAdalnCache

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
SHARED_B, TEXT_B = (32, 64, 128), (16, 32, 64, 128)


@pytest.fixture(autouse=True)
def _mock_tp1(monkeypatch):
    import vllm.distributed

    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(pipeline, "all_ranks_finite", lambda f, _d: bool(torch.as_tensor(f).all().item()))


def _clean_blocks(cache) -> list[int]:
    return list(dict.fromkeys(s.group.block for s in cache.spans if s.group.kind == "clean"))


def _cond(s: int, t: int, *, block: int = 0, ref_fill=None, reset: bool = False, hw: int = 2):
    g = torch.Generator().manual_seed(1000 + s * 31 + t + block)
    ref = torch.full((24, 1, hw, hw), ref_fill) if ref_fill is not None else torch.randn(24, 1, hw, hw, generator=g)
    return assembly.assemble_condition(
        contracts.RealizationConditionTicket("call", 0, block),
        reference=ref,
        shared=torch.randn(s, 5120, generator=g),
        body=torch.randn(t, 5120, generator=g),
        shared_lengths=(s, 0) if s == 1 else (1, s - 1),
        seed=42 + block,
        reset_media_cache=reset,
    )


def _state(cond, *, steps=None, extra_args=None):
    sp = Ns(num_inference_steps=steps, guidance_scale=None, extra_args=extra_args or {})
    return Ns(request_id="r0", prepared_layout=cond, sampling=sp, extra={}, latents=None, timesteps=None, step_index=0)


def _od_cfg(duo_opts, quant_config=None):
    pc = Ns(use_hsdp=False, tensor_parallel_size=1, sequence_parallel_size=1)
    off = dict.fromkeys(
        ("enable_cpu_offload", "enable_layerwise_offload", "enable_distributed_layerwise_offload", "enable_sleep_mode"),
        False,
    )
    return Ns(
        **off,
        cache_backend="none",
        lora_path=None,
        step_execution=True,
        host_weight_runtime_mode="disabled",
        quantization_config=quant_config,
        parallel_config=pc,
        model_config={"duo": duo_opts},
    )


class _ConstVelTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        blk = nn.Module()
        blk.attn = Ns(
            num_kv_heads=2, head_dim=4, qkv_proj=Ns(weight=nn.Parameter(torch.zeros(1, dtype=torch.bfloat16)))
        )
        self.blocks, self.calls, self.cache_calls = nn.ModuleList([blk]), [], 0

    def prepare_block_cache(self, seq):
        self.cache_calls += 1
        return ("cached", seq.length)

    def forward(self, seq, times, *, cache=None, commit=False, paged_runtime, validate=True, block_cache=None):
        plan, pool, tx = paged_runtime
        self.calls.append((commit, getattr(times, "_h3_host_key", None), block_cache, plan.clean_history_chunks))
        if tx is not None:
            kv = torch.ones((seq.length, 2, 4), dtype=pool.storage.dtype)
            pool.write_layer(tx, 0, kv, kv)
        if commit:
            return (seq.video, seq.audio), tx.candidate
        return (torch.ones_like(seq.video), torch.ones_like(seq.audio)), cache


def _make_pipe(**extra_opts):
    pipe = pipeline.DuoPipeline.__new__(pipeline.DuoPipeline)
    nn.Module.__init__(pipe)
    pipe.transformer, pipe.pool, pipe.sessions = _ConstVelTransformer(), None, {}
    pipe.admitted_sessions, pipe._time_table_cache = {"call"}, {}
    pipe.eval()
    pipe.options = {
        "sampling_stage": "causal",
        "sampling_steps": 50,
        "flow_shift": 1.0,
        "first_gen_ref_chunks": 10,
        "kv_reset_chunks": 20,
        "history_blocks": 36,
        "num_blocks": 64,
        "page_size": 32,
        "kv_capacity": 4096,
        "max_sessions": 1,
        **extra_opts,
    }
    return pipe


def test_causal_50_step_clean_barrier_kv_dtype_and_block_cache():
    ref = torch.linspace(0.0, 1.0, 51, dtype=torch.float32)
    assert pipeline.sampling_grid() == (tuple(ref[:-1].tolist()), tuple((ref[1:] - ref[:-1]).tolist()))

    pipe = _make_pipe(kv_capacity=2)
    with pytest.raises(ValueError, match="KV capacity|kv_capacity"):
        pipe.prepare_encode(_state(_cond(4, 3)))
    assert (
        not pipe.sessions and pipe.pool.native.get_num_free_blocks() == 63 and pipe.pool.storage.dtype == torch.bfloat16
    )

    pipe.options.update(kv_capacity=4096, first_gen_ref_chunks=0, kv_reset_chunks=0, clean_history_chunks=2)
    st = _state(_cond(4, 3))
    pipe.prepare_encode(st)
    initial = st.latents.clone()
    assert pipe.transformer.cache_calls == 1 and len(st.timesteps) == 51
    with pytest.raises(RuntimeError, match="mandatory clean"):
        pipe.post_decode(st)
    with torch.no_grad():
        for _ in range(51):
            pipe.step_scheduler(st, pipe.denoise_step(None, states=[st]))
    calls = pipe.transformer.calls[1:]
    assert len(calls) == 51 and sum(c[0] for c in calls) == 1 and calls[-1][0] and pipe.transformer.cache_calls == 1
    assert all(c[1] is not None and c[2] is not None and c[3] == 2 for c in calls)
    res = pipe.post_decode(st)
    with pytest.raises(RuntimeError, match="mandatory clean"):
        pipe.post_decode(st)
    m, p = res.custom_output["metadata"], res.custom_output["payload"]
    assert (m["clean_committed"], m["denoise_nfe"], m["commit_nfe"]) == (True, 50, 1)
    flat = torch.cat((p["video_latent"].flatten(), p["audio_latent"].flatten())).view(1, -1)
    torch.testing.assert_close(flat, initial + 1.0, atol=1e-5, rtol=1e-5)

    plan, seq = st.extra["realization_denoise_plan"], st.extra["realization_condition"].sequence
    q, k = torch.zeros((seq.length, 4, 4)), torch.zeros((seq.length, 2, 4))
    with pytest.raises(TypeError, match="dtype mismatch"):
        plan.forward(q, k, k, pipe.pool, 0, 0.5)
    with pytest.raises(ValueError, match="geometry"):
        plan.forward(q[:-1].bfloat16(), k.bfloat16(), k.bfloat16(), pipe.pool, 0, 0.5)
    tx = pipe.pool.reserve(pipe.sessions["call"].cache, seq.as_clean().groups)
    with pytest.raises(TypeError, match="dtype mismatch"):
        pipe.pool.write_layer(tx, 0, k, k)
    pipe.pool.abort(tx)

    bad = _cond(4, 3)
    tids = bad.sequence.time_ids.clone()
    tids[-1] = 7
    with pytest.raises(ValueError, match="time_id"):
        contracts.validate_condition(replace(bad, sequence=replace(bad.sequence, time_ids=tids)))
    pipe.close()


def test_invalid_sampling_and_config_rejection():
    for bad in ({"stage": "dmd"}, {"steps": True}, {"shift": float("nan")}, {"guidance_scale": 1.5}):
        with pytest.raises(ValueError):
            pipeline.validate_sampling_schedule(**bad)
    for opts in (
        {"sampling_stage": "dmd"},
        {"text_graph_buckets": [16, 64]},
        {"shared_graph_buckets": [32, 64]},
        {"kv_reset_chunks": False},
        {"merge_adapter": 1},
        {"clean_history_chunks": 4, "first_gen_ref_chunks": 10},
        {"training_token_budget": 128, "kv_token_budget": 128},
    ):
        with pytest.raises(ValueError):
            pipeline.DuoPipeline(_od_cfg(opts))
    fp8 = Ns(quant_method="FP8_PER_CHANNEL_PER_TOKEN")
    for cls in (pipeline.DuoPipeline, transformer.DuoTransformer):
        with pytest.raises(ValueError, match="BF16"):
            cls(_od_cfg({}), quant_config=fp8)
    pipe, c0 = _make_pipe(), _cond(4, 3)
    with pytest.raises(ValueError):
        pipe.prepare_encode(_state(c0, steps=4))
    st_top = _state(c0)
    st_top.sampling.sigmas = [1.0, 0.0]
    with pytest.raises(ValueError, match="sigmas"):
        pipe.prepare_encode(st_top)
    pipe.close()


@pytest.mark.parametrize("poison", [1e6, float("nan")])
def test_bucket_noninterference_and_shrink_replay(poison):
    torch.manual_seed(7)
    cond = _cond(33, 17, block=1)
    bseq = assembly.bucket_text_sequence(assembly.bucket_shared_sequence(cond.sequence, SHARED_B), TEXT_B)
    oracle = contracts.dense_mask(bseq.refiner_groups, bseq.refiner_groups, "cpu", refiner=True)
    oracle[:, 33:64], oracle[:, 64 + 17 : 64 + 32] = False, False
    assert torch.equal(transformer.refiner_mask(bseq), oracle)
    wired = contracts.condition_from_wire(contracts.condition_to_wire(replace(cond, sequence=bseq)))
    assert torch.equal(wired.sequence.shared_valid_rows, bseq.shared_valid_rows)
    assert torch.equal(wired.sequence.text_valid_rows, bseq.text_valid_rows)

    G = contracts.RealizationGroup
    pool = paged_cache.RealizationPagedCachePool(
        layers=1, heads=2, head_dim=8, num_blocks=64, page_size=8, dtype=torch.float32, device="cpu"
    )
    tx = pool.reserve(pool.empty(), (G(0, -1, "reference", 0, 5), G(0, -1, "shared", 5, 15)))
    pool.write_layer(tx, 0, torch.randn(15, 2, 8), torch.randn(15, 2, 8))
    cache = pool.publish(tx, acknowledged=True, finite=True)
    seq14_raw = _cond(10, 14, block=1).sequence
    seq14 = assembly.bucket_text_sequence(assembly.bucket_shared_sequence(seq14_raw, SHARED_B), TEXT_B)
    plan = attention.RealizationPagedAttentionPlan(seq14.groups, capacity=2048, device="cpu")
    s_ptr, l_ptr, T = plan.slots.data_ptr(), plan.lengths.data_ptr(), seq14.text_indices.numel()
    m = seq14_raw.video_indices.numel() + seq14_raw.audio_indices.numel()
    qb, kb, vb = torch.zeros(seq14.length, 4, 8), torch.zeros(seq14.length, 2, 8), torch.zeros(seq14.length, 2, 8)
    for exp_upd, t_now in ((1, 14), (2, 5), (3, 14)):
        raw = _cond(10, t_now, block=1).sequence
        bseq = assembly.bucket_text_sequence(assembly.bucket_shared_sequence(raw, SHARED_B), TEXT_B)
        plan.update(bseq.groups, cache, pool, text_valid_rows=bseq.text_valid_rows)
        plan.update(bseq.groups, cache, pool, text_valid_rows=bseq.text_valid_rows)
        assert plan.metadata_updates == exp_upd and plan.slots.data_ptr() == s_ptr and plan.lengths.data_ptr() == l_ptr
        qr, kr, vr = torch.randn(raw.length, 4, 8), torch.randn(raw.length, 2, 8), torch.randn(raw.length, 2, 8)
        for dst, src in ((qb, qr), (kb, kr), (vb, vr)):
            dst.zero_()
            dst[:t_now], dst[T : T + m] = src[:t_now], src[t_now : t_now + m]
        kb[t_now:T] = vb[t_now:T] = poison
        for clean in (False, True):
            rs, bs = (raw.as_clean(), bseq.as_clean()) if clean else (raw, bseq)
            rp = attention.RealizationPagedAttentionPlan(rs.groups, cache, pool, capacity=2048, device="cpu")
            pp = (
                attention.RealizationPagedAttentionPlan(
                    bs.groups, cache, pool, capacity=2048, device="cpu", text_valid_rows=bs.text_valid_rows
                )
                if clean
                else plan
            )
            or_, op = rp.forward(qr, kr, vr, pool, 0, 8**-0.5), pp.forward(qb, kb, vb, pool, 0, 8**-0.5)
            torch.testing.assert_close(op[:t_now], or_[:t_now], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(op[T : T + m], or_[t_now : t_now + m], atol=1e-5, rtol=1e-5)
    pool.close()


def test_anchored_history_and_cache_atomicity(monkeypatch):
    G = contracts.RealizationGroup

    def commit(pool, cache, groups, val: float):
        tx, n = pool.reserve(cache, groups), groups[-1].end
        k = torch.full((n, pool.storage.shape[4], pool.storage.shape[5]), val, dtype=pool.storage.dtype)
        pool.write_layer(tx, 0, k, -k)
        return pool.publish(tx, acknowledged=True, finite=True)

    def blk_g(b: int):
        return (G(0, b, "text", 0, 2), G(0, b, "clean", 2, 5), G(0, b, "clean", 5, 7))

    pre_g = (G(0, -1, "reference", 0, 3), G(0, -1, "shared", 3, 5))
    for ps, A, R, W, mr, steps in ((3, 10, 20, 0, None, 42), (32, 10, 20, 21, 5, 22)):
        pool = paged_cache.RealizationPagedCachePool(
            layers=1, heads=1, head_dim=4, num_blocks=512, page_size=ps, dtype=torch.float32, device="cpu"
        )
        cache = commit(pool, pool.empty(), pre_g, 99.0)
        oracle: dict[int, tuple[tuple[int, ...], ...]] = {}
        cut = 0
        for b in range(steps):
            if b == mr:
                cache = pool.evict_media_reset(cache, first_gen_ref_chunks=A)
                oracle, cut = {k: v for k, v in oracle.items() if k < A}, b
            if R and b and b % R == 0:
                cache = pool.evict_reset(cache, b, first_gen_ref_chunks=A)
                oracle, cut = {k: v for k, v in oracle.items() if k < A or k == b - 1}, max(cut, b - 1)
            if W:
                first = max(0, b + 1 - W)
                cache = pool.evict(cache, first, first_gen_ref_chunks=A)
                oracle = {k: v for k, v in oracle.items() if k < A or k >= first}
            exp = set(range(min(b, A))) | set(range(max(cut, b + 1 - W if W else 0), b))
            assert set(_clean_blocks(cache)) == exp == set(oracle)
            for blk, exp_ids in oracle.items():
                spans = [s for s in cache.spans if s.group.kind == "clean" and s.group.block == blk]
                val = float(pool.storage[0, 0].flatten(0, 1)[spans[0].block_ids[0] * ps, 0, 0])
                assert tuple(s.block_ids for s in spans) == exp_ids and val == float(blk + 1)
            cache = commit(pool, cache, blk_g(b), float(b + 1))
            oracle[b] = tuple(s.block_ids for s in cache.spans if s.group.kind == "clean" and s.group.block == b)
        pool.close()
        assert pool.native.get_num_free_blocks() == 511

    pool = paged_cache.RealizationPagedCachePool(
        layers=1, heads=1, head_dim=4, num_blocks=32, page_size=4, dtype=torch.float32, device="cpu"
    )
    cache = commit(pool, pool.empty(), pre_g, 50.0)
    free0, orig_tensor = pool.native.get_num_free_blocks(), torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("oom")))
    with pytest.raises(RuntimeError, match="oom"):
        pool.reserve(cache, (G(0, 0, "clean", 0, 5),))
    monkeypatch.setattr(torch, "tensor", orig_tensor)
    assert pool.native.get_num_free_blocks() == free0 and pool._pending is None

    for b in range(4):
        cache = commit(pool, cache, blk_g(b), float(b + 1))
    lease0, free1 = cache.lease, pool.native.get_num_free_blocks()
    with pytest.raises(MemoryError):
        pool.evict_for_capacity(cache, required_pages=free1 + 10, first_gen_ref_chunks=2)
    assert cache.lease is lease0 and pool.native.get_num_free_blocks() == free1
    cache = pool.evict_for_capacity(cache, required_pages=free1 + 2, first_gen_ref_chunks=2)
    assert _clean_blocks(cache) == [0, 1, 3]

    pipe, c0 = _make_pipe(first_gen_ref_chunks=2, kv_capacity=4096), _cond(4, 3, ref_fill=0.0)
    pipe.pool = pool
    pid = paged_cache.prefix_identity(c0.prefix, namespace="local/duo/frame-v5")
    sess = pipeline._Session(0, 4, cache, prefix_id=pid, media_rows=63)
    pipe.sessions["call"] = sess
    with pytest.raises(ValueError, match="media geometry changed"):
        pipe.prepare_encode(_state(_cond(4, 3, block=4, ref_fill=0.0, hw=4)))
    with pytest.raises(ValueError, match="cannot change prefix"):
        pipe.prepare_encode(_state(_cond(4, 3, block=4, ref_fill=1.0, reset=True)))
    pipe.prepare_encode(_state(replace(_cond(4, 3, block=4, ref_fill=0.0, reset=True), prefix=c0.prefix)))
    assert _clean_blocks(sess.cache) == [0, 1]
    pool.close()


def test_adaln_cache_equivalence_and_sm120_default(monkeypatch):
    class _TinyCached(transformer.DuoTransformer):
        def __init__(self, max_bytes: int = 16 * 1024**2):
            nn.Module.__init__(self)
            self.adaln_cache, self._realization_weight_generation = MiniMaxH3RuntimeAdalnCache(max_bytes=max_bytes), 0
            self.time_embedder = nn.Linear(1, 16, dtype=torch.float32)
            self.lin, self.calls = nn.Linear(16, 16, dtype=torch.float32), 0

        def run_proj(self, times: torch.Tensor):
            temb = self.time_embedder(times[:, None])
            ok = self._prepare_adaln_cache(times, temb)
            try:

                def fn():
                    self.calls += 1
                    return self.lin(temb)

                return ok, self.adaln_cache.project("b.0", self.lin, temb, fn)
            finally:
                self._reset_adaln_prepare()

    torch.manual_seed(0)
    cached, uncached = _TinyCached().eval(), _TinyCached(0).eval()
    uncached.load_state_dict(cached.state_dict())
    tables = [
        pipeline.make_time_tensor((1.0, t), device="cpu", schedule_key=("causal", 50, 1.0, False))
        for t in pipeline.sampling_grid()[0][:5]
    ]
    with torch.no_grad():
        for _ in range(2):
            for tv in tables:
                ok, c_out = cached.run_proj(tv)
                assert ok and torch.equal(c_out, uncached.run_proj(tv)[1])
        assert (cached.adaln_cache.misses, cached.adaln_cache.hits, cached.calls) == (5, 5, 5)
        assert cached.run_proj(torch.tensor([1.0, 0.0]))[0] is False
        cached.lin.weight.add_(0.5)
        uncached.lin.weight.add_(0.5)
        assert torch.equal(cached.run_proj(tables[0])[1], uncached.run_proj(tables[0])[1])
        cached.invalidate_adaln_cache()
        assert cached._realization_weight_generation == 1 and cached.adaln_cache._bytes == 0
    cached._configure_adaln_cache({"adaln_cache": False, "adaln_cache_mb": 64})
    assert cached.adaln_cache.max_bytes == 0

    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as h3_b
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3_t

    class _Lin(nn.Module):
        def __init__(self, i, o, bias=True, params_dtype=torch.bfloat16, **_kw):
            super().__init__()
            n = sum(o) if isinstance(o, (list, tuple)) else o
            self.weight = nn.Parameter(torch.empty((n, i), dtype=params_dtype), requires_grad=False)
            self.bias = nn.Parameter(torch.empty(n, dtype=params_dtype), requires_grad=False) if bias else None

    class _QKV(_Lin):
        def __init__(
            self,
            hidden_size,
            head_size,
            total_num_heads,
            total_num_kv_heads=None,
            bias=False,
            params_dtype=torch.bfloat16,
            **_kw,
        ):
            nkv = total_num_kv_heads or total_num_heads
            super().__init__(hidden_size, (total_num_heads + 2 * nkv) * head_size, bias=bias, params_dtype=params_dtype)
            self.num_heads, self.num_kv_heads, self.head_size = total_num_heads, nkv, head_size

    for mod, names in (
        (h3_t, ("ColumnParallelLinear", "RowParallelLinear")),
        (h3_b, ("ColumnParallelLinear", "RowParallelLinear", "MergedColumnParallelLinear")),
    ):
        for name in names:
            monkeypatch.setattr(mod, name, _Lin)
    monkeypatch.setattr(h3_b, "QKVParallelLinear", _QKV)
    monkeypatch.setattr(
        h3_b,
        "build_attention",
        lambda *a, **kw: Ns(attn_backend=Ns(get_name=lambda: "SDPA"), add_schedule_candidate_check=lambda _: None),
    )
    monkeypatch.setattr(h3_b, "SiluAndMul", nn.Identity)
    monkeypatch.setattr(h3_t, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(h3_t.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(h3_t.current_omni_platform, "get_device_capability", lambda _: (12, 0))

    tf_cfg = {
        "num_layers": 1,
        "token_refiner_num_layers": 1,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "attention_head_dim": 4,
        "ffn_hidden_size": 8,
        "latents_dim": 4,
        "audio_latents_dim": 4,
        "patch_size": [1, 1, 1],
        "text_dim": 8,
        "timestep_input_dim": 4,
        "time_embed_hidden_size": 8,
        "time_embed_dim": 4,
        "rope_inv_freq_len": 2,
        "adaln_out_features": 144,
        "final_adaln_out_features": 16,
    }
    pc = Ns(tensor_parallel_size=1, sequence_parallel_size=1, ulysses_degree=1, use_hsdp=False, hsdp_shard_layers=-1)
    for cc_fn in (dict, Ns):
        orig: object = cc_fn()
        cfg = Ns(tf_model_config=tf_cfg, enforce_eager=True, cache_config=orig, model_config={}, parallel_config=pc)
        with torch.device("meta"):
            model = transformer.DuoTransformer(cfg)
        assert not model.adaln_cache.offload_weights and cfg.cache_config is orig
        assert model.adaln_cache.max_bytes == 1024 * 1024**2
        cfg.cache_config = cc_fn(minimax_h3_adaln_offload=True)
        with pytest.raises(ValueError, match="AdaLN offload"), torch.device("meta"):
            transformer.DuoTransformer(cfg)
