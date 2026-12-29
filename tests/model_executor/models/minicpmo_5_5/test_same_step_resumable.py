# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Phase 45B tests: same-step resumable LISTEN slot reuse, 2D SGEMM/ring prewarm, and contiguous view copies."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.sample.sampler import Sampler

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.incremental_fbank import (
    _IFB_RING_POOL,
    _try_stack_contiguous_views,
    enable_incremental_fbank,
    process_incremental_fbank_cpu_batch,
    warmup_gpu_fbank,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import StreamingAudioGraphEncoder
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime
from vllm_omni.worker.model_states.omni_model_state import OmniModelState
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
def test_try_stack_contiguous_views_contracts() -> None:
    base = torch.arange(24, dtype=torch.float32).view(4, 2, 3)
    stacked = _try_stack_contiguous_views([base[i] for i in range(4)])
    assert stacked is not None and torch.equal(stacked, base)
    assert stacked.data_ptr() == base.data_ptr()

    raw = torch.arange(48, dtype=torch.float32).view(2, 4, 6).transpose(0, 1)  # (4, 2, 6)
    slices = [raw[i, :, 1:4] for i in range(4)]
    stacked_s = _try_stack_contiguous_views(slices)
    assert stacked_s is not None and torch.equal(stacked_s, torch.stack(slices, dim=0))

    assert _try_stack_contiguous_views([base[0], base[2], base[1]]) is None
    assert _try_stack_contiguous_views([base[3], base[2]]) is None
    assert _try_stack_contiguous_views([base[0], base[1].clone()]) is None
    assert _try_stack_contiguous_views([base[0]]) is None
    assert _try_stack_contiguous_views([base[0], base[1, :1]]) is None
    assert _try_stack_contiguous_views([base[0, :0], base[1, :0]]) is None
    z = torch.complex(base, base + 1)
    assert _try_stack_contiguous_views([z[0], z[1].conj()]) is None
    real = _try_stack_contiguous_views([z[1].real, z[2].real])
    assert real is not None and real.dtype == base.dtype and torch.equal(real, base[1:3])
    with torch.inference_mode():
        parent = base.clone()
        rows = _try_stack_contiguous_views([parent[1], parent[2]])
        assert rows is not None and rows.data_ptr() == parent[1].data_ptr()
        assert torch.equal(rows, base[1:3])


@pytest.mark.cpu
def test_materialize_deferred_prefill_embeds_contiguous_skips_foreach(monkeypatch) -> None:
    parent_a = torch.arange(32, dtype=torch.float32).view(4, 2, 4)
    parent_b = torch.arange(100, 148, dtype=torch.float32).view(4, 3, 4)
    const = torch.full((1, 4), 7.0, dtype=torch.float32)

    results = [
        {
            "_deferred_embed_parts": [const, parent_a[i], parent_b[i]],
            "_deferred_state": None,
            "_deferred_identity": None,
        }
        for i in range(4)
    ]

    def fail_foreach(*_args, **_kwargs):
        raise AssertionError("contiguous parent slices must not fall back to torch._foreach_copy_")

    monkeypatch.setattr(torch, "_foreach_copy_", fail_foreach)
    MiniCPMO45Stage0DuplexRuntime._materialize_deferred_prefill_embeds(results)
    for i, res in enumerate(results):
        expected = torch.cat([const, parent_a[i], parent_b[i]], dim=0)
        assert torch.equal(res["inputs_embeds"], expected)


@pytest.mark.cpu
def test_configure_streaming_processor_skips_discarded_mel_clone() -> None:
    class _FakeAudioProc:
        def __init__(self) -> None:
            self.mel_filters = np.ones((201, 80), dtype=np.float32)

    class _SentinelMel:
        def __deepcopy__(self, _memo):
            raise AssertionError("shared _streaming_mel_processor should not be cloned before set_streaming_mode")

    class MiniCPMOProcessor:
        def __init__(self) -> None:
            self.audio_processor = _FakeAudioProc()
            self._streaming_mel_processor: Any = _SentinelMel()
            self.reset_calls = 0

        def set_streaming_mode(self, **_kwargs) -> None:
            self._streaming_mel_processor = SimpleNamespace(fe=self.audio_processor)

        def reset_streaming(self) -> None:
            self.reset_calls += 1

    rt = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    rt.processor = MiniCPMOProcessor()
    rt._incremental_fbank = False
    rt._colocated_npu_duplex = False
    rt._stage_param = lambda _name, default: default
    st = SimpleNamespace(streaming_processor=None)
    configured = rt._configure_streaming_processor(st)
    assert configured is st.streaming_processor
    assert configured.reset_calls == 1
    assert configured._streaming_mel_processor.fe is configured.audio_processor
    assert configured.audio_processor is not rt.processor.audio_processor

    class InPlaceProcessor(MiniCPMOProcessor):
        def set_streaming_mode(self, **_kwargs) -> None:
            self._streaming_mel_processor.history.append(1)

    rt.processor = InPlaceProcessor()
    shared = SimpleNamespace(fe=rt.processor.audio_processor, history=[])
    rt.processor._streaming_mel_processor = shared
    for _ in range(2):
        configured = rt._configure_streaming_processor(SimpleNamespace(streaming_processor=None))
        assert configured._streaming_mel_processor.history == [1]
        assert configured._streaming_mel_processor.fe is configured.audio_processor
    assert shared.history == []


@pytest.mark.cpu
def test_slot_target_does_not_seed_model_device_key() -> None:
    rt = MiniCPMO55Stage0DuplexRuntime.__new__(MiniCPMO55Stage0DuplexRuntime)
    rt._batch_embed_cache_verified = True
    rt._model_device = lambda: torch.device("cpu")
    model_row = torch.ones(1, 4)
    rt._special_token_embed_cache = {(7, "cpu"): model_row, (7, "meta"): torch.empty_like(model_row, device="meta")}
    assert rt._cached_slot_embed(7, torch.empty(1, 4, device="meta")).is_meta
    assert rt._embed_token(7) is model_row


@pytest.mark.cpu
def test_finish_requests_preserves_same_step_resumable_listen_slots_and_tears_down_real_preemptions(
    monkeypatch,
) -> None:
    @dataclass
    class _FakeSchedOut:
        finished_req_ids: set[str] = field(default_factory=set)
        preempted_req_ids: set[str] = field(default_factory=set)
        scheduled_new_reqs: list[Any] = field(default_factory=list)
        total_num_scheduled_tokens: int = 1
        omni_checkpoint_ops: list[Any] = field(default_factory=list)

    class _FakeModelState(OmniModelState):
        def __init__(self) -> None:
            self.prefix_caching = False
            self.prompt_embeds_state = None
            self._has_mtp = False
            self.removed: list[int] = []
            self.preempted: list[tuple[str, int]] = []

        def _is_duplex_data_plane_request(self, _req: Any) -> bool:
            return True

        def on_request_preempted(self, req_id: str, req_index: int) -> None:
            self.preempted.append((req_id, req_index))

        def remove_request(self, req_index_or_id: int | str) -> None:
            self.removed.append(int(req_index_or_id))

    sp = SimpleNamespace(
        max_tokens=20,
        seed=0,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        stop_token_ids=(),
        bad_words_token_ids=None,
        logit_bias=None,
        allowed_token_ids=None,
        min_tokens=0,
        logprobs=None,
        prompt_logprobs=None,
        structured_outputs=None,
        extra_args=None,
    )

    def make_req(req_id: str, sid: str, tokens: list[int], num_computed: int, *, interruption: bool = False) -> Any:
        return SimpleNamespace(
            req_id=req_id,
            resumable=True,
            lora_request=None,
            mm_features=[],
            prompt_embeds=None,
            additional_information=None,
            sampling_params=sp,
            prefill_token_ids=list(tokens),
            prompt_len=len(tokens),
            num_computed_tokens=num_computed,
            block_ids=([0, 1],),
            model_intermediate_buffer={
                "duplex": {
                    "data_plane": True,
                    "session_id": sid,
                    "epoch": 0,
                    "payload": {"interruption": interruption},
                    "stage0_window": {},
                }
            },
        )

    runner = OmniGPUModelRunner.__new__(OmniGPUModelRunner)
    runner.model_state = _FakeModelState()
    runner.model = SimpleNamespace(uses_canvas_positions_for_duplex=True)
    runner.vllm_config = SimpleNamespace(kv_transfer_config=None)
    runner.block_tables = SimpleNamespace(redirect_writes_to_null_block=False)
    runner._mm_rng_state = None
    runner.is_last_pp_rank = True
    sampler = Sampler.__new__(Sampler)
    sampler.trace_replay_state = None
    sampler.logits_processors = (
        LogitBiasState.__new__(LogitBiasState),
        PenaltiesState.__new__(PenaltiesState),
        BadWordsState.__new__(BadWordsState),
    )
    runner.sampler = sampler
    runner.req_states = SimpleNamespace(
        req_id_to_index={"r_same": 0, "r_real_preempt": 1, "r_parked": 2, "r_interrupt": 3},
        prefill_len=SimpleNamespace(np=np.array([4, 4, 4, 4], dtype=np.int32)),
        num_computed_tokens_np=np.array([4, 4, 4, 4], dtype=np.int32),
        num_speculative_steps=0,
    )
    sp_sig = runner._resumable_sampling_signature(sp)
    runner._resumable_append_cache = {
        "r_same": (0, 4, sp_sig, [10, 11, 12, 13], ([0],), ("s0", 0)),
        "r_real_preempt": (1, 4, sp_sig, [10, 11, 12, 13], ([0],), ("s1", 0)),
        "r_parked": (2, 4, sp_sig, [10, 11, 12, 13], ([0],), ("s2", 0)),
        "r_interrupt": (3, 4, sp_sig, [10, 11, 12, 13], ([0],), ("s3", 0)),
    }

    super_seen: list[set[str]] = []

    def fake_super_finish(self, sched_out):
        super_seen.append(set(sched_out.preempted_req_ids))

    monkeypatch.setattr(GPUModelRunner, "finish_requests", fake_super_finish)

    out = _FakeSchedOut(
        finished_req_ids=set(),
        preempted_req_ids={"r_same", "r_real_preempt", "r_parked", "r_interrupt"},
        scheduled_new_reqs=[
            make_req("r_same", "s0", [10, 11, 12, 13, 14, 15], num_computed=4),
            # Real KV preemption resets num_computed < prev_prefill_len -> must still tear down!
            make_req("r_real_preempt", "s1", [10, 11, 12, 13, 14, 15], num_computed=0),
            # Interruption changes duplex identity -> must still tear down!
            make_req("r_interrupt", "s3", [10, 11, 12, 13, 14, 15], num_computed=4, interruption=True),
        ],
        total_num_scheduled_tokens=10,
    )
    runner.finish_requests(out)
    assert super_seen == [{"r_real_preempt", "r_parked", "r_interrupt"}]
    assert set(runner._resumable_append_cache.keys()) == {"r_same"}
    assert set(runner.model_state.removed) == {1, 2, 3}
    assert {rid for rid, _ in runner.model_state.preempted} == {"r_real_preempt", "r_parked", "r_interrupt"}

    # Revalidate after finish: a sampling change must release the retained slot
    # before stock admission, even when all slots were occupied.
    runner._staged_writes = SimpleNamespace(activate=nullcontext, deferred=nullcontext)
    runner._hidden_state_req_ids = set()

    def stock_add(self, sched_out):
        assert super_seen[-1] == {"r_same"}
        assert self.model_state.preempted[-1] == ("r_same", 0)
        assert self.model_state.removed[-1] == 0
        assert "r_same" not in self._resumable_append_cache

    monkeypatch.setattr(GPUModelRunner, "add_requests", stock_add)
    out.scheduled_new_reqs[0].sampling_params = SimpleNamespace(**{**vars(sp), "max_tokens": 21})
    runner.add_requests(out)
    assert len(super_seen) == 2 and not runner._same_step_resumed_req_ids

    def fail_admission(_out):
        raise ValueError("invalid sampling parameters")

    runner._same_step_resumed_req_ids = {"r_same"}
    monkeypatch.setattr(runner, "_prepare_request_admission", fail_admission)
    with pytest.raises(ValueError, match="invalid sampling parameters"):
        runner.add_requests(out)
    assert not runner._same_step_resumed_req_ids

    # Leading non-resumable request must stop same-step reuse for trailing
    # requests so super().add_requests() never sees an un-torn-down slot.
    super_seen.clear()
    runner.model_state.removed.clear()
    runner.model_state.preempted.clear()
    runner._resumable_append_cache = {
        "r_same": (0, 4, sp_sig, [10, 11, 12, 13], ([0],), ("s0", 0)),
        "r_real_preempt": (1, 4, sp_sig, [10, 11, 12, 13], ([0],), ("s1", 0)),
    }
    out_mixed = _FakeSchedOut(
        finished_req_ids=set(),
        preempted_req_ids={"r_same", "r_real_preempt"},
        scheduled_new_reqs=[
            make_req("r_real_preempt", "s1", [10, 11, 12, 13, 14, 15], num_computed=0),
            make_req("r_same", "s0", [10, 11, 12, 13, 14, 15], num_computed=4),
        ],
        total_num_scheduled_tokens=10,
    )
    runner.finish_requests(out_mixed)
    assert super_seen == [{"r_same", "r_real_preempt"}]
    assert runner._resumable_append_cache == {}
    assert set(runner.model_state.removed) == {0, 1}
    assert {rid for rid, _ in runner.model_state.preempted} == {"r_same", "r_real_preempt"}
    assert runner._same_step_resumed_req_ids == set()


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_fbank_ring_prefault_and_contiguous_norm_0ulp() -> None:
    from tests.model_executor.models.minicpmo_5_5.test_phase15b_shadow_lookahead_and_coalesce import _FakeMelProcessor

    dev = torch.device("cuda", torch.accelerator.current_device_index())
    rng = np.random.default_rng(2026)
    shared_mf = _FakeMelProcessor().feature_extractor.mel_filters.copy()
    n_sess = 4
    n_steps = 8  # Crosses 5s dynamic_log_norm switch!
    chunks = [
        [rng.standard_normal(16560 if step == 0 else 16000).astype(np.float32) * 0.25 for _ in range(n_sess)]
        for step in range(n_steps)
    ]

    cpu_procs = [_FakeMelProcessor() for _ in range(n_sess)]
    gpu_procs = [_FakeMelProcessor() for _ in range(n_sess)]
    for p in (*cpu_procs, *gpu_procs):
        p.feature_extractor.mel_filters = shared_mf
        assert enable_incremental_fbank(p)

    n_samples = int(gpu_procs[0].feature_extractor.n_samples)
    assert warmup_gpu_fbank(
        dev,
        mel_filters=shared_mf,
        max_batch=n_sess,
        n_samples=n_samples,
        out_dtype=torch.bfloat16,
    )
    assert len(_IFB_RING_POOL.get(n_samples + 32768, ())) >= min(n_sess, 32)

    streams = [torch.cuda.Stream(device=dev) for _ in range(2)]
    gpu_batches = []
    for step in range(n_steps):
        # No host fence between chunks: prefix maxima must follow the session.
        with torch.cuda.stream(streams[step % 2]):
            gpu_batches.append(
                process_incremental_fbank_cpu_batch(
                    [(gpu_procs[i], chunks[step][i]) for i in range(n_sess)],
                    device=dev,
                    out_dtype=torch.bfloat16,
                )
            )
    for stream in streams:
        stream.synchronize()
    for step, gpu_out in enumerate(gpu_batches):
        cpu_out = process_incremental_fbank_cpu_batch(
            [(cpu_procs[i], chunks[step][i]) for i in range(n_sess)],
            device=None,
        )
        for i in range(n_sess):
            c_t, c_info = cpu_out[i]
            g_t, g_info = gpu_out[i]
            assert g_t.is_cuda and g_t.dtype == torch.bfloat16
            assert c_info["emitted_frames"] == g_info["emitted_frames"]
            assert torch.equal(g_t.cpu().view(torch.uint16), c_t.to(dtype=torch.bfloat16).view(torch.uint16))


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_stage_mel_contiguous_cuda_skips_foreach(monkeypatch) -> None:
    dev = torch.device("cuda", torch.accelerator.current_device_index())
    enc = StreamingAudioGraphEncoder.__new__(StreamingAudioGraphEncoder)
    enc.device = dev
    enc.dtype = torch.bfloat16
    enc.chunk0_frames = 103
    enc._mel = torch.zeros((4, 80, 100), dtype=torch.bfloat16, device=dev)

    src_parent = torch.randn((4, 80, 100), dtype=torch.bfloat16, device=dev)
    mel_dst = torch.zeros((4, 80, 100), dtype=torch.bfloat16, device=dev)

    def fail_foreach(*_args, **_kwargs):
        raise AssertionError("contiguous CUDA mel slices must not call torch._foreach_copy_")

    monkeypatch.setattr(torch, "_foreach_copy_", fail_foreach)
    enc._stage_mel(mel_dst, [src_parent[i : i + 1] for i in range(4)])
    torch.cuda.current_stream(dev).synchronize()
    assert torch.equal(mel_dst, src_parent)

    enc._stage_mel(mel_dst, [mel_dst[i] for i in range(1, 4)])
    assert torch.equal(mel_dst[:3], src_parent[1:])
