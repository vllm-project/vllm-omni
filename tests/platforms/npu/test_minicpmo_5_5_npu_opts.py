# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for MiniCPM-o 5.5 Ascend 910B2 optimization helpers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.core.sched.pd_rotation import LocalPDRotator
from vllm_omni.worker.ngram_adapter import is_thinker_ngram

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
def test_pd_rotator_decode_budget_defaults_to_one_and_accepts_explicit_policy():
    base_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            session_mode="duplex",
            model_stage="llm",
            model_arch="MiniCPMO55OmniForConditionalGeneration",
        ),
        device_config=SimpleNamespace(device_type="npu"),
        additional_config={"minicpmo_duplex_split_prefill_decode": True},
    )
    default_rotator = LocalPDRotator.from_vllm_config(base_cfg)
    assert default_rotator is not None
    assert default_rotator._decode_budget == 1

    override_cfg = SimpleNamespace(
        model_config=base_cfg.model_config,
        device_config=base_cfg.device_config,
        additional_config={
            "minicpmo_duplex_split_prefill_decode": True,
            "minicpmo_duplex_decode_budget": 12,
        },
    )
    override_rotator = LocalPDRotator.from_vllm_config(override_cfg)
    assert override_rotator is not None
    assert override_rotator._decode_budget == 12

    for bad_budget in (0, -1, True, "12"):
        bad_cfg = SimpleNamespace(
            model_config=base_cfg.model_config,
            device_config=base_cfg.device_config,
            additional_config={
                "minicpmo_duplex_split_prefill_decode": True,
                "minicpmo_duplex_decode_budget": bad_budget,
            },
        )
        with pytest.raises(ValueError, match="minicpmo_duplex_decode_budget must be a positive integer"):
            LocalPDRotator.from_vllm_config(bad_cfg)


@pytest.mark.cpu
def test_pd_rotator_decode_budget_preserves_waiting_prefill_fairness(monkeypatch):
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.request_queue import create_request_queue
    from vllm.v1.request import RequestStatus

    from tests.core.sched.test_ar_generation_coalescing import prepare_schedule_boundary, scheduler
    from vllm_omni.core.sched.omni_ar_scheduler import VLLMScheduler

    s = scheduler()
    s.scheduler_reserve_full_isl = False
    s.num_sampled_tokens_per_step = 1
    s.prefill_capacity_bound = False
    s.async_kv_waiting = create_request_queue(s.policy)
    s.current_step = 0
    s.num_waiting_for_streaming_input = 0
    s._pd_rotator = LocalPDRotator(decode_next=True, decode_budget=3)

    for req in s.requests.values():
        req.resumable = True
    prompt, decode, *_ = s.requests.values()
    prompt.status = decode.status = RequestStatus.RUNNING
    prompt.num_computed_tokens = prompt.num_prompt_tokens - 1
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.num_output_placeholders = 1
    s.running = [prompt, decode]
    prepare_schedule_boundary(monkeypatch, s)

    seen: list[list[str]] = []

    def book(self, throttle_prefills=False):
        self.current_step += 1
        ids = [r.request_id for r in self.running if r.next_decode_eligible_step <= self.current_step]
        seen.append(ids)
        out = SchedulerOutput.make_empty()
        out.num_scheduled_tokens = dict.fromkeys(ids, 1)
        out.total_num_scheduled_tokens = len(ids)
        return out

    monkeypatch.setattr(VLLMScheduler, "schedule", book)
    for _ in range(8):
        s.schedule()
    # Decode runs at most 3 consecutive steps before yielding a fair prefill step.
    assert seen == [
        [decode.request_id],
        [decode.request_id],
        [decode.request_id],
        [prompt.request_id],
        [decode.request_id],
        [decode.request_id],
        [decode.request_id],
        [prompt.request_id],
    ]


@pytest.mark.cpu
def test_is_thinker_ngram_enables_minicpmo55_turn_on_npu():
    npu_turn = SimpleNamespace(
        speculative_config=SimpleNamespace(method="ngram"),
        model_config=SimpleNamespace(
            model_stage="llm",
            architecture="MiniCPMO55OmniForConditionalGeneration",
            session_mode="turn",
        ),
        device_config=SimpleNamespace(device_type="npu"),
    )
    assert is_thinker_ngram(npu_turn) is True

    npu_duplex = SimpleNamespace(
        speculative_config=npu_turn.speculative_config,
        model_config=SimpleNamespace(
            model_stage="llm",
            architecture="MiniCPMO55OmniForConditionalGeneration",
            session_mode="duplex",
        ),
        device_config=SimpleNamespace(device_type="npu"),
    )
    assert is_thinker_ngram(npu_duplex) is False

    cuda_turn = SimpleNamespace(
        speculative_config=npu_turn.speculative_config,
        model_config=npu_turn.model_config,
        device_config=SimpleNamespace(device_type="cuda"),
    )
    assert is_thinker_ngram(cuda_turn) is False


@pytest.mark.cpu
def test_supported_fused_params_accepts_full_vocab_minicpmo55():
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.models.minicpmo_talker_fused_decode import _supported_fused_params

    eos = 6561
    # MiniCPM-o 4.5 top-k/top-p profile.
    assert _supported_fused_params(((eos,), eos, (), 0.8, 100, 0.8, 0.0, 1.05, 0.0, 0.0, False), eos)
    # MiniCPM-o 5.5 full-vocabulary profile.
    assert _supported_fused_params(((eos,), eos, (), 0.65, -1, 1.0, 0.0, 1.05, 0.0, 0.0, False), eos)
    assert _supported_fused_params(((eos,), eos, (eos,), 0.65, 0, 1.0, 0.0, 1.0, 0.0, 0.0, False), eos)
    # Unsupported settings remain gated out.
    assert not _supported_fused_params(((eos,), eos, (), 0.0, -1, 1.0, 0.0, 1.05, 0.0, 0.0, False), eos)
    assert not _supported_fused_params(((eos,), eos, (), 0.65, 50, 0.9, 0.0, 1.05, 0.0, 0.0, False), eos)
    assert not _supported_fused_params(((eos,), eos, (), 0.65, -1, 0.9, 0.0, 1.05, 0.0, 0.0, False), eos)


@pytest.mark.cpu
def test_resolve_bucket_rows_maps_active_rows_to_smallest_bucket():
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.models.minicpmo_talker_fused_batch import _resolve_bucket_rows

    default_runner = SimpleNamespace(vllm_config=SimpleNamespace(additional_config={}))
    assert _resolve_bucket_rows(default_runner, 5) == 5

    bucketed_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(additional_config={"fused_batch_buckets": [2, 4, 8, 16]})
    )
    assert _resolve_bucket_rows(bucketed_runner, 2) == 2
    assert _resolve_bucket_rows(bucketed_runner, 3) == 4
    assert _resolve_bucket_rows(bucketed_runner, 5) == 8
    assert _resolve_bucket_rows(bucketed_runner, 13) == 16
    assert _resolve_bucket_rows(bucketed_runner, 17) is None


@pytest.mark.cpu
def test_install_sliced_prompt_logprobs_delegates_start0_and_matches_upstream(monkeypatch):
    pytest.importorskip("vllm_ascend")
    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.worker.gpu.sample import prompt_logprob as plp_mod

    from vllm_omni.platforms.npu.worker.npu_omni_model_runner import _install_sliced_prompt_logprobs

    # CPU-safe equivalents of the two leaf Triton kernels so upstream
    # PromptLogprobsWorker.compute_prompt_logprobs and compute_prompt_logprobs_with_chunking
    # run unmodified on CPU.
    def fake_get_ids(num_tokens, query_start_loc, idx_mapping, num_computed_tokens, all_token_ids):
        out = torch.empty((num_tokens,), dtype=torch.int64)
        for i in range(len(idx_mapping)):
            req_idx = int(idx_mapping[i].item())
            lo = int(query_start_loc[i].item())
            hi = int(query_start_loc[i + 1].item())
            comp = int(num_computed_tokens[req_idx].item())
            for off in range(hi - lo):
                pos = comp + 1 + off
                out[lo + off] = all_token_ids[req_idx, pos] if pos < all_token_ids.shape[1] else 0
        return out

    def cpu_topk_scores(logits, num_logprobs, token_ids, logits_mode=False):
        scores = logits.float() if logits_mode else torch.log_softmax(logits.float(), dim=-1)
        tgt_scores = scores.gather(1, token_ids.unsqueeze(1))
        ranks = (scores >= tgt_scores).sum(dim=-1, dtype=torch.int32)
        if num_logprobs > 0:
            top_vals, top_ids = torch.topk(scores, num_logprobs, dim=-1)
            out_ids = torch.cat([token_ids.unsqueeze(1), top_ids], dim=1)
            out_vals = torch.cat([tgt_scores, top_vals], dim=1)
        else:
            out_ids = token_ids.unsqueeze(1)
            out_vals = tgt_scores
        return LogprobsTensors(logprob_token_ids=out_ids, logprobs=out_vals, selected_token_ranks=ranks)

    monkeypatch.setattr(plp_mod, "get_prompt_logprobs_token_ids", fake_get_ids)
    monkeypatch.setattr(plp_mod, "compute_topk_scores", cpu_topk_scores)

    torch.manual_seed(7)
    vocab = 11
    weight = torch.randn(vocab, 6, dtype=torch.float32)

    def logits_fn(h: torch.Tensor) -> torch.Tensor:
        return h @ weight.t()

    def make_worker() -> plp_mod.PromptLogprobsWorker:
        w = plp_mod.PromptLogprobsWorker(max_num_reqs=4, device=torch.device("cpu"))
        return w

    def add_req(w: plp_mod.PromptLogprobsWorker, req_id: str, idx: int, num_plp: int | None, start: int) -> None:
        w.uses_prompt_logprobs[idx] = num_plp is not None
        w.num_prompt_logprobs[idx] = 0 if num_plp is None else num_plp
        w.prompt_logprob_start[idx] = start
        if num_plp is not None:
            w.in_progress_prompt_logprobs[req_id] = []

    # 1. Ordinary start=0 requests must delegate directly to the original method.
    orig_spy = MagicMock(return_value={"delegated": True})
    w_delegate = SimpleNamespace(
        uses_prompt_logprobs=np.array([True, False]),
        num_prompt_logprobs=np.array([1, 0], dtype=np.int32),
        prompt_logprob_start=np.array([0, 0], dtype=np.int32),
        in_progress_prompt_logprobs={"r0": []},
        logprobs_mode="raw_logprobs",
        compute_prompt_logprobs=orig_spy,
    )
    _install_sliced_prompt_logprobs(w_delegate)
    ordinary_batch = SimpleNamespace(
        idx_mapping_np=np.array([0, 1]),
        idx_mapping=torch.tensor([0, 1]),
        num_computed_prefill_tokens_np=np.array([0, 0]),
        prefill_len_np=np.array([6, 4]),
        num_scheduled_tokens=np.array([6, 4]),
        query_start_loc_np=np.array([0, 6, 10]),
        query_start_loc=torch.tensor([0, 6, 10]),
        num_tokens=10,
        req_ids=["r0", "r1"],
    )
    assert w_delegate.compute_prompt_logprobs(
        logits_fn,
        torch.randn(10, 6),
        ordinary_batch,
        torch.zeros((2, 16), dtype=torch.int64),
        torch.zeros((2,), dtype=torch.int32),
        np.array([6, 4]),
    ) == {"delegated": True}
    orig_spy.assert_called_once()

    # 2. Mixed ordinary (start=0, prompt_logprobs=-1) + suffix (start=5, prompt_logprobs=1)
    #    + non-logprob request, compared bit-for-bit against upstream PromptLogprobsWorker.
    ref_w = make_worker()
    pat_w = make_worker()
    _install_sliced_prompt_logprobs(pat_w)
    for w in (ref_w, pat_w):
        add_req(w, "ord_full", 0, -1, 0)
        add_req(w, "sfx_top1", 1, 1, 5)
        add_req(w, "no_plp", 2, None, 0)

    all_tokens = torch.randint(0, vocab, (4, 20), dtype=torch.int64)
    prompt_lens = np.array([5, 8, 4, 10], dtype=np.int32)
    hidden = torch.randn(17, 6)
    mixed_batch = SimpleNamespace(
        idx_mapping_np=np.array([0, 1, 2]),
        idx_mapping=torch.tensor([0, 1, 2]),
        num_computed_prefill_tokens_np=np.array([0, 0, 0]),
        prefill_len_np=np.array([5, 8, 4]),
        num_scheduled_tokens=np.array([5, 8, 4]),
        query_start_loc_np=np.array([0, 5, 13, 17]),
        query_start_loc=torch.tensor([0, 5, 13, 17]),
        num_tokens=17,
        req_ids=["ord_full", "sfx_top1", "no_plp"],
    )
    seen_rows: list[int] = []

    def counting_logits_fn(h: torch.Tensor) -> torch.Tensor:
        seen_rows.append(int(h.shape[0]))
        return logits_fn(h)

    ref_out = ref_w.compute_prompt_logprobs(
        logits_fn, hidden, mixed_batch, all_tokens, torch.zeros((4,), dtype=torch.int32), prompt_lens
    )
    pat_out = pat_w.compute_prompt_logprobs(
        counting_logits_fn, hidden, mixed_batch, all_tokens, torch.zeros((4,), dtype=torch.int32), prompt_lens
    )
    # Only 4 rows for ord_full + 2 rows for sfx_top1 = 6 rows (instead of 17).
    assert sum(seen_rows) == 6
    assert set(pat_out.keys()) == set(ref_out.keys()) == {"ord_full", "sfx_top1"}
    for rid in ("ord_full", "sfx_top1"):
        torch.testing.assert_close(pat_out[rid].logprob_token_ids, ref_out[rid].logprob_token_ids, rtol=0, atol=0)
        torch.testing.assert_close(pat_out[rid].logprobs, ref_out[rid].logprobs, rtol=0, atol=0)
        torch.testing.assert_close(pat_out[rid].selected_token_ranks, ref_out[rid].selected_token_ranks, rtol=0, atol=0)

    # 3. Chunked prefill across 3 chunks: before start, straddling start, and after start (including prompt_logprobs=-1).
    ref_chunk_w = make_worker()
    pat_chunk_w = make_worker()
    _install_sliced_prompt_logprobs(pat_chunk_w)
    for w in (ref_chunk_w, pat_chunk_w):
        add_req(w, "chunk_req", 3, -1, 5)

    full_hidden = torch.randn(10, 6)
    chunk_calls: list[int] = []

    def chunk_logits_fn(h: torch.Tensor) -> torch.Tensor:
        chunk_calls.append(int(h.shape[0]))
        return logits_fn(h)

    chunks = [(0, 3), (3, 7), (7, 10)]  # chunk0 entirely <5, chunk1 straddles 5, chunk2 >5
    ref_final = pat_final = None
    for lo, hi in chunks:
        n = hi - lo
        batch = SimpleNamespace(
            idx_mapping_np=np.array([3]),
            idx_mapping=torch.tensor([3]),
            num_computed_prefill_tokens_np=np.array([lo]),
            prefill_len_np=np.array([10]),
            num_scheduled_tokens=np.array([n]),
            query_start_loc_np=np.array([0, n]),
            query_start_loc=torch.tensor([0, n]),
            num_tokens=n,
            req_ids=["chunk_req"],
        )
        comp_t = torch.tensor([0, 0, 0, lo], dtype=torch.int32)
        ref_final = ref_chunk_w.compute_prompt_logprobs(
            logits_fn, full_hidden[lo:hi], batch, all_tokens, comp_t, prompt_lens
        )
        pat_final = pat_chunk_w.compute_prompt_logprobs(
            chunk_logits_fn, full_hidden[lo:hi], batch, all_tokens, comp_t, prompt_lens
        )
        if hi < 10:
            assert ref_final == pat_final == {}
    # Chunk 0 skipped logits_fn completely; chunk 1 scored 2 rows (5,6); chunk 2 delegated (3 rows).
    assert chunk_calls == [2, 3]
    assert ref_final is not None and pat_final is not None and "chunk_req" in pat_final
    torch.testing.assert_close(
        pat_final["chunk_req"].logprob_token_ids, ref_final["chunk_req"].logprob_token_ids, rtol=0, atol=0
    )
    torch.testing.assert_close(pat_final["chunk_req"].logprobs, ref_final["chunk_req"].logprobs, rtol=0, atol=0)
    torch.testing.assert_close(
        pat_final["chunk_req"].selected_token_ranks, ref_final["chunk_req"].selected_token_ranks, rtol=0, atol=0
    )


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_install_sliced_prompt_logprobs_matches_upstream_unmocked_on_npu():
    pytest.importorskip("torch_npu")
    pytest.importorskip("vllm_ascend")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

    from vllm_omni.platforms.npu.worker.npu_omni_model_runner import _install_sliced_prompt_logprobs

    device = torch.device("npu")
    torch.manual_seed(17)
    vocab = 32
    weight = torch.randn(vocab, 8, dtype=torch.float32, device=device)

    def logits_fn(h: torch.Tensor) -> torch.Tensor:
        return h @ weight.t()

    def add_req(w: PromptLogprobsWorker, req_id: str, idx: int, num_plp: int | None, start: int) -> None:
        w.uses_prompt_logprobs[idx] = num_plp is not None
        w.num_prompt_logprobs[idx] = 0 if num_plp is None else num_plp
        w.prompt_logprob_start[idx] = start
        if num_plp is not None:
            w.in_progress_prompt_logprobs[req_id] = []

    ref_w = PromptLogprobsWorker(max_num_reqs=4, device=device)
    pat_w = PromptLogprobsWorker(max_num_reqs=4, device=device)
    _install_sliced_prompt_logprobs(pat_w)
    for w in (ref_w, pat_w):
        add_req(w, "ord_full", 0, -1, 0)
        add_req(w, "sfx_top1", 1, 1, 5)
        add_req(w, "chunk_sfx", 2, -1, 4)

    all_tokens = torch.randint(0, vocab, (4, 16), dtype=torch.int64, device=device)
    prompt_lens = np.array([5, 8, 9, 4], dtype=np.int32)

    # Step 1: mixed ordinary (start=0, prompt_logprobs=-1) + suffix (start=5, prompt_logprobs=1)
    # + first chunk of chunk_sfx (0..5, straddling start=4).
    h1 = torch.randn(18, 8, dtype=torch.float32, device=device)
    b1 = SimpleNamespace(
        idx_mapping_np=np.array([0, 1, 2]),
        idx_mapping=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        num_computed_prefill_tokens_np=np.array([0, 0, 0]),
        prefill_len_np=np.array([5, 8, 9]),
        num_scheduled_tokens=np.array([5, 8, 5]),
        query_start_loc_np=np.array([0, 5, 13, 18]),
        query_start_loc=torch.tensor([0, 5, 13, 18], dtype=torch.int32, device=device),
        num_tokens=18,
        req_ids=["ord_full", "sfx_top1", "chunk_sfx"],
    )
    comp1 = torch.zeros((4,), dtype=torch.int32, device=device)
    ref1 = ref_w.compute_prompt_logprobs(logits_fn, h1, b1, all_tokens, comp1, prompt_lens)
    pat1 = pat_w.compute_prompt_logprobs(logits_fn, h1, b1, all_tokens, comp1, prompt_lens)
    assert set(pat1.keys()) == set(ref1.keys()) == {"ord_full", "sfx_top1"}
    for rid in ("ord_full", "sfx_top1"):
        torch.testing.assert_close(pat1[rid].logprob_token_ids, ref1[rid].logprob_token_ids, rtol=0, atol=0)
        torch.testing.assert_close(pat1[rid].logprobs, ref1[rid].logprobs, rtol=0, atol=0)
        torch.testing.assert_close(pat1[rid].selected_token_ranks, ref1[rid].selected_token_ranks, rtol=0, atol=0)

    # Step 2: final chunk of chunk_sfx (5..9, delegates to upstream and concatenates in-progress chunk).
    h2 = torch.randn(4, 8, dtype=torch.float32, device=device)
    b2 = SimpleNamespace(
        idx_mapping_np=np.array([2]),
        idx_mapping=torch.tensor([2], dtype=torch.int32, device=device),
        num_computed_prefill_tokens_np=np.array([5]),
        prefill_len_np=np.array([9]),
        num_scheduled_tokens=np.array([4]),
        query_start_loc_np=np.array([0, 4]),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32, device=device),
        num_tokens=4,
        req_ids=["chunk_sfx"],
    )
    comp2 = torch.tensor([0, 0, 5, 0], dtype=torch.int32, device=device)
    ref2 = ref_w.compute_prompt_logprobs(logits_fn, h2, b2, all_tokens, comp2, prompt_lens)
    pat2 = pat_w.compute_prompt_logprobs(logits_fn, h2, b2, all_tokens, comp2, prompt_lens)
    assert set(pat2.keys()) == set(ref2.keys()) == {"chunk_sfx"}
    torch.testing.assert_close(pat2["chunk_sfx"].logprob_token_ids, ref2["chunk_sfx"].logprob_token_ids, rtol=0, atol=0)
    torch.testing.assert_close(pat2["chunk_sfx"].logprobs, ref2["chunk_sfx"].logprobs, rtol=0, atol=0)
    torch.testing.assert_close(
        pat2["chunk_sfx"].selected_token_ranks, ref2["chunk_sfx"].selected_token_ranks, rtol=0, atol=0
    )


@pytest.mark.cpu
def test_causal_hift_fallback_warns_and_small_graph_cap_is_honored(monkeypatch, tmp_path):
    pytest.importorskip("vllm_ascend")
    from vllm_omni.model_executor.models.minicpmo_5_5 import code2wav as c2w_mod
    from vllm_omni.platforms.npu.models import minicpmo_4_5_code2wav as c2w_45_npu
    from vllm_omni.platforms.npu.models import minicpmo_5_5_code2wav as c2w_npu

    warn = Mock()
    monkeypatch.setattr(c2w_npu.logger, "warning_once", warn)
    monkeypatch.setattr(c2w_npu.NPUExactGraphRunner, "is_supported", lambda self: True)

    class _MinimalFlow:
        def __init__(self):
            self.encoder = torch.nn.Identity()
            self.decoder = SimpleNamespace(
                estimator=SimpleNamespace(t_embedder=SimpleNamespace(frequency_embedding_size=8))
            )

        def inference_chunk(self, *args, **kwargs):
            return args[0], {}

    created_runners: list[Any] = []
    real_runner_cls = c2w_npu.NPUExactGraphRunner

    def _capture_runner(*args, **kwargs):
        inst = real_runner_cls(*args, **kwargs)
        created_runners.append(inst)
        return inst

    monkeypatch.setattr(c2w_npu, "NPUExactGraphRunner", _capture_runner)

    # 1. Stub HiFT without istft_params logs a warning, skips HiFT graphs, keeps block_frames unchanged.
    hift_stub = torch.nn.Module()
    hift_stub.conv_pre = torch.nn.Conv1d(4, 4, 3)
    hift_stub.stft_window = torch.hann_window(16)
    decoder_stub = SimpleNamespace(
        flow=_MinimalFlow(),
        device=torch.device("cpu"),
        float16=False,
        hift=hift_stub,
        bounded_vocoder=SimpleNamespace(block_frames=16),
    )
    c2w_npu.enable_causal_flow_graphs(decoder_stub, 16, hift_fp16=True)
    warn.assert_called_once()
    assert decoder_stub.bounded_vocoder.block_frames == 16
    assert len(created_runners) == 1  # Only Flow runner created; HiFT graph skipped.

    # 2. Full HiFT with explicit small cap (max_graphs=1) caps HiFT runner at 1 instead of forcing 16.
    class _FullHift(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_pre = torch.nn.Conv1d(4, 4, 3)
            self.stft_window = torch.hann_window(16)
            self.istft_params = {"n_fft": 16, "hop_len": 4}

        def decode(self, x, s, finalize=True):
            return x

    created_runners.clear()
    decoder_full = SimpleNamespace(
        flow=_MinimalFlow(),
        device=torch.device("cpu"),
        float16=False,
        hift=_FullHift(),
        bounded_vocoder=SimpleNamespace(block_frames=16),
    )
    runner_small = c2w_npu.enable_causal_flow_graphs(decoder_full, 1)
    assert runner_small.max_graphs == 1
    assert len(created_runners) == 2
    assert created_runners[1].max_graphs == 1
    assert decoder_full.bounded_vocoder.block_frames == 50

    # 3. Explicit code2wav_max_hift_npu_graphs=0 with tts_hift_fp16=True via stage options
    #    warns, skips HiFT graphs, and keeps eager HiFT in FP32.
    warn.reset_mock()
    created_runners.clear()
    decoder_zero_hift = SimpleNamespace(
        flow=_MinimalFlow(),
        device=torch.device("cpu"),
        float16=False,
        hift=_FullHift(),
        bounded_vocoder=SimpleNamespace(block_frames=16),
    )
    monkeypatch.setattr(c2w_mod.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(c2w_45_npu, "prepare_code2wav_graph_runtime", Mock())
    monkeypatch.setattr(c2w_mod, "CausalVocoder", Mock(return_value=SimpleNamespace(decoder=decoder_zero_hift)))
    stage = c2w_mod.MiniCPMO55Code2Wav.__new__(c2w_mod.MiniCPMO55Code2Wav)
    stage.backend = stage._model_revision = stage._prompt_wav_override = None
    stage.model_path = str(tmp_path)
    stage.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex"),
        additional_config={
            "code2wav_enable_npu_graph": True,
            "code2wav_max_npu_graphs": 8,
            "code2wav_max_hift_npu_graphs": 0,
            "tts_hift_fp16": True,
        },
    )
    stage._build_backend()
    assert len(created_runners) == 1  # Only Flow runner created; HiFT capture disabled.
    assert created_runners[0].max_graphs == 8
    assert decoder_zero_hift.bounded_vocoder.block_frames == 16
    assert decoder_zero_hift.bounded_vocoder.model.conv_pre.weight.dtype == torch.float32
    warn.assert_called_once()
    warn_msg = warn.call_args.args[0] % warn.call_args.args[1:]
    assert "max_graphs=0" in warn_msg
    assert "tts_hift_fp16=True" in warn_msg
    assert "FP32" in warn_msg

    # 4. Explicit hift_max_graphs=0 with hift_fp16=False still warns about disabled HiFT capture.
    warn.reset_mock()
    created_runners.clear()
    decoder_zero_hift_fp32 = SimpleNamespace(
        flow=_MinimalFlow(),
        device=torch.device("cpu"),
        float16=False,
        hift=_FullHift(),
        bounded_vocoder=SimpleNamespace(block_frames=16),
    )
    c2w_npu.enable_causal_flow_graphs(decoder_zero_hift_fp32, 8, hift_fp16=False, hift_max_graphs=0)
    assert len(created_runners) == 1
    assert decoder_zero_hift_fp32.bounded_vocoder.block_frames == 16
    warn.assert_called_once()
    warn_msg_fp32 = warn.call_args.args[0] % warn.call_args.args[1:]
    assert "max_graphs=0" in warn_msg_fp32
    assert "tts_hift_fp16" not in warn_msg_fp32


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("active_rows", "bucket_rows", "mismatch"),
    [
        (3, 4, ""),
        (5, 8, ""),
        (7, 8, ""),
        (9, 16, ""),
        (15, 16, ""),
        (5, 8, "codec"),
        (9, 16, "untouched_kv"),
    ],
)
def test_fused_batch_qualifies_padded_active_widths_individually(monkeypatch, active_rows, bucket_rows, mismatch):
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.models import minicpmo_talker_fused_batch as fused_batch

    width = fused_batch.WIDTH
    total_kv_slots = bucket_rows * width + 4
    cache = torch.arange(total_kv_slots, dtype=torch.long)
    sentinel_slot = total_kv_slots - 1
    sentinel_initial = int(cache[sentinel_slot].item())

    # Active slots for active_rows (leaving sentinel_slot untouched).
    active_slots = torch.arange(active_rows * width, dtype=torch.long)
    step_slots = torch.full((width, bucket_rows), -1, dtype=torch.long)
    step_slots[:, :active_rows] = active_slots.view(active_rows, width).t()

    # Differing early-EOS lengths per row (row 0 stops at frame 3, others run full width).
    packed = torch.zeros(width, bucket_rows, 4, dtype=torch.long)
    packed[..., 1].fill_(1)
    packed[3:, 0, 1].fill_(0)
    packed[3:, 0, 2].fill_(1)
    packed[:, active_rows:, 1].fill_(0)
    packed[:, active_rows:, 2].fill_(1)

    graph = fused_batch.BatchedTalkerGraph.__new__(fused_batch.BatchedTalkerGraph)
    graph.rows = bucket_rows
    graph.capacity = fused_batch.CAPACITY
    graph.qualified = True
    graph.qualified_rows = {bucket_rows}
    graph.rejected_rows = set()
    graph.params = None
    graph.step_slots = step_slots
    graph.kv = [cache]
    graph.packed = packed
    graph.hidden_frames = torch.zeros(width, bucket_rows, 4, dtype=torch.bfloat16)

    def replay_fn():
        for r in range(active_rows):
            draws = 4 if r == 0 else width
            for f in range(draws):
                slot = int(step_slots[f, r].item())
                cache[slot] += 1
                graph.packed[f, r, 0] = cache[slot]
        if mismatch == "untouched_kv":
            cache[sentinel_slot] += 99

    graph.graph = Mock(replay=Mock(side_effect=replay_fn))
    graph.bind_step = Mock()

    # Build minimal metadata / runner / batch for active_rows.
    seq_lens = torch.tensor([32 + r * 5 for r in range(active_rows)], dtype=torch.int32)
    block_tables = torch.zeros((active_rows, fused_batch.CAPACITY // 128), dtype=torch.int32)
    meta = SimpleNamespace(seq_lens_device=seq_lens, block_tables=block_tables, slot_mapping=active_slots)
    graph.metadata = {"layer0": meta}

    batch = SimpleNamespace(
        num_reqs=active_rows,
        has_prefill=False,
        seq_lens_np=np.array([32 + r * 5 for r in range(active_rows)], dtype=np.int32),
        num_scheduled_tokens=np.full((active_rows,), width, dtype=np.int32),
    )
    descriptor = SimpleNamespace(num_reqs=active_rows, num_tokens=active_rows * width)
    inputs = {
        "model_intermediate_buffer": [{} for _ in range(active_rows)],
        "inputs_embeds": torch.zeros((active_rows * width, 4), dtype=torch.bfloat16),
        "positions": torch.arange(active_rows * width, dtype=torch.long),
    }

    stop_logits = torch.zeros((active_rows, width, 2), dtype=torch.float32)
    stop_logits[:, :, 0] = 1.0
    stop_logits[0, 3:, 0] = 0.0
    stop_logits[0, 3:, 1] = 1.0
    talker = SimpleNamespace(batch_stop_logits=stop_logits.reshape(-1, 2))

    def baseline_fn(*args, **kwargs):
        codes_list = []
        finished_list = []
        for r in range(active_rows):
            draws = 4 if r == 0 else width
            emitted = 3 if r == 0 else width
            row_codes = []
            for f in range(draws):
                slot = int(step_slots[f, r].item())
                cache[slot] += 1
                if f < emitted:
                    val = int(cache[slot].item())
                    if mismatch == "codec" and r == 0 and f == 0:
                        val += 7
                    row_codes.append(val)
            codes_list.append(torch.tensor(row_codes, dtype=torch.long))
            finished_list.append(torch.tensor(r == 0))
        return SimpleNamespace(multimodal_outputs={"codes": {"audio": codes_list}, "meta": {"finished": finished_list}})

    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={"fused_batch_buckets": [2, 4, 8, 16]},
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
            cache_config=SimpleNamespace(block_size=128),
        ),
        use_aux_hidden_state_outputs=False,
        model_state=SimpleNamespace(
            attn_metadata=graph.metadata,
            _request_token_spans=lambda b: [(i, i + width) for i in range(0, active_rows * width, width)],
        ),
        model=SimpleNamespace(talker=talker),
        _talker_fused_batch_graphs={bucket_rows: graph},
        _run_kstep_frames=Mock(side_effect=baseline_fn),
    )

    monkeypatch.setattr(fused_batch, "prepare_request", Mock(return_value=object()))
    commit_mock = Mock(return_value="padded-fused")
    monkeypatch.setattr(fused_batch, "commit_batch", commit_mock)

    # First call at active_rows must shadow-qualify against baseline (not blindly commit).
    first_res = fused_batch.run_fused_batch_step(runner, descriptor, inputs, batch, None)
    assert first_res != "padded-fused"
    assert runner._run_kstep_frames.call_count == 1
    assert int(cache[sentinel_slot].item()) == sentinel_initial
    commit_mock.assert_not_called()

    if mismatch:
        assert active_rows not in graph.qualified_rows
        assert active_rows in graph.rejected_rows
        # Exact bucket remains intact; subsequent padded calls fall back to baseline without replaying.
        assert graph.qualified is True
        assert runner._talker_fused_batch_graphs[bucket_rows] is graph
        fused_batch.run_fused_batch_step(runner, descriptor, inputs, batch, None)
        assert runner._run_kstep_frames.call_count == 2
        assert graph.graph.replay.call_count == 1
    else:
        assert active_rows in graph.qualified_rows
        assert active_rows not in graph.rejected_rows
        # Second call commits the qualified padded replay directly without invoking baseline.
        second_res = fused_batch.run_fused_batch_step(runner, descriptor, inputs, batch, None)
        assert second_res == "padded-fused"
        assert runner._run_kstep_frames.call_count == 1
        assert graph.graph.replay.call_count == 2
        assert int(cache[sentinel_slot].item()) == sentinel_initial


@pytest.mark.cpu
def test_fused_decode_params_mismatch_falls_back_and_native_mock_compat(monkeypatch):
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.models import minicpmo_talker_fused_decode as fused_decode

    eos = 6561
    params_a = ((eos,), eos, (), 0.65, -1, 1.0, 0.0, 1.05, 0.0, 0.0, False)
    params_b = ((eos,), eos, (), 0.8, 100, 0.8, 0.0, 1.05, 0.0, 0.0, False)

    # 1. Mismatched sampler params must fall back to baseline without replaying.
    graph = Mock(layer_names=("layer",), qualified=True, params=params_a)
    runner = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=512),
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=128)),
        model=object(),
        _talker_fused_graphs={128: graph},
        _run_kstep_frames=Mock(return_value="reference"),
    )
    live = SimpleNamespace(
        info={},
        metadata={"layer": object()},
        sampler={"params": params_b},
        request_id="req-mismatch",
    )
    monkeypatch.setattr(fused_decode, "prepare_step", lambda *args: live)
    batch = SimpleNamespace(seq_lens_np=np.array([64]))
    assert fused_decode.run_fused_step(runner, None, {}, batch, None) == "reference"
    graph.run.assert_not_called()

    # 2. Native duplex guard fallback still executes when mock graph has no explicit tuple params.
    native_graph = Mock(layer_names=("layer",), native_failed=False, native_checks=2)
    native_graph.run.return_value = (None, None)
    monkeypatch.setattr(fused_decode, "summarize", lambda _: (None, None, True, 0))
    native_runner = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=512),
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=128)),
        model=object(),
        _talker_fused_graphs={128: native_graph},
        _run_kstep_frames=Mock(return_value="reference"),
    )
    native_live = SimpleNamespace(
        info={"native_duplex": True},
        metadata={"layer": object()},
        request_id="req-native",
    )
    monkeypatch.setattr(fused_decode, "prepare_step", lambda *args: native_live)
    assert fused_decode.run_fused_step(native_runner, None, {}, batch, None) == "reference"
    native_graph.run.assert_called_once()
    native_graph.restore_kv.assert_called_once_with(native_graph.snapshot_kv.return_value)
