# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for MiniMax-H3 streaming batch text pre-encoding (StreamPreEncode)."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.diffusion import diffusion_engine as de_mod
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3i
from vllm_omni.diffusion.models.minimax_h3.encoder import (
    MiniMaxH3Qwen3VLEncoder,
    MiniMaxH3Qwen3VLTextModel,
)
from vllm_omni.diffusion.sched.interface import (
    CachedRequestData,
    DiffusionRequestStatus,
    DiffusionSchedulerOutput,
    _AdmissionWaitDecision,
)
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _build_toy_qwen_encoder() -> MiniMaxH3Qwen3VLEncoder:
    torch.manual_seed(23)
    cfg = SimpleNamespace(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000.0, "mrope_section": [2, 1, 1]},
    )
    encoder = MiniMaxH3Qwen3VLEncoder("unused", device=torch.device("cpu"), load_model=False)
    encoder.image_token_id = 120
    encoder.video_token_id = 121
    encoder.vision = SimpleNamespace(config=SimpleNamespace(spatial_merge_size=2))
    encoder.text_model = MiniMaxH3Qwen3VLTextModel(
        group=SimpleNamespace(rank_in_group=0, world_size=1),
        config=cfg,
        selected_layer=2,
        dtype=torch.float32,
    )
    with torch.no_grad():
        for name, param in encoder.text_model.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            else:
                param.normal_(0.0, 0.05)
    return encoder


def test_encode_ids_batch_causal_parity_and_multimodal_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = _build_toy_qwen_encoder()
    seq_a = torch.tensor([3, 7, 11, 2, 19], dtype=torch.int64)
    seq_b = torch.tensor([5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53], dtype=torch.int64)
    seq_c = torch.tensor(list(range(10, 31)), dtype=torch.int64)

    serial = [encoder.encode_ids(seq) for seq in (seq_a, seq_b, seq_c)]
    batched = encoder.encode_ids_batch([seq_a, seq_b, seq_c])

    assert len(batched) == 3
    for got, ref in zip(batched, serial, strict=True):
        assert got.shape == ref.shape
        assert got.dtype == torch.bfloat16
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)

    seq_c_alt = seq_c.clone()
    seq_c_alt[5:] = 99
    batched_alt = encoder.encode_ids_batch([seq_a, seq_b, seq_c_alt])
    assert torch.equal(batched[0], batched_alt[0])
    assert torch.equal(batched[1], batched_alt[1])

    mm_seq = torch.tensor([4, encoder.image_token_id, 8], dtype=torch.int64)
    called_serial: list[int] = []

    def spy_encode_ids(ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        del kwargs
        called_serial.append(int(ids.numel()))
        return torch.zeros((int(ids.numel()), 32), dtype=torch.bfloat16)

    def fail_batched(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("_encode_batch_pure_text must not run when multimodal tokens are present")

    monkeypatch.setattr(encoder, "encode_ids", spy_encode_ids)
    monkeypatch.setattr(encoder, "_encode_batch_pure_text", fail_batched)
    out_mm = encoder.encode_ids_batch([seq_a, mm_seq])
    assert len(out_mm) == 2
    assert called_serial == [int(seq_a.numel()), int(mm_seq.numel())]


def test_stream_pre_encode_end_to_end_serving_wave_and_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = object.__new__(h3i.MiniMaxH3ImagePipeline)
    pipe.device = torch.device("cpu")
    pipe._dit_rank = 0
    pipe._dit_world = 1
    pipe.text_encoder_tp_size = 1
    pipe._pre_encoded_by_rid = {}
    pipe.text_encoder = SimpleNamespace(encode_ids_batch=lambda ids: [])

    batch_calls: list[list[str]] = []
    fallback_calls: list[str] = []
    seen_hiddens: list[torch.Tensor] = []

    def fake_batch(prompts: list[str]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        batch_calls.append(list(prompts))
        return [
            (torch.full((len(p), 4), float(idx + 1), dtype=torch.bfloat16), torch.zeros(len(p)))
            for idx, p in enumerate(prompts)
        ]

    def fake_parse(req: Any) -> dict[str, Any]:
        return {
            "prompt": req.prompt,
            "references": [],
            "width": 32,
            "height": 32,
            "canvas": (32, 32),
            "seed": 0,
            "steps": 1,
            "generator_device": "cpu",
            "output_type": "latent",
        }

    def fake_encode_text(prompt: str, refs: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        del refs
        fallback_calls.append(prompt)
        return torch.full((len(prompt), 4), 99.0, dtype=torch.bfloat16), torch.zeros(len(prompt))

    def fake_denoise(*, hidden: torch.Tensor, **_kw: Any) -> torch.Tensor:
        seen_hiddens.append(hidden)
        return torch.zeros((1, 4 * h3i._LATENT_CHANNELS), dtype=torch.float32)

    monkeypatch.setattr(pipe, "_encode_texts_batch", fake_batch)
    monkeypatch.setattr(pipe, "_parse_request", fake_parse)
    monkeypatch.setattr(pipe, "_noise_rows", lambda *_a, **_kw: torch.zeros((1, 4 * h3i._LATENT_CHANNELS)))
    monkeypatch.setattr(pipe, "_encode_references", lambda *_a, **_kw: [])
    monkeypatch.setattr(pipe, "_encode_text", fake_encode_text)
    monkeypatch.setattr(pipe, "_resident_dit_layers_on_device", lambda: nullcontext())
    monkeypatch.setattr(pipe, "_denoise", fake_denoise)

    runner = object.__new__(DiffusionModelRunner)
    runner.pipeline = pipe
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = runner

    rpc_calls: list[tuple[str, tuple[Any, ...]]] = []

    def dispatch_rpc(method: str, *, args: tuple[Any, ...] = (), **_kw: Any) -> Any:
        rpc_calls.append((method, args))
        return getattr(worker, method)(*args)

    def _mk_req(rid: str, prompt: Any) -> SimpleNamespace:
        return SimpleNamespace(request_id=rid, prompt=prompt, is_dummy_run_request_id=lambda _id: False)

    req_r0 = _mk_req("r0", "sunset")
    req_r1 = _mk_req("r1", "mountain")
    req_r2 = _mk_req("r2", "sunset")
    req_mm = _mk_req("r_mm", {"prompt": "edit", "multi_modal_data": {"image": ["img.png"]}})
    states = {
        "r0": SimpleNamespace(req=req_r0, is_finished=lambda: False),
        "r1": SimpleNamespace(req=req_r1, is_finished=lambda: False),
        "r2": SimpleNamespace(req=req_r2, is_finished=lambda: False),
        "r_mm": SimpleNamespace(req=req_mm, is_finished=lambda: False),
    }

    eng = object.__new__(DiffusionEngine)
    eng.od_config = SimpleNamespace(step_execution=False, parallel_config=SimpleNamespace(data_parallel_size=1))
    eng.dp_concurrent = False
    eng._cv = threading.Condition()
    eng.stop_event = threading.Event()
    eng._scheduling_paused = False
    eng._streaming_playback = {}
    eng._stream_pre_encoded_rids = set()
    eng._stream_pre_encode_was_idle = False
    eng._stream_pre_encode_supported = None
    eng.abort_queue = queue.Queue()
    eng.scheduler = SimpleNamespace(
        _waiting=deque(["r_mm", "r1", "r2"]),
        get_request_state=lambda rid: states.get(rid),
        finish_requests=lambda *_a, **_kw: None,
    )
    eng.executor = SimpleNamespace(collective_rpc=dispatch_rpc)
    eng._cancel_request_chunk_states_locked = lambda _ids: None
    eng._poll_native_kv = lambda **_kw: None
    eng._remove_diffusion_kv_requests = lambda _ids: None

    sched_out = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(request_id="r0", req=req_r0)])

    monkeypatch.delenv("VLLM_OMNI_STREAM_PRE_ENCODE", raising=False)
    eng._maybe_stream_pre_encode_for_wave(sched_out)
    assert rpc_calls == []
    assert pipe._pre_encoded_by_rid == {}

    monkeypatch.setenv("VLLM_OMNI_STREAM_PRE_ENCODE", "1")
    eng._maybe_stream_pre_encode_for_wave(sched_out)
    assert rpc_calls == [("pre_encode_texts", ([("r0", "sunset"), ("r1", "mountain"), ("r2", "sunset")],))]
    assert batch_calls == [["sunset", "mountain", "sunset"]]
    assert eng._stream_pre_encoded_rids == {"r1", "r2"}
    assert set(pipe._pre_encoded_by_rid) == {"r0", "r1", "r2"}

    pipe.forward(req_r0)
    assert fallback_calls == []
    assert float(seen_hiddens[-1][0, 0]) == 1.0
    assert set(pipe._pre_encoded_by_rid) == {"r1", "r2"}

    pipe.forward(_mk_req("r3", "sunset"))
    assert fallback_calls == ["sunset"]
    assert float(seen_hiddens[-1][0, 0]) == 99.0

    eng._abort_requests(["r1"])
    assert rpc_calls[-1] == ("drop_pre_encoded_texts", (["r1"],))
    assert eng._stream_pre_encoded_rids == {"r2"}
    assert set(pipe._pre_encoded_by_rid) == {"r2"}

    pipe.forward(req_r2)
    assert float(seen_hiddens[-1][0, 0]) == 3.0
    assert pipe._pre_encoded_by_rid == {}

    runner.pipeline = object()
    eng._maybe_stream_pre_encode_for_wave(sched_out)
    assert eng._stream_pre_encode_supported is False
    assert worker.drop_pre_encoded_texts(["r0"]) == 0


class _MinimalScheduler:
    def __init__(self) -> None:
        self._waiting: deque[str] = deque()
        self._running: list[str] = []
        self._states: dict[str, Any] = {}
        self._finished: set[str] = set()
        self._kv_draining_requests: dict[str, Any] = {}
        self._step_id = 0

    def add(self, rid: str, prompt: str) -> None:
        req = SimpleNamespace(
            request_id=rid,
            prompt=prompt,
            sampling_params=SimpleNamespace(emit_request_lifecycle=False),
            is_dummy_run_request_id=lambda _id: False,
        )
        state = SimpleNamespace(
            request_id=rid,
            req=req,
            status=DiffusionRequestStatus.WAITING,
            is_finished=lambda: DiffusionRequestStatus.is_finished(state.status),
        )
        self._states[rid] = state
        self._waiting.append(rid)

    def has_requests(self) -> bool:
        return bool(self._waiting or self._running)

    def pending_finished_request_ids(self) -> set[str]:
        return {rid for rid in self._finished if rid in self._states and self._states[rid].is_finished()}

    def get_execution_wait_timeout(self, now: float) -> float | None:
        del now
        return 0.0

    def get_admission_wait_decision(self, *, now: float, dp_concurrent: bool = False) -> _AdmissionWaitDecision:
        del now, dp_concurrent
        return _AdmissionWaitDecision(should_wait=False)

    def get_request_state(self, rid: str) -> Any:
        return self._states.get(rid)

    def finish_requests(self, rid: str, status: DiffusionRequestStatus) -> None:
        state = self._states.get(rid)
        if state is None:
            return
        state.status = status
        if rid in self._waiting:
            self._waiting.remove(rid)
        if rid in self._running:
            self._running.remove(rid)
        self._finished.add(rid)

    def schedule(self) -> DiffusionSchedulerOutput:
        scheduled_new: list[Any] = []
        while self._waiting and not scheduled_new:
            rid = self._waiting.popleft()
            state = self._states[rid]
            if state.is_finished():
                continue
            state.status = DiffusionRequestStatus.RUNNING
            self._running.append(rid)
            scheduled_new.append(SimpleNamespace(request_id=rid, req=state.req))
        out = DiffusionSchedulerOutput(
            step_id=self._step_id,
            scheduled_new_reqs=scheduled_new,
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            finished_req_ids=set(self._finished),
            num_running_reqs=len(self._running),
            num_waiting_reqs=len(self._waiting),
        )
        self._step_id += 1
        self._finished.clear()
        return out

    def update_from_output(self, sched_output: DiffusionSchedulerOutput, _output: Any) -> set[str]:
        done: set[str] = set()
        for rid in sched_output.scheduled_request_ids:
            self.finish_requests(rid, DiffusionRequestStatus.FINISHED_COMPLETED)
            done.add(rid)
        return done


class _SignalingCondition:
    def __init__(self, entered: threading.Event) -> None:
        self._cond = threading.Condition()
        self._entered = entered

    def __enter__(self) -> _SignalingCondition:
        self._cond.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._cond.release()

    def wait(self, timeout: float | None = None) -> bool:
        self._entered.set()
        return self._cond.wait(timeout=timeout)

    def notify_all(self) -> None:
        self._cond.notify_all()


@pytest.mark.parametrize("with_second_request", [False, True])
def test_stream_pre_encode_abort_during_coalesce_wait_skips_execution(
    monkeypatch: pytest.MonkeyPatch, with_second_request: bool
) -> None:
    monkeypatch.setenv("VLLM_OMNI_STREAM_PRE_ENCODE", "1")
    monkeypatch.setattr(de_mod, "_STREAM_PRE_ENCODE_INIT_WAIT_MS", 500.0)

    wait_entered = threading.Event()
    aborted_emitted = threading.Event()
    second_executed = threading.Event()
    pre_encoded_rids: list[str] = []
    executed_rids: list[str] = []

    scheduler = _MinimalScheduler()
    scheduler.add("r0", "sunset")
    if with_second_request:
        scheduler.add("r1", "mountain")

    eng = object.__new__(DiffusionEngine)
    eng.od_config = SimpleNamespace(step_execution=False, parallel_config=SimpleNamespace(data_parallel_size=1))
    eng.dp_concurrent = False
    eng._closed = False
    eng._cv = _SignalingCondition(wait_entered)
    eng.stop_event = threading.Event()
    eng._rpc_queue = queue.Queue()
    eng.abort_queue = queue.Queue()
    eng._scheduling_paused = False
    eng._streaming_playback = {}
    eng._request_cancellations = None
    eng._stream_pre_encoded_rids = set()
    eng._stream_pre_encode_was_idle = True
    eng._stream_pre_encode_supported = None
    eng.scheduler = scheduler

    def fake_rpc(method: str, *, args: tuple[Any, ...] = (), **_kw: Any) -> int:
        if method == "pre_encode_texts":
            pre_encoded_rids.extend(rid for rid, _ in args[0])
            return len(args[0])
        return 0

    def fake_execute(sched_output: DiffusionSchedulerOutput) -> Any:
        executed_rids.extend(sched_output.scheduled_request_ids)
        if "r1" in sched_output.scheduled_request_ids:
            second_executed.set()
        return SimpleNamespace()

    def fake_emit_finished(finished_ids: set[str], _runner_output: Any) -> None:
        if "r0" in finished_ids:
            aborted_emitted.set()

    def fake_emit_outputs(finished_ids: set[str], *_a: Any, **_kw: Any) -> None:
        if "r0" in finished_ids:
            aborted_emitted.set()

    eng.executor = SimpleNamespace(collective_rpc=fake_rpc)
    eng.execute_fn = fake_execute
    eng._process_rpc_queue = lambda: None
    eng._expire_streaming_idle = lambda: None
    eng._prepare_kv_for_forward = lambda _sched: None
    eng._poll_native_kv = lambda **_kw: None
    eng._cancel_request_chunk_states_locked = lambda _ids: None
    eng._remove_diffusion_kv_requests = lambda _ids: None
    eng._emit_finished_outputs = fake_emit_finished
    eng._emit_outputs = fake_emit_outputs
    eng._fail_pending_rpcs = lambda _exc: None
    eng._fail_engine = lambda exc: (_ for _ in ()).throw(exc)

    loop_thread = threading.Thread(target=eng._busy_loop, daemon=True)
    loop_thread.start()
    try:
        assert wait_entered.wait(timeout=5.0)
        t_abort = time.monotonic()
        eng.abort("r0")
        if with_second_request:
            assert second_executed.wait(timeout=5.0)
        else:
            assert aborted_emitted.wait(timeout=5.0)
        assert (time.monotonic() - t_abort) < 0.4
    finally:
        eng.stop_event.set()
        with eng._cv:
            eng._cv.notify_all()
        loop_thread.join(timeout=5.0)

    assert not loop_thread.is_alive()
    assert "r0" not in pre_encoded_rids
    assert "r0" not in executed_rids
    assert scheduler.get_request_state("r0").status == DiffusionRequestStatus.FINISHED_ABORTED
    if with_second_request:
        assert executed_rids == ["r1"]
    else:
        assert executed_rids == []


class _HookableBatchRecordingEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.calls: list[str] = []

    def load_to_device(self) -> None:
        self.calls.append("load")

    def offload_to_cpu(self) -> None:
        self.calls.append("offload")

    def encode_ids(self, ids: torch.Tensor, **vision: object) -> torch.Tensor:
        del vision
        self.calls.append("encode")
        return torch.full((ids.shape[0], 4), float(ids[0].item()), dtype=torch.bfloat16)

    def encode_ids_batch(self, ids_list: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        self.calls.append("encode_batch")
        return [self.encode_ids(ids) for ids in ids_list]

    def forward(self, ids: torch.Tensor, **vision: object) -> torch.Tensor:
        self.calls.append("forward")
        return self.encode_ids(ids, **vision)


class _ParallelConfigStub:
    data_parallel_size = 1


class _OffloadTestConfig:
    def __init__(
        self,
        *,
        enable_cpu_offload: bool = False,
        diffusion_offload_config: dict[str, object] | None = None,
    ) -> None:
        self.step_execution = False
        self.parallel_config = _ParallelConfigStub()
        self.enable_cpu_offload = enable_cpu_offload
        self.diffusion_offload_config = diffusion_offload_config
        self.pin_cpu_memory = False


@pytest.mark.parametrize(
    "config_kwargs",
    [
        {"enable_cpu_offload": True},
        {"diffusion_offload_config": {"mode": "module", "components": ["dit", "text_encoder"]}},
    ],
)
def test_stream_pre_encode_opts_out_of_model_level_offload_across_all_ranks(
    monkeypatch: pytest.MonkeyPatch,
    config_kwargs: dict[str, object],
) -> None:
    from vllm_omni.diffusion.offloader import (
        OffloadConfig,
        OffloadStrategy,
        has_sequential_offload_hook,
        sequential_backend,
    )
    from vllm_omni.diffusion.offloader.sequential_backend import (
        ModelLevelOffloadBackend,
        SequentialOffloadHook,
    )

    monkeypatch.setenv("VLLM_OMNI_STREAM_PRE_ENCODE", "1")
    monkeypatch.setattr(sequential_backend.current_omni_platform, "synchronize", lambda: None)
    monkeypatch.setattr(sequential_backend.current_omni_platform, "get_free_memory", lambda: 0)
    monkeypatch.setattr(
        h3i,
        "minimax_h3_image_presentation",
        lambda _tok, *, prompt, image_token_counts: (
            torch.full((5,), len(prompt), dtype=torch.long),
            torch.zeros(5),
            3,
        ),
    )
    monkeypatch.setattr(h3i.MiniMaxH3ImagePipeline, "_uses_manual_component_offload", lambda _self, _c: False)

    od_config = _OffloadTestConfig(**config_kwargs)

    eng = object.__new__(DiffusionEngine)
    eng.od_config = od_config
    eng.dp_concurrent = False
    eng._stream_pre_encode_supported = None
    assert eng._is_stream_pre_encode_enabled() is False

    def _make_rank_pipeline(rank: int) -> tuple[h3i.MiniMaxH3ImagePipeline, ModelLevelOffloadBackend]:
        pipe = h3i.MiniMaxH3ImagePipeline.__new__(h3i.MiniMaxH3ImagePipeline)
        torch.nn.Module.__init__(pipe)
        pipe.od_config = od_config
        pipe.transformer = torch.nn.Linear(2, 2)
        pipe.text_encoder = _HookableBatchRecordingEncoder()
        pipe.tokenizer = None
        pipe._dit_rank = rank
        pipe._dit_world = 2
        pipe.text_encoder_tp_size = 1
        pipe.device = torch.device("cpu")
        pipe._pre_encoded_by_rid = {}
        if rank >= pipe.text_encoder_tp_size:
            pipe._encoder_modules = []
            pipe._offload_plan = replace(
                pipe._offload_plan,
                encoder_component_types={},
                encoder_block_attrs={},
                on_demand_component_paths=frozenset(),
            )
        backend = ModelLevelOffloadBackend(
            config=OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL, pin_cpu_memory=False),
            device=torch.device("cpu"),
        )
        backend.enable(pipe)
        return pipe, backend

    pipe_r0, backend_r0 = _make_rank_pipeline(0)
    pipe_r1, backend_r1 = _make_rank_pipeline(1)
    try:
        assert has_sequential_offload_hook(pipe_r0.text_encoder)
        assert not has_sequential_offload_hook(pipe_r1.text_encoder)

        events = pipe_r0.text_encoder.calls
        orig_to_cpu = SequentialOffloadHook._to_cpu
        orig_to_gpu = SequentialOffloadHook._to_gpu

        def _module_name(module: torch.nn.Module) -> str:
            if module is pipe_r0.transformer:
                return "transformer"
            if module is pipe_r0.text_encoder:
                return "text_encoder"
            return type(module).__name__

        def _recording_to_cpu(self: SequentialOffloadHook, module: torch.nn.Module) -> None:
            events.append(f"evict:{_module_name(module)}")
            orig_to_cpu(self, module)

        def _recording_to_gpu(self: SequentialOffloadHook, module: torch.nn.Module) -> None:
            events.append(f"load_to_device:{_module_name(module)}")
            orig_to_gpu(self, module)

        monkeypatch.setattr(SequentialOffloadHook, "_to_cpu", _recording_to_cpu)
        monkeypatch.setattr(SequentialOffloadHook, "_to_gpu", _recording_to_gpu)

        broadcast_records: list[int] = []
        rank0_broadcasts: deque[torch.Tensor] = deque()

        def _fake_broadcast(tensor: torch.Tensor | None, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
            if tensor is not None:
                broadcast_records.append(0)
                out = tensor.to(dtype=dtype, device=device)
                rank0_broadcasts.append(out)
                return out
            broadcast_records.append(1)
            return rank0_broadcasts.popleft().to(dtype=dtype, device=device)

        monkeypatch.setattr(h3i, "_broadcast_tensor", _fake_broadcast)

        wave1_r0, _ = pipe_r0._encode_text("wave1", [])
        wave1_r1, _ = pipe_r1._encode_text("wave1", [])
        assert torch.equal(wave1_r0, wave1_r1)
        pipe_r0.transformer(torch.zeros(1, 2))
        assert events[-2:] == ["evict:text_encoder", "load_to_device:transformer"]

        events.clear()
        broadcast_records.clear()
        queued = [("r1", "alpha"), ("r2", "beta_long")]
        assert pipe_r0.pre_encode_texts(queued) == 0
        assert pipe_r1.pre_encode_texts(queued) == 0
        assert broadcast_records == []
        assert events == []
        assert pipe_r0._pre_encoded_by_rid == {}
        assert pipe_r1._pre_encoded_by_rid == {}

        batch_r0 = pipe_r0._encode_texts_batch(["alpha", "beta_long"])
        batch_r1 = pipe_r1._encode_texts_batch(["alpha", "beta_long"])
        assert broadcast_records == [0, 0, 1, 1]
        assert "encode_batch" not in events
        assert events[:4] == ["evict:transformer", "load_to_device:text_encoder", "forward", "encode"]
        assert len(batch_r0) == 2
        assert len(batch_r1) == 2
        assert torch.equal(batch_r0[0][0], batch_r1[0][0])
        assert torch.equal(batch_r0[1][0], batch_r1[1][0])
    finally:
        backend_r0.disable()
        backend_r1.disable()
