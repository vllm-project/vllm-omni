# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import TalkerCudaKStepState
from vllm_omni.worker.talker_cuda_graph import (
    CUDANarrowStep,
    FlashAttentionKVTransaction,
    begin_cuda_narrow_step,
)

pytestmark = pytest.mark.core_model


class _State:
    def __init__(self, device="cpu"):
        self.workspace = TalkerCudaKStepState.allocate(1, 2, torch.device(device))
        self.embeds = torch.zeros((1, 2), device=device)
        self.cache = torch.zeros((2, 1, 4, 2), device=device)
        self.slots = torch.tensor([0, 1, -1, 1], device=device)
        self.transaction = FlashAttentionKVTransaction({"layer": self.cache}, {"layer": self.slots})
        self.generator = torch.Generator(device=device).manual_seed(1234)
        self.calls = 0

    def snapshot(self):
        return (
            self.workspace.snapshot(),
            self.transaction.snapshot(),
            self.embeds.clone(),
            self.generator.get_state().clone(),
        )

    def restore(self, saved):
        self.workspace.restore(saved[0])
        self.transaction.restore(saved[1])
        self.embeds.copy_(saved[2])
        self.generator.set_state(saved[3])

    def advance(self):
        self.calls += 1
        self.workspace.steps.add_(2)
        self.workspace.history.add_(1)
        self.workspace.last_tokens.add_(1)
        self.workspace.tokens.add_(1)
        self.workspace.finished.logical_not_()
        self.workspace.emits.logical_not_()
        self.workspace.stops.logical_not_()
        self.workspace.uniforms.uniform_(generator=self.generator)
        self.embeds.add_(1)
        self.cache[0, :, :2, :].add_(1)
        return self.embeds.clone()

    def assert_matches(self, saved):
        for name, tensor in self.workspace._tensor_fields().items():
            assert torch.equal(tensor, saved[0][name]), name
        for name, tensor in self.transaction.snapshot().items():
            assert torch.equal(tensor, saved[1][name]), name
        assert torch.equal(self.embeds, saved[2])
        assert torch.equal(self.generator.get_state(), saved[3])
        assert torch.count_nonzero(self.cache[1]).item() == 0
        assert torch.count_nonzero(self.cache[0, :, 2:]).item() == 0


def _narrow(state, *, fake_cuda=False, frames=2):
    return CUDANarrowStep(
        rows=1,
        frames=frames,
        inputs_embeds=SimpleNamespace(device=torch.device("cuda")) if fake_cuda else state.embeds,
        positions=torch.zeros(1, dtype=torch.long),
        step_slots=torch.zeros((1, frames), dtype=torch.long),
        step_positions=torch.zeros((1, frames), dtype=torch.long),
        step_seq_lens=torch.ones((1, frames), dtype=torch.long),
        metadata={},
    )


def test_cpu_device_always_runs_eager_without_capture():
    """Non-CUDA devices never touch the graph machinery.

    The K-step escape switches are gone, so ``device.type != "cuda"`` is
    the only remaining way off the graph path. Pin that both run_model and
    run_fused take it: the forward itself runs, nothing is captured or
    replayed, and eager_calls counts every step.
    """
    state = _State()  # cpu tensors
    step = _narrow(state)
    assert step.inputs_embeds.device.type == "cpu"

    calls = []

    def forward_once():
        calls.append(1)
        return state.embeds.clone()

    out = step.run_model(forward_once)
    assert step.eager_calls == 1
    assert step.captures == 0 and step.replays == 0
    assert torch.equal(out, state.embeds)
    assert len(calls) == 1

    snapped = []

    def snapshot_once():
        snapped.append(1)
        return {}

    out = step.run_fused(
        forward_once,
        state_key="t",
        snapshot=snapshot_once,
        restore=lambda saved: None,
    )
    assert step.eager_calls == 2
    assert step.captures == 0 and step.replays == 0
    assert step.graphs == {}
    assert not snapped  # the eager branch never snapshots
    assert torch.equal(out, state.embeds)
    assert len(calls) == 2


class _FakeCUDA:
    def __init__(self, monkeypatch, forward, failure):
        self.failure = failure
        self.forward = forward
        self.warmups = 0
        self.captures = 0
        self.registrations = 0
        self.replays = 0
        self.in_capture = False
        monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: self)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: self)
        monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
        monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: self)
        monkeypatch.setattr(torch.cuda, "graph", self.capture)

    def wait_stream(self, stream):
        pass

    def register_generator_state(self, generator):
        self.registrations += 1
        if self.failure == "registration":
            raise RuntimeError("registration failed")

    @contextmanager
    def capture(self, graph):
        self.captures += 1
        self.in_capture = True
        try:
            yield
        finally:
            self.in_capture = False

    def replay(self):
        self.replays += 1
        self.forward()


@pytest.mark.cpu
@pytest.mark.parametrize("failure", ["warmup", "capture", "registration", None])
def test_fused_trial_advances_state_once_and_failed_key_does_not_retry(monkeypatch, failure):
    state = _State()
    narrow = _narrow(state, fake_cuda=True)
    initial = state.snapshot()
    state.advance()
    expected_once = state.snapshot()
    state.advance()
    expected_twice = state.snapshot()
    state.restore(initial)
    attempted = False

    def forward():
        nonlocal attempted
        output = state.advance()
        if failure in ("warmup", "capture") and not attempted:
            if (failure == "warmup" and not cuda.in_capture) or (failure == "capture" and cuda.in_capture):
                attempted = True
                raise RuntimeError(f"{failure} failed after state mutation")
        return output

    cuda = _FakeCUDA(monkeypatch, forward, failure)
    kwargs = dict(state_key="state", snapshot=state.snapshot, restore=state.restore, generators=(state.generator,))
    output = narrow.run_fused(forward, **kwargs)
    state.assert_matches(expected_once)
    assert torch.equal(output, expected_once[2])
    assert narrow.eager_calls == int(failure is not None)
    assert narrow.captures == int(failure is None)
    assert narrow.replays == int(failure is None)
    trial_calls = state.calls
    trial_captures = cuda.captures
    narrow.run_fused(forward, **kwargs)
    state.assert_matches(expected_twice)
    assert state.calls == trial_calls + 1
    assert cuda.captures == trial_captures
    if failure is not None:
        assert ("fused", "state") in narrow.capture_failures
        assert narrow.capture_failure_eager == 1
        assert cuda.replays == 0
    else:
        assert cuda.replays == 2


@pytest.mark.cpu
@pytest.mark.parametrize("restore_number", [1, 2])
def test_fused_restore_failure_propagates_without_eager_or_cache(monkeypatch, restore_number):
    state = _State()
    narrow = _narrow(state, fake_cuda=True)
    cuda = _FakeCUDA(monkeypatch, state.advance, "registration" if restore_number == 2 else None)
    restores = 0

    def restore(saved):
        nonlocal restores
        restores += 1
        if restores == restore_number:
            raise RuntimeError("rollback failed")
        state.restore(saved)

    with pytest.raises(RuntimeError, match="rollback failed"):
        narrow.run_fused(
            state.advance, state_key="state", snapshot=state.snapshot, restore=restore, generators=(state.generator,)
        )
    assert state.calls == 1
    assert narrow.eager_calls == 0
    assert narrow.captures == narrow.replays == 0
    assert not narrow.graphs
    assert not narrow.capture_failures
    assert cuda.replays == 0


def test_snapshot_restores_every_workspace_field_rng_kv_and_embedding_in_place():
    state = _State()
    initial = state.snapshot()
    pointers = {name: tensor.data_ptr() for name, tensor in state.workspace._tensor_fields().items()}
    for tensor in state.workspace._tensor_fields().values():
        if tensor.dtype == torch.bool:
            tensor.logical_not_()
        else:
            tensor.add_(1)
    state.cache[0, :, :2, :].fill_(7)
    state.embeds.fill_(9)
    torch.rand(4, generator=state.generator)
    state.restore(initial)
    state.assert_matches(initial)
    assert pointers == {name: tensor.data_ptr() for name, tensor in state.workspace._tensor_fields().items()}


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_real_cuda_fused_first_capture_and_replay_match_one_eager_step():
    state = _State("cuda")
    narrow = _narrow(state)
    initial = state.snapshot()
    state.advance()
    expected_once = state.snapshot()
    state.advance()
    expected_twice = state.snapshot()
    state.restore(initial)
    kwargs = dict(state_key="state", snapshot=state.snapshot, restore=state.restore, generators=(state.generator,))
    output = narrow.run_fused(state.advance, **kwargs)
    torch.accelerator.synchronize()
    state.assert_matches(expected_once)
    assert torch.equal(output, expected_once[2])
    assert narrow.captures == narrow.replays == 1
    narrow.run_fused(state.advance, **kwargs)
    torch.accelerator.synchronize()
    state.assert_matches(expected_twice)
    assert narrow.captures == 1
    assert narrow.replays == 2
    assert narrow.eager_calls == 0


def _check_metadata_groups(device):
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    owner = SimpleNamespace()
    positions = torch.arange(8, device=device)
    embeds = torch.arange(16, device=device, dtype=torch.float32).reshape(8, 2)

    def metadata(offset):
        return FlashAttentionMetadata(
            num_actual_tokens=8,
            max_query_len=4,
            query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32, device=device),
            max_seq_len=32,
            seq_lens=torch.tensor([8, 12], dtype=torch.int32, device=device) + offset,
            block_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device) + offset,
            slot_mapping=torch.arange(8, device=device) + offset,
        )

    def begin(shared, offset=0):
        first, other = metadata(offset), metadata(16 + offset)
        source = {"a": first, "b": first if shared else other, "c": other}
        context = SimpleNamespace(
            attn_metadata=source,
            slot_mapping={name: item.slot_mapping for name, item in source.items()},
            cudagraph_runtime_mode=None,
        )
        saved_slots = context.slot_mapping
        step = begin_cuda_narrow_step(
            forward_context=context,
            frames=4,
            positions=positions,
            inputs_embeds=embeds,
            spans=[(0, 4), (4, 8)],
            graph_owner=owner,
        )
        assert step is not None
        assert (step.metadata["a"] is step.metadata["b"]) == shared
        assert (step.metadata["b"] is step.metadata["c"]) != shared
        for frame in range(4):
            step.select(frame)
            assert torch.equal(step.positions, positions.reshape(2, 4)[:, frame])
            for name, original in source.items():
                item = step.metadata[name]
                assert torch.equal(item.slot_mapping, original.slot_mapping.reshape(2, 4)[:, frame])
                assert torch.equal(item.seq_lens, original.seq_lens - 3 + frame)
                assert torch.equal(item.block_table, original.block_table)
        step.restore()
        assert context.attn_metadata is source
        assert context.slot_mapping is saved_slots
        return step

    shared = begin(True)
    pointer = shared.metadata["a"].slot_mapping.data_ptr()
    assert begin(True, 2) is shared
    assert shared.metadata["a"].slot_mapping.data_ptr() == pointer
    distinct = begin(False)
    assert distinct is not shared
    assert begin(False, 3) is distinct
    assert begin(True, 4) is shared


@pytest.mark.cpu
def test_narrow_metadata_group_refresh_and_cache_reuse_cpu():
    _check_metadata_groups("cpu")


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_narrow_metadata_group_refresh_and_cache_reuse_cuda():
    _check_metadata_groups("cuda")


@pytest.mark.cpu
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_capture_gc_guard_preserves_state_without_collecting(monkeypatch, enabled, fail):
    import gc

    from vllm_omni.worker.talker_cuda_graph import _capture_gc_guard

    initial = gc.isenabled()
    gc.enable() if enabled else gc.disable()

    def unexpected_collect(*args, **kwargs):
        raise AssertionError("A lazy capture must not scan the model heap")

    monkeypatch.setattr(gc, "collect", unexpected_collect)
    try:
        try:
            with _capture_gc_guard():
                assert not gc.isenabled()
                if fail:
                    raise ValueError("capture failed")
        except ValueError:
            assert fail
        assert gc.isenabled() is enabled
    finally:
        gc.enable() if initial else gc.disable()


@pytest.mark.cpu
@pytest.mark.parametrize("failure", ["warmup", "capture", "registration", None])
def test_batched_fused_replay_preserves_full_state_and_failure_rollback(monkeypatch, failure):
    state = _State()
    narrow = _narrow(state, fake_cuda=True, frames=16)
    initial = state.snapshot()
    for _ in range(16):
        state.advance()
    expected_once = state.snapshot()
    for _ in range(16):
        state.advance()
    expected_twice = state.snapshot()
    state.restore(initial)
    attempted = False

    def forward():
        nonlocal attempted
        output = state.advance()
        if failure in ("warmup", "capture") and not attempted:
            if (failure == "warmup" and not cuda.in_capture) or (failure == "capture" and cuda.in_capture):
                attempted = True
                raise RuntimeError("trial failed after state mutation")
        return output

    cuda = _FakeCUDA(monkeypatch, forward, failure)
    kwargs = dict(
        state_key="repeat-state",
        snapshot=state.snapshot,
        restore=state.restore,
        generators=(state.generator,),
        framewise=True,
    )
    narrow.run_fused(forward, **kwargs)
    state.assert_matches(expected_once)
    trial_captures = cuda.captures
    narrow.run_fused(forward, **kwargs)
    state.assert_matches(expected_twice)
    assert cuda.captures == trial_captures
    assert narrow.captures == int(failure is None)
    assert narrow.replays == (32 if failure is None else 0)
    assert narrow.eager_calls == (0 if failure is None else 32)


@pytest.mark.cpu
def test_batched_fused_replay_cpu_fallback_and_invalid_count():
    state = _State()
    narrow = _narrow(state, frames=3)
    initial = state.snapshot()
    for _ in range(3):
        state.advance()
    expected = state.snapshot()
    state.restore(initial)
    out = narrow.run_fused(
        state.advance, state_key="cpu-repeat", snapshot=state.snapshot, restore=state.restore, framewise=True
    )
    state.assert_matches(expected)
    assert torch.equal(out, expected[2])
    assert narrow.eager_calls == 3 and narrow.captures == narrow.replays == 0
    narrow.frames = 0
    with pytest.raises(ValueError, match="positive"):
        narrow.run_fused(
            state.advance, state_key="invalid", snapshot=state.snapshot, restore=state.restore, framewise=True
        )
    state.assert_matches(expected)


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_real_cuda_batched_fused_replay_matches_sixteen_eager_frames():
    state = _State("cuda")
    narrow = _narrow(state, frames=16)
    initial = state.snapshot()
    for _ in range(16):
        state.advance()
    expected_once = state.snapshot()
    for _ in range(16):
        state.advance()
    expected_twice = state.snapshot()
    state.restore(initial)
    kwargs = dict(
        state_key="real-repeat",
        snapshot=state.snapshot,
        restore=state.restore,
        generators=(state.generator,),
        framewise=True,
    )
    out = narrow.run_fused(state.advance, **kwargs)
    torch.accelerator.synchronize()
    state.assert_matches(expected_once)
    assert torch.equal(out, expected_once[2])
    out = narrow.run_fused(state.advance, **kwargs)
    torch.accelerator.synchronize()
    state.assert_matches(expected_twice)
    assert torch.equal(out, expected_twice[2])
    assert narrow.captures == 1 and narrow.replays == 32 and narrow.eager_calls == 0
