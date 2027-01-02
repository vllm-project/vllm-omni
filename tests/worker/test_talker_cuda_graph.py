# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext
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


@pytest.mark.cpu
def test_framewise_kv_snapshot_restores_one_frame_per_row_across_shared_and_separate_slot_maps():
    caches = {name: torch.arange(12).reshape(2, 1, 6, 1) + offset for offset, name in enumerate(("a", "b", "c"))}
    shared = torch.tensor([[1, 2], [7, 8], [-1, -1]])
    separate = torch.tensor([[3, 4], [3, 5], [-1, -1]])
    tx = FlashAttentionKVTransaction(caches, {"a": shared, "b": shared, "c": separate})
    saved = tx.snapshot(first_frame_only=True)
    assert saved["a:slots"].tolist() == saved["b:slots"].tolist() == [1, 7]
    assert saved["c:slots"].tolist() == [3]
    expected = {name: cache.clone() for name, cache in caches.items()}
    for name, cache in caches.items():
        cache.fill_(-1)
        untouched = torch.ones(cache.numel(), dtype=torch.bool)
        untouched[saved[name + ":slots"]] = False
        expected[name].view(-1)[untouched] = -1
    tx.restore(saved)
    for name, cache in caches.items():
        torch.testing.assert_close(cache, expected[name])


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


@pytest.mark.cpu
@pytest.mark.parametrize("framewise", [False, True])
def test_cpu_device_always_runs_eager_without_capture(framewise):
    """Non-CUDA execution skips capture and counts every eager frame."""
    state = _State()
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
        framewise=framewise,
    )
    repeats = step.frames if framewise else 1
    assert step.eager_calls == 1 + repeats
    assert step.captures == 0 and step.replays == 0
    assert step.graphs == {}
    assert not snapped  # the eager branch never snapshots
    assert torch.equal(out, state.embeds)
    assert len(calls) == 1 + repeats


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

    def wait_stream(self, stream):
        pass

    def register_generator_state(self, generator):
        self.registrations += 1
        if self.failure == "registration":
            raise RuntimeError("registration failed")

    def capture_begin(self):
        self.captures += 1
        self.in_capture = True

    def capture_end(self):
        assert self.in_capture
        self.in_capture = False

    def replay(self):
        self.replays += 1
        self.forward()


@pytest.mark.cpu
@pytest.mark.parametrize("failure", ["warmup", "capture", "registration", None])
@pytest.mark.parametrize("framewise", [False, True])
def test_fused_trial_advances_state_once_and_failed_key_does_not_retry(monkeypatch, failure, framewise):
    state = _State()
    narrow = _narrow(state, fake_cuda=True, frames=16)
    repeats = narrow.frames if framewise else 1
    initial = state.snapshot()
    for _ in range(repeats):
        state.advance()
    expected_once = state.snapshot()
    for _ in range(repeats):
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
    kwargs = dict(
        state_key="state",
        snapshot=state.snapshot,
        restore=state.restore,
        generators=(state.generator,),
        framewise=framewise,
    )
    output = narrow.run_fused(forward, **kwargs)
    state.assert_matches(expected_once)
    if not framewise or failure is not None:
        assert torch.equal(output, expected_once[2])
    assert narrow.eager_calls == repeats * int(failure is not None)
    assert narrow.captures == int(failure is None)
    assert narrow.replays == repeats * int(failure is None)
    trial_calls = state.calls
    trial_captures = cuda.captures
    narrow.run_fused(forward, **kwargs)
    state.assert_matches(expected_twice)
    assert state.calls == trial_calls + repeats
    assert cuda.captures == trial_captures
    if failure is not None:
        assert ("fused", "state") in narrow.capture_failures
        assert narrow.capture_failure_eager == 1
        assert cuda.replays == 0
    else:
        assert cuda.replays == 2 * repeats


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
@pytest.mark.parametrize("framewise", [False, True])
def test_real_cuda_fused_first_capture_and_replay_match_eager_frames(framewise):
    state = _State("cuda")
    narrow = _narrow(state, frames=16)
    repeats = narrow.frames if framewise else 1
    initial = state.snapshot()
    for _ in range(repeats):
        state.advance()
    expected_once = state.snapshot()
    for _ in range(repeats):
        state.advance()
    expected_twice = state.snapshot()
    state.restore(initial)
    kwargs = dict(
        state_key="state",
        snapshot=state.snapshot,
        restore=state.restore,
        generators=(state.generator,),
        framewise=framewise,
    )
    for iteration, expected in enumerate((expected_once, expected_twice), 1):
        output = narrow.run_fused(state.advance, **kwargs)
        torch.accelerator.synchronize()
        state.assert_matches(expected)
        assert torch.equal(output, expected[2])
        assert narrow.captures == 1
        assert narrow.replays == iteration * repeats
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


def _check_mixed_prefill_slots(device):
    from dataclasses import replace

    from vllm.forward_context import ForwardContext, get_forward_context, override_forward_context
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    from vllm_omni.worker.talker_cuda_graph import MixedTalkerStep

    positions = torch.arange(60, device=device)
    embeds = positions[:, None].float()
    slots = positions + 100
    original = FlashAttentionMetadata(
        num_actual_tokens=57,
        max_query_len=16,
        query_start_loc=torch.tensor([0, 13, 26, 41, 57, 60], device=device, dtype=torch.int32),
        max_seq_len=128,
        seq_lens=torch.tensor([40, 60, 70, 80, 0], device=device, dtype=torch.int32),
        block_table=torch.arange(10, device=device, dtype=torch.int32).view(5, 2),
        slot_mapping=slots,
        scheduler_metadata=torch.ones(4, device=device),
    )
    context = ForwardContext(
        no_compile_layers={}, attn_metadata={"a": original, "b": original}, slot_mapping={"a": slots, "b": slots}
    )
    owner = SimpleNamespace()
    layout = MixedTalkerStep(13, 2, [(0, 13), (13, 26), (26, 41), (41, 57)])
    spans = [(0, 13), (13, 26), (26, 39), (39, 52)]
    pure = replace(
        original,
        num_actual_tokens=52,
        max_query_len=13,
        query_start_loc=torch.arange(0, 53, 13, device=device, dtype=torch.int32),
        seq_lens=original.seq_lens[:4],
        block_table=original.block_table[:4] + 10,
        slot_mapping=slots[:52] + 10,
    )
    warm = ForwardContext(
        no_compile_layers={},
        attn_metadata={"a": pure, "b": pure},
        slot_mapping={"a": pure.slot_mapping, "b": pure.slot_mapping},
    )
    cached = begin_cuda_narrow_step(
        forward_context=warm,
        frames=13,
        positions=positions[:52],
        inputs_embeds=embeds[:52],
        spans=spans,
        graph_owner=owner,
    )
    assert cached is not None
    cached.restore()
    with override_forward_context(context):
        head, blocks = layout.contexts(context)
        item = head.attn_metadata["a"]
        assert item is head.attn_metadata["b"] and item is not original
        assert item.num_actual_tokens == 5 and item.max_query_len == 3
        assert item.scheduler_metadata is None
        assert item.query_start_loc.tolist() == [0, 2, 5]
        assert item.seq_lens.tolist() == [57, 67]
        assert item.block_table.tolist() == [[4, 5], [6, 7]]
        assert item.slot_mapping.tolist() == [126, 127, 141, 142, 143]
        assert head.slot_mapping["a"] is item.slot_mapping
        assert blocks.attn_metadata["a"] is blocks.attn_metadata["b"]
        assert blocks.attn_metadata["a"].query_start_loc.tolist() == [0, 13, 26, 39, 52]
        assert blocks.attn_metadata["a"].scheduler_metadata is None
        assert sorted(item.slot_mapping.tolist() + blocks.slot_mapping["a"].tolist()) == list(range(100, 157))
        step = begin_cuda_narrow_step(
            forward_context=blocks,
            frames=13,
            positions=layout.blocks(positions),
            inputs_embeds=layout.blocks(embeds),
            spans=spans,
            graph_owner=owner,
        )
        assert step is cached
        assert step.metadata["a"].block_table.tolist() == [[0, 1], [2, 3], [4, 5], [6, 7]]
        assert step.inputs_embeds.flatten().tolist() == [0, 13, 28, 44]
        try:
            for frame in range(13):
                step.select(frame)
                starts = [0, 13, 28, 44]
                assert step.positions.tolist() == [x + frame for x in starts]
                assert blocks.slot_mapping["a"].tolist() == [100 + x + frame for x in starts]
                assert blocks.attn_metadata["a"].seq_lens.tolist() == [x + frame for x in (28, 48, 58, 68)]
        finally:
            step.restore()
        assert get_forward_context() is context
        assert context.attn_metadata["a"] is original and context.slot_mapping["a"] is slots
        assert original.query_start_loc.tolist() == [0, 13, 26, 41, 57, 60]
        assert original.scheduler_metadata is not None
        original.max_dcp_context_kv_len = 32
        with pytest.raises(ValueError, match="causal FlashAttention"):
            layout.contexts(context)


@pytest.mark.cpu
def test_mixed_prefill_disjoint_kv_slots_cpu():
    _check_mixed_prefill_slots("cpu")


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_mixed_prefill_disjoint_kv_slots_cuda():
    _check_mixed_prefill_slots("cuda")


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_talker_first_replay_uses_original_embeddings_after_inplace_warmup():
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionMetadata

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.talker_backbone import NativeTalkerGraphs

    owner = NativeTalkerGraphs()
    cache = torch.zeros(2, 1, 1, 4, device="cuda")
    layer = SimpleNamespace(kv_cache=cache, attn_backend=FlashAttentionBackend)
    slots = torch.arange(2, device="cuda")
    info = FlashAttentionMetadata(
        num_actual_tokens=2,
        max_query_len=1,
        query_start_loc=torch.arange(3, dtype=torch.int32, device="cuda"),
        max_seq_len=1,
        seq_lens=torch.ones(2, dtype=torch.int32, device="cuda"),
        block_table=slots.int()[:, None],
        slot_mapping=slots,
    )
    context = ForwardContext(
        no_compile_layers={"layer": layer}, attn_metadata={"layer": info}, slot_mapping={"layer": slots}
    )
    inputs = torch.ones(2, 4, device="cuda")
    positions = torch.zeros(2, device="cuda", dtype=torch.long)

    def decoder(*, inputs_embeds, **kwargs):
        inputs_embeds.add_(1)
        cache.view_as(inputs_embeds).add_(inputs_embeds)
        return inputs_embeds.clone()

    with override_forward_context(context):
        owner.bind(inputs)
        for seed in (1, 7):
            inputs.fill_(seed)
            cache.zero_()
            result = owner.forward(decoder, positions, inputs)
            expected = torch.full_like(inputs, seed + 1)
            torch.testing.assert_close(result, expected)
            torch.testing.assert_close(cache.view_as(inputs), expected)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("lengths", [(4,), (1, 4), (3, 5)])
def test_talker_prefill_graph_refreshes_kv_and_inputs(lengths):
    from vllm.forward_context import ForwardContext, get_forward_context, override_forward_context
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import PrefillGraphs

    cache = torch.full((128,), -1.0, device="cuda")
    expected = cache.clone()
    layer = SimpleNamespace(kv_cache=cache)
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    n = starts[-1]
    graphs = PrefillGraphs(4096, talker=True)

    def forward(*, input_ids, positions, intermediate_tensors, inputs_embeds):
        assert intermediate_tensors is None
        ctx = get_forward_context()
        info = ctx.attn_metadata["layer"]
        values = inputs_embeds[:, 0] + positions + info.seq_lens.sum() + info.block_table.sum()
        cache.index_copy_(0, ctx.slot_mapping["layer"], values)
        return values[:, None]

    for step in range(6):
        slots = torch.arange(n, device="cuda") + 10 * step
        positions = torch.arange(n, device="cuda") + 7 * step
        embeds = torch.full((n, 1), float(step + 1), device="cuda")
        info = FlashAttentionMetadata(
            num_actual_tokens=n,
            max_query_len=max(lengths),
            query_start_loc=torch.tensor(starts, dtype=torch.int32, device="cuda"),
            max_seq_len=128,
            seq_lens=torch.tensor(lengths, dtype=torch.int32, device="cuda") + step,
            block_table=torch.full((len(lengths), 1), step + 1, dtype=torch.int32, device="cuda"),
            slot_mapping=slots,
        )
        ctx = ForwardContext(
            no_compile_layers={"layer": layer}, attn_metadata={"layer": info}, slot_mapping={"layer": slots}
        )
        with override_forward_context(ctx):
            result = graphs.run(forward, embeds, positions, lengths)
        values = embeds[:, 0] + positions + sum(lengths) + len(lengths) * (2 * step + 1)
        expected.index_copy_(0, slots, values)
        torch.testing.assert_close(result[:, 0], values, atol=0, rtol=0)
        torch.testing.assert_close(cache, expected, atol=0, rtol=0)
    assert len(graphs.graphs._graphs) == 1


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
@pytest.mark.parametrize("fail", [False, True])
def test_capture_after_warmup_pauses_gc(monkeypatch, mocker, fail: bool):
    import gc

    from vllm_omni.worker.talker_cuda_graph import capture_after_warmup

    monkeypatch.setattr(torch.cuda, "Stream", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "graph", lambda *_a, **_k: nullcontext())

    gc_states: list[bool] = []

    def forward():
        gc_states.append(gc.isenabled())
        if fail and len(gc_states) == 2:
            raise RuntimeError("capture failed")
        return "ok"

    initial = gc.isenabled()
    try:
        gc.enable()
        if fail:
            with pytest.raises(RuntimeError, match="capture failed"):
                capture_after_warmup(torch.device("cpu"), forward, lambda _s: None, None)
        else:
            _, output = capture_after_warmup(torch.device("cpu"), forward, lambda _s: None, None)
            assert output == "ok"
        gc_after = gc.isenabled()
    finally:
        gc.enable() if initial else gc.disable()

    assert gc_states == [True, False]
    assert gc_after


@pytest.mark.cpu
def test_fused_rejects_invalid_frame_count_without_advancing_state():
    state = _State()
    narrow = _narrow(state, frames=0)
    initial = state.snapshot()
    with pytest.raises(ValueError, match="positive"):
        narrow.run_fused(
            state.advance, state_key="invalid", snapshot=state.snapshot, restore=state.restore, framewise=True
        )
    state.assert_matches(initial)


@pytest.mark.cpu
@pytest.mark.parametrize(("length", "bound"), [(1, 512), (512, 512), (513, 4096), (4096, 4096), (4097, 8192)])
def test_talker_graph_context_bound_covers_every_scheduled_position(length, bound):
    from vllm_omni.worker.talker_cuda_graph import _graph_seq_bound

    assert _graph_seq_bound(length) == bound


@pytest.mark.cpu
def test_talker_narrow_step_stays_within_short_bound_and_switches_past_512():
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    owner = SimpleNamespace()
    frames = 26
    positions = torch.arange(2 * frames)
    embeds = torch.zeros((2 * frames, 2), dtype=torch.float32)

    def make_meta(seq_lens: list[int], max_seq_len: int):
        return FlashAttentionMetadata(
            num_actual_tokens=2 * frames,
            max_query_len=frames,
            query_start_loc=torch.tensor([0, frames, 2 * frames], dtype=torch.int32),
            max_seq_len=max_seq_len,
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            block_table=torch.zeros((2, 32), dtype=torch.int32),
            slot_mapping=torch.arange(2 * frames),
        )

    def run_step(seq_lens_a: list[int], max_a: int, seq_lens_b: list[int], max_b: int):
        meta_a = make_meta(seq_lens_a, max_a)
        meta_b = make_meta(seq_lens_b, max_b)
        context = SimpleNamespace(
            attn_metadata={"a": meta_a, "b": meta_b},
            slot_mapping={"a": meta_a.slot_mapping, "b": meta_b.slot_mapping},
            cudagraph_runtime_mode=None,
        )
        step = begin_cuda_narrow_step(
            forward_context=context,
            frames=frames,
            positions=positions,
            inputs_embeds=embeds,
            spans=[(0, frames), (frames, 2 * frames)],
            graph_owner=owner,
        )
        assert step is not None
        try:
            for frame in range(frames):
                step.select(frame)
                for name, meta in (("a", meta_a), ("b", meta_b)):
                    item = step.metadata[name]
                    assert int(item.seq_lens.max()) <= item.max_seq_len
                    assert torch.equal(item.seq_lens, meta.seq_lens - (frames - 1) + frame)
        finally:
            step.restore()
        return step

    short_step = run_step([500, 512], 512, [490, 512], 512)
    assert short_step.metadata["a"].max_seq_len == 512
    assert short_step.metadata["b"].max_seq_len == 512
    mixed_step = run_step([500, 512], 512, [500, 513], 513)
    assert mixed_step is not short_step
    assert mixed_step.metadata["a"].max_seq_len == 512
    assert mixed_step.metadata["b"].max_seq_len == 4096
    long_step = run_step([512, 513], 513, [512, 513], 513)
    assert long_step is not mixed_step
    assert long_step.metadata["a"].max_seq_len == 4096
    assert long_step.metadata["b"].max_seq_len == 4096


@pytest.mark.cpu
@pytest.mark.parametrize("failure", ["warmup", "capture"])
def test_framewise_first_frame_kv_rollback_recovers_exact_all_frame_writes(monkeypatch, failure):
    frames = 4
    state = _State()
    narrow = _narrow(state, fake_cuda=True, frames=frames)
    kv = torch.zeros((2, 1, 8, 1), dtype=torch.float32)
    slots = torch.tensor([[0, 1, 2, 3], [8, 9, 10, 11]], dtype=torch.long)
    tx = FlashAttentionKVTransaction({"layer": kv}, {"layer": slots})
    cursor = torch.zeros((), dtype=torch.long)
    attempted = False

    def snapshot():
        return state.snapshot(), tx.snapshot(first_frame_only=True), cursor.clone()

    def restore(saved):
        state.restore(saved[0])
        tx.restore(saved[1])
        cursor.copy_(saved[2])

    def forward():
        nonlocal attempted
        step = int(cursor.item())
        frame_slots = slots[:, step]
        kv[frame_slots // 8, :, frame_slots % 8, :] += float(step + 1)
        out = state.advance()
        cursor.add_(1)
        if not attempted and (
            (failure == "warmup" and not cuda.in_capture) or (failure == "capture" and cuda.in_capture)
        ):
            attempted = True
            raise RuntimeError(f"{failure} failed after frame-0 kv write")
        return out

    cuda = _FakeCUDA(monkeypatch, forward, failure)
    narrow.run_fused(
        forward,
        state_key="framewise-kv",
        snapshot=snapshot,
        restore=restore,
        framewise=True,
    )
    assert ("fused", "framewise-kv") in narrow.capture_failures
    assert narrow.eager_calls == frames
    assert int(cursor.item()) == frames
    expected = torch.tensor([1.0, 2.0, 3.0, 4.0])
    torch.testing.assert_close(kv[0, 0, :4, 0], expected)
    torch.testing.assert_close(kv[1, 0, :4, 0], expected)
