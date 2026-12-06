# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import datetime
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.utils.network_utils import get_file_store_init_method

from vllm_omni.diffusion.cache.seacache import (
    SeaCacheBackend,
    SeaCacheConfig,
    SeaCacheRootHook,
    apply_sea_cache_hook,
)
from vllm_omni.diffusion.cache.seacache.sea_filter import (
    apply_sea_filter,
    extrapolate_residual,
    indicator_distance,
)
from vllm_omni.diffusion.cache.selector import get_cache_backend
from vllm_omni.diffusion.cache.teacache.extractors import EXTRACTOR_REGISTRY, CacheContext, get_extractor
from vllm_omni.diffusion.data import DiffusionCacheConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("with_control", [False, True])
def test_real_extractor_keeps_partial_target_but_not_control_in_indicator(with_control, mocker):
    from vllm_omni.diffusion.cache.teacache.extractors import extract_cosmos3_context
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import _GenPrepared

    target = torch.randn(1, 2, 3, 2, 2)
    controls = [torch.randn_like(target)] if with_control else None
    mask = torch.tensor([0, 1, 1]).reshape(1, 1, 3, 1, 1)
    prep = _GenPrepared(
        hidden_gen=torch.randn(1, 24, 2),
        time_embed=torch.zeros(1, 2),
        t=3,
        h=2,
        w=2,
        s_video=12,
        s_control=12 if with_control else 0,
        s_action=0,
        s_sound=0,
        has_control=with_control,
        has_action=False,
        has_sound=False,
        action_domain_ids=None,
        ulysses_size=1,
        use_multi_control_attention=False,
        multi_control_token_sizes=None,
        multi_control_weights=None,
    )
    module = mocker.Mock()
    module._gen_preprocess.return_value = prep
    module._shard_gen_prep.return_value = prep
    ctx = extract_cosmos3_context(
        module,
        target,
        torch.tensor([500]),
        torch.ones(1, 2),
        torch.ones(1, 2),
        (3, 2, 2),
        control_latents=controls,
        noisy_frame_mask=mask,
    )
    assert module._gen_preprocess.call_args.kwargs["control_latents"] is controls
    module._shard_gen_prep.assert_called_once_with(prep, defer_gather=True)
    assert ctx.hidden_states is prep.hidden_gen
    assert len(ctx.extra_states["sea_cache_latents"]) == 1
    assert ctx.extra_states["sea_cache_latents"][0] is target
    assert ctx.extra_states["sea_cache_noisy_frame_mask"] is mask


@pytest.mark.parametrize("with_control", [False, True])
def test_real_multiview_extractor_keeps_camera_target_only_in_indicator(with_control, mocker):
    from vllm_omni.diffusion.cache.teacache.extractors import extract_cosmos3_multiview_context
    from vllm_omni.diffusion.models.cosmos3.multiview_flex_attention import MaskItem
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_multiview import _PackedPrepared

    control, camera = torch.randn(1, 2, 3, 2, 2), torch.randn(1, 2, 3, 2, 2)
    lidar_control, lidar = torch.randn(1, 2, 3, 1, 4), torch.randn(1, 2, 3, 1, 4)
    camera_item, lidar_item = MaskItem((3, 1, 1), 1), MaskItem((3, 1, 1), 1, is_lidar=True)
    items: tuple[MaskItem, ...] = (camera_item, lidar_item)
    streams = [camera, lidar]
    if with_control:
        items = (replace(camera_item, is_control=True), camera_item, replace(lidar_item, is_control=True), lidar_item)
        streams = [control, camera, lidar_control, lidar]
    prep = _PackedPrepared(items, streams, mocker.sentinel.context, None, mocker.Mock())
    hidden, freqs_gen = torch.randn(1, 6, 2), (mocker.sentinel.cos, mocker.sentinel.sin)
    mask = torch.tensor([0, 1, 1]).reshape(1, 1, 3, 1, 1)
    module = mocker.Mock()
    module._packed_preprocess.return_value = prep
    module._packed_gen_inputs.return_value = (hidden, freqs_gen)

    ctx = extract_cosmos3_multiview_context(
        module,
        mocker.sentinel.packed,
        mocker.sentinel.timestep,
        mocker.sentinel.text_ids,
        mocker.sentinel.layout,
        mocker.sentinel.packed_shapes,
        mocker.sentinel.caption_lengths,
        control_latents=mocker.sentinel.controls,
        noisy_frame_mask=mask,
        rig_view_ids=mocker.sentinel.rig_view_ids,
        lidar_condition_frames=2,
    )

    module._packed_preprocess.assert_called_once_with(
        mocker.sentinel.packed,
        mocker.sentinel.timestep,
        mocker.sentinel.text_ids,
        mocker.sentinel.layout,
        mocker.sentinel.packed_shapes,
        mocker.sentinel.caption_lengths,
        control_latents=mocker.sentinel.controls,
        lidar_control_latents=None,
        noisy_frame_mask=mask,
        rig_view_ids=mocker.sentinel.rig_view_ids,
        lidar_condition_frames=2,
    )
    module._packed_gen_inputs.assert_called_once_with(prep)
    assert ctx.hidden_states is hidden
    assert len(ctx.extra_states["sea_cache_latents"]) == 1
    assert ctx.extra_states["sea_cache_latents"][0] is camera
    assert ctx.extra_states["sea_cache_noisy_frame_mask"] is mask
    ctx.run_transformer_blocks()
    module._run_packed_gen_layers.assert_called_once_with(prep, hidden, freqs_gen, gather_output=False)
    ctx.postprocess(hidden)
    module._packed_postprocess.assert_called_once_with(hidden, prep, gather=True)


def test_cosmos3_multiview_is_not_on_the_no_cache_list_and_seacache_is_registered():
    from vllm_omni.diffusion.cache.seacache.backend import CUSTOM_SEACACHE_ENABLERS
    from vllm_omni.diffusion.cache.teacache.extractors import extract_cosmos3_multiview_context
    from vllm_omni.diffusion.registry import _NO_CACHE_ACCELERATION

    assert "Cosmos3MultiviewPipeline" not in _NO_CACHE_ACCELERATION
    assert CUSTOM_SEACACHE_ENABLERS["Cosmos3MultiviewPipeline"] is CUSTOM_SEACACHE_ENABLERS["Cosmos3OmniPipeline"]
    assert get_extractor("Cosmos3MultiviewVFMTransformer") is extract_cosmos3_multiview_context


def test_peer_ineligible_bypasses_and_clears_local_history(monkeypatch):
    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=0.5, num_steps=4)
    hook = _apply_test_hook(transformer, metadata)
    _run_step(transformer, 500, 1.0, hook=hook)
    metadata.step = 1
    votes = []

    def peer_bypasses(decision, device):
        votes.append(decision)
        return 2

    monkeypatch.setattr(hook, "_synchronize_decision", peer_bypasses)
    _run_step(transformer, 500, 1.0, hook=hook)
    assert votes == [0]
    assert not hook.state_manager._states
    assert hook.skip_count == 0


class TinyCosmos3Transformer(torch.nn.Module):
    """Small model that exposes a cache-neutral execution boundary."""

    def _run_gen_layers(self, hidden_gen: torch.Tensor) -> torch.Tensor:
        return hidden_gen * 2

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        text_ids: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        video_shape: tuple[int, int, int] | None = None,
        noisy_frame_mask: torch.Tensor | None = None,
        control_latents: list[torch.Tensor] | torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        del timestep, text_ids, text_mask, video_shape, noisy_frame_mask
        if kwargs:
            raise TypeError(f"Unexpected tiny transformer kwargs: {sorted(kwargs)}")
        controls = (
            []
            if control_latents is None
            else [control_latents]
            if isinstance(control_latents, torch.Tensor)
            else list(control_latents)
        )
        inputs = [*controls, hidden_states]
        gen_input = torch.cat(
            [value.movedim(1, -1).flatten(1, 3) for value in inputs],
            dim=1,
        )
        return self._run_gen_layers(gen_input)


def _extract_tiny_cosmos3_context(
    module: TinyCosmos3Transformer,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    text_ids: torch.Tensor | None = None,
    text_mask: torch.Tensor | None = None,
    video_shape: tuple[int, int, int] | None = None,
    noisy_frame_mask: torch.Tensor | None = None,
    control_latents: list[torch.Tensor] | torch.Tensor | None = None,
    **kwargs,
) -> CacheContext:
    del timestep, text_ids, text_mask, video_shape
    if kwargs:
        raise TypeError(f"Unexpected tiny transformer kwargs: {sorted(kwargs)}")
    controls = (
        []
        if control_latents is None
        else [control_latents]
        if isinstance(control_latents, torch.Tensor)
        else list(control_latents)
    )
    vision_items = [*controls, hidden_states]
    gen_input = torch.cat(
        [value.movedim(1, -1).flatten(1, 3) for value in vision_items],
        dim=1,
    )
    return CacheContext(
        modulated_input=gen_input,
        hidden_states=gen_input,
        encoder_hidden_states=None,
        temb=torch.zeros_like(gen_input[:, 0]),
        run_transformer_blocks=lambda: (module._run_gen_layers(gen_input),),
        postprocess=lambda output: output,
        extra_states={
            "sea_cache_latents": [hidden_states],
            "sea_cache_noisy_frame_mask": noisy_frame_mask,
        },
    )


class Cosmos3OmniDiffusersPipeline:
    def __init__(self) -> None:
        self.transformer = TinyCosmos3Transformer()
        self._current_step_index: int | None = None
        self._current_sigma: float | None = None
        self._num_timesteps: int | None = None

    @property
    def current_step_index(self) -> int | None:
        return self._current_step_index

    @property
    def current_sigma(self) -> float | None:
        return self._current_sigma

    @property
    def num_timesteps(self) -> int | None:
        return self._num_timesteps


def _latent(value: float) -> torch.Tensor:
    return torch.full((1, 2, 2, 2, 2), value)


def _run_step(
    transformer: TinyCosmos3Transformer,
    timestep: int,
    value: float,
    *,
    hook: SeaCacheRootHook | None = None,
    context: str = "cond",
    control: float | None = None,
    noisy_frame_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    controls = None if control is None else [_latent(control)]
    cache_context = hook.cache_context(context) if hook is not None else nullcontext()
    with torch.inference_mode(), cache_context:
        return transformer(
            hidden_states=_latent(value),
            timestep=torch.tensor([timestep]),
            noisy_frame_mask=noisy_frame_mask,
            control_latents=controls,
        )


def _apply_test_hook(
    transformer: TinyCosmos3Transformer,
    metadata: SimpleNamespace,
    config: SeaCacheConfig | None = None,
) -> SeaCacheRootHook:
    return apply_sea_cache_hook(
        transformer,
        config or SeaCacheConfig(threshold=100.0),
        current_step_callback=lambda: metadata.step,
        current_sigma_callback=lambda: metadata.sigma,
        num_inference_steps_callback=lambda: metadata.num_steps,
        extractor_fn=_extract_tiny_cosmos3_context,
    )


def _control_inputs(value: float, names=("cond", "cond_no_control", "uncond")):
    return {name: ([_latent(value)] if name == "cond_no_control" else [_latent(10), _latent(value)]) for name in names}


def _execute_control_branches(transformer, hook, inputs):
    for name, items in inputs.items():
        with hook.cache_context(name):
            transformer(hidden_states=items[-1], timestep=torch.tensor([500]), control_latents=items[:-1])


@pytest.mark.parametrize("order", [0, 1, 2])
def test_target_only_indicators_align_branches_with_separate_residuals(monkeypatch, order):
    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=0.5, num_steps=7)
    hook = _apply_test_hook(transformer, metadata, SeaCacheConfig(residual_order=order))
    gate = hook._resolve_gate
    votes, indicators = [], []

    def observed_gate(state, indicator, step, num_steps):
        result = gate(state, indicator, step, num_steps)
        votes.append((step, result))
        indicators.append(indicator)
        return result

    monkeypatch.setattr(hook, "_resolve_gate", observed_gate)
    for step, value in enumerate((1.0, 1.2, 1.4, 1.4, 1.4, 1.4, 1.4)):
        metadata.step = step
        inputs = _control_inputs(value)
        hook.begin_step(tuple(inputs))
        with torch.inference_mode():
            _execute_control_branches(transformer, hook, inputs)
        assert len({vote for s, vote in votes if s == step}) == 1
        for indicator in indicators[-3:]:
            assert len(indicator) == 1
            torch.testing.assert_close(indicator[0], indicators[-1][0])
        histories = [state.history for state in hook.state_manager._states.values()]
        assert len({tuple(s for s, _ in history) for history in histories}) == 1
        assert len({history[-1][1].data_ptr() for history in histories}) == 3
    assert len(votes) == 21
    assert hook.full_count == 12 and hook.skip_count == 9


@pytest.mark.parametrize("branches", [(), ("cond", "cond"), ("",)])
def test_begin_step_rejects_invalid_branch_names(branches):
    hook = _apply_test_hook(TinyCosmos3Transformer(), SimpleNamespace(step=0, sigma=0.5, num_steps=4))
    with pytest.raises(ValueError, match="branch names"):
        hook.begin_step(branches)


def test_branch_exception_and_refresh_clear_state():
    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=0.5, num_steps=4)
    hook = _apply_test_hook(transformer, metadata)
    with pytest.raises(ValueError, match="forward failed"), hook.cache_context("cond"):
        hook.begin_step(("cond",))
        raise ValueError("forward failed")
    assert not hook.state_manager._states and not hook._active_branches
    hook.begin_step(("cond",))
    _run_step(transformer, 500, 1.0, hook=hook)
    hook.refresh(transformer)
    assert not hook.state_manager._states
    assert hook._active_branches == () and hook._last_evaluation_step is None


@pytest.mark.parametrize(
    "active",
    [
        ("cond", "uncond"),
        ("cond", "cond_no_control"),
        ("cond", "cond_no_control", "uncond"),
    ],
)
def test_guidance_interval_transitions_restart_all_histories(active):
    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=0.5, num_steps=10)
    hook = _apply_test_hook(transformer, metadata)
    schedule = [("cond",), ("cond",), active, active, ("cond",), active]
    for step, names in enumerate(schedule):
        metadata.step = step
        hook.begin_step(names)
        before = hook.full_count
        with torch.inference_mode():
            _execute_control_branches(transformer, hook, _control_inputs(1.0, names))
        changed = step == 0 or names != schedule[step - 1]
        assert hook.full_count - before == (len(names) if changed else 0)
        assert set(hook.state_manager._states) == set(names)


def test_repeated_solver_evaluation_resets_history():
    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=1, sigma=0.5, num_steps=4)
    hook = _apply_test_hook(transformer, metadata)
    for value in (1.0, 2.0):
        hook.begin_step(("cond",))
        _run_step(transformer, 500, value, hook=hook)
    assert hook.full_count == 2 and hook.skip_count == 0
    assert [s for s, _ in hook.state_manager._states["cond"].history] == [1]


def test_shape_mismatch_is_resolved_before_rank_vote(monkeypatch):
    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=0.5, num_steps=4)
    hook = _apply_test_hook(transformer, metadata)
    _run_step(transformer, 500, 1.0, hook=hook)
    metadata.step = 1
    hook.state_manager._states["cond"].history = [(0, torch.zeros(1, 1, 2))]
    seen = []

    def vote(compute, device):
        seen.append(compute)
        return compute

    monkeypatch.setattr(hook, "_synchronize_decision", vote)
    _run_step(transformer, 500, 1.0, hook=hook)
    assert seen == [True]
    assert hook.full_count == 2 and hook.skip_count == 0


def _control_cfg_parallel_worker(rank, world_size, init_method, result_queue):
    from vllm_omni.diffusion.distributed import parallel_state

    torch.distributed.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    parallel_state._CFG = SimpleNamespace(
        world_size=world_size, rank_in_group=rank, device_group=torch.distributed.group.WORLD
    )
    parallel_state._SP = SimpleNamespace(world_size=1)
    try:
        transformer = TinyCosmos3Transformer()
        metadata = SimpleNamespace(step=0, sigma=0.5, num_steps=8)
        hook = _apply_test_hook(transformer, metadata, SeaCacheConfig())
        rows = []
        # Changing the global tuple must reset even a rank whose local name
        # remains cond; ownership moves as the no-control branch enters/exits.
        schedule = [("cond", "uncond")] * 2 + [("cond", "cond_no_control", "uncond")] * 2
        for step, names in enumerate(schedule):
            metadata.step = step
            hook.begin_step(names)
            local = [name for i, name in enumerate(names) if i % world_size == rank] or [names[0]]
            before = hook.full_count
            with torch.inference_mode():
                _execute_control_branches(transformer, hook, _control_inputs(1.0, local))
            rows.append(hook.full_count - before)
        result_queue.put((rank, rows))
    finally:
        parallel_state._CFG = None
        parallel_state._SP = None
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_target_only_cfg_parallel_uneven_idle_ranks_and_intervals(world_size):
    context = torch.multiprocessing.get_context("spawn")
    with context.Manager() as manager:
        result_queue = manager.Queue()
        torch.multiprocessing.spawn(
            _control_cfg_parallel_worker,
            args=(world_size, get_file_store_init_method(), result_queue),
            nprocs=world_size,
        )
        results = [result_queue.get(timeout=2) for _ in range(world_size)]
    for rank, rows in results:
        counts = [max(1, sum(i % world_size == rank for i in range(n))) for n in (2, 3)]
        assert rows == [counts[0], 0, counts[1], 0]


def test_config_validation() -> None:
    assert SeaCacheConfig().threshold == 0.25
    with pytest.raises(ValueError, match="residual_order"):
        SeaCacheConfig(residual_order=-1)
    with pytest.raises(ValueError, match="max_consecutive_cached"):
        SeaCacheConfig(max_consecutive_cached=-1)


def test_sea_filter_matches_reference_equation() -> None:
    hidden = torch.randn(3, 4, 5, 2, dtype=torch.float32)
    sigma = 0.4
    power_exp = 3.0

    spectrum = torch.fft.fftn(hidden, dim=(0, 1, 2))
    gain = None
    for axis in (0, 1, 2):
        frequencies = torch.fft.fftfreq(hidden.shape[axis], dtype=torch.float32)
        clean_power = 1.0 / (frequencies.abs().pow(power_exp) + 1e-16)
        axis_gain = (1.0 - sigma) * clean_power / ((1.0 - sigma) ** 2 * clean_power + sigma**2 + 1e-16)
        shape = [1] * hidden.ndim
        shape[axis] = hidden.shape[axis]
        gain = axis_gain.reshape(shape) if gain is None else gain * axis_gain.reshape(shape)
    assert gain is not None
    gain = gain / gain.mean()
    expected = torch.fft.ifftn(spectrum * gain, dim=(0, 1, 2)).real

    torch.testing.assert_close(
        apply_sea_filter(hidden, sigma=sigma, power_exp=power_exp),
        expected,
    )


def test_indicator_distance_and_linear_extrapolation() -> None:
    previous = [torch.ones(2, 2)]
    current = [torch.full((2, 2), 1.5)]
    assert indicator_distance(current, previous) == pytest.approx(0.5)
    assert indicator_distance([torch.ones(3)], previous) == float("inf")

    history = [
        (0, torch.full((2, 2), 2.0)),
        (2, torch.full((2, 2), 6.0)),
    ]
    torch.testing.assert_close(
        extrapolate_residual(history, step=3, order=1),
        torch.full((2, 2), 8.0),
    )
    torch.testing.assert_close(
        extrapolate_residual(history, step=3, order=0),
        torch.full((2, 2), 6.0),
    )
    quadratic_history = [
        (0, torch.zeros(2, 2)),
        (1, torch.ones(2, 2)),
        (2, torch.full((2, 2), 4.0)),
    ]
    torch.testing.assert_close(
        extrapolate_residual(quadratic_history, step=3, order=2),
        torch.full((2, 2), 9.0),
    )


def test_hook_skips_middle_steps_and_forces_endpoints() -> None:
    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=1.0, num_steps=4)
    hook = _apply_test_hook(
        transformer,
        metadata,
        SeaCacheConfig(threshold=100.0, max_consecutive_cached=2),
    )
    hook.refresh(transformer)

    for step, timestep in enumerate((1000, 750, 500, 250)):
        metadata.step = step
        metadata.sigma = timestep / 1000
        _run_step(transformer, timestep, 1.0 - step * 0.01, hook=hook)

    assert hook.full_count == 2
    assert hook.skip_count == 2
    assert [step for step, _ in hook.state_manager._states["cond"].history] == [0, 3]


def test_parameter_sharded_hook_skips_when_all_shard_ranks_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.distributed import parallel_state

    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=1.0, num_steps=3)
    hook = _apply_test_hook(transformer, metadata)
    hook._parameter_sharded = True
    fs_group = object()
    reduced_groups: list[object] = []

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state,
        "get_fs_group",
        lambda: SimpleNamespace(world_size=2, device_group=fs_group),
    )
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_world_size", lambda: 1)

    def all_reduce(decision, *, op, group):
        assert op == torch.distributed.ReduceOp.MAX
        reduced_groups.append(group)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    _run_step(transformer, 1000, 1.0, hook=hook)
    metadata.step = 1
    metadata.sigma = 0.5
    _run_step(transformer, 500, 0.99, hook=hook)

    assert hook.full_count == 1
    assert hook.skip_count == 1
    assert reduced_groups == [fs_group, fs_group]


def test_parameter_sharded_peer_forces_full_compute(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.distributed import parallel_state

    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=1.0, num_steps=3)
    hook = _apply_test_hook(transformer, metadata)
    hook._parameter_sharded = True

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state,
        "get_fs_group",
        lambda: SimpleNamespace(world_size=2, device_group=object()),
    )
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_world_size", lambda: 1)
    reduce_count = 0

    def all_reduce(decision, *, op, group):
        nonlocal reduce_count
        del op, group
        reduce_count += 1
        if reduce_count == 2:
            decision.fill_(1)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    _run_step(transformer, 1000, 1.0, hook=hook)
    metadata.step = 1
    metadata.sigma = 0.5
    _run_step(transformer, 500, 0.99, hook=hook)

    assert hook.full_count == 2
    assert hook.skip_count == 0
    assert hook.state_manager._states["cond"].accumulated_distance == 0.0


def _uneven_cfg_sharded_worker(
    rank: int,
    init_method: str,
    result_queue: torch.multiprocessing.Queue,
) -> None:
    from vllm_omni.diffusion.distributed import parallel_state

    torch.distributed.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=4,
        # Spawned workers import torch/vLLM before joining; allow startup
        # skew without changing the collective deadlock checks below.
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        fs_groups = [
            (ranks, torch.distributed.new_group(ranks, timeout=datetime.timedelta(seconds=10)))
            for ranks in ([0, 1], [2, 3])
        ]
        sp_groups = [
            (ranks, torch.distributed.new_group(ranks, timeout=datetime.timedelta(seconds=10)))
            for ranks in ([0, 1], [2, 3])
        ]
        cfg_groups = [
            (ranks, torch.distributed.new_group(ranks, timeout=datetime.timedelta(seconds=10)))
            for ranks in ([0, 2], [1, 3])
        ]
        fs_group = next(group for ranks, group in fs_groups if rank in ranks)
        sp_group = next(group for ranks, group in sp_groups if rank in ranks)
        cfg_group = next(group for ranks, group in cfg_groups if rank in ranks)
        parallel_state._FS = SimpleNamespace(world_size=2, device_group=fs_group)
        parallel_state._SP = SimpleNamespace(world_size=2, device_group=sp_group)

        hook = SeaCacheRootHook(SeaCacheConfig())
        hook._parameter_sharded = True
        hook._synchronize_compute(False, torch.device("cpu"))
        if rank in (0, 1):
            hook._synchronize_compute(False, torch.device("cpu"))

        gathered = [torch.zeros(1) for _ in range(2)]
        torch.distributed.all_gather(
            gathered,
            torch.tensor([rank], dtype=torch.float32),
            group=cfg_group,
        )
        result_queue.put((rank, [int(value.item()) for value in gathered]))
    finally:
        parallel_state._FS = None
        parallel_state._SP = None
        torch.distributed.destroy_process_group()


def test_parameter_sharded_hook_handles_uneven_cfg_branch_dispatch() -> None:
    mp_context = torch.multiprocessing.get_context("spawn")
    manager = mp_context.Manager()
    result_queue = manager.Queue()
    torch.multiprocessing.spawn(
        _uneven_cfg_sharded_worker,
        args=(get_file_store_init_method(), result_queue),
        nprocs=4,
    )

    results = sorted(result_queue.get(timeout=2) for _ in range(4))
    assert results == [
        (0, [0, 2]),
        (1, [1, 3]),
        (2, [0, 2]),
        (3, [1, 3]),
    ]


def _hybrid_sp_worker(
    rank: int,
    init_method: str,
    result_queue: torch.multiprocessing.Queue,
) -> None:
    from vllm_omni.diffusion.distributed import parallel_state

    torch.distributed.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=4,
        timeout=datetime.timedelta(seconds=10),
    )
    try:
        fs_groups = [
            (ranks, torch.distributed.new_group(ranks, timeout=datetime.timedelta(seconds=10)))
            for ranks in ([0, 1], [2, 3])
        ]
        ulysses_groups = [
            (ranks, torch.distributed.new_group(ranks, timeout=datetime.timedelta(seconds=10)))
            for ranks in ([0, 1], [2, 3])
        ]
        ring_groups = [
            (ranks, torch.distributed.new_group(ranks, timeout=datetime.timedelta(seconds=10)))
            for ranks in ([0, 2], [1, 3])
        ]
        sp_group = torch.distributed.new_group(
            [0, 1, 2, 3],
            timeout=datetime.timedelta(seconds=10),
        )
        fs_group = next(group for ranks, group in fs_groups if rank in ranks)
        ulysses_group = next(group for ranks, group in ulysses_groups if rank in ranks)
        ring_group = next(group for ranks, group in ring_groups if rank in ranks)
        parallel_state._FS = SimpleNamespace(world_size=2, device_group=fs_group)
        parallel_state._SP = SimpleNamespace(
            world_size=4,
            device_group=sp_group,
            ulysses_world_size=2,
            ulysses_group=ulysses_group,
            ring_world_size=2,
            ring_group=ring_group,
        )

        compute = rank == 3
        non_sharded_hook = SeaCacheRootHook(SeaCacheConfig())
        non_sharded_result = non_sharded_hook._synchronize_compute(compute, torch.device("cpu"))

        sharded_hook = SeaCacheRootHook(SeaCacheConfig())
        sharded_hook._parameter_sharded = True
        sharded_result = sharded_hook._synchronize_compute(compute, torch.device("cpu"))
        result_queue.put((rank, non_sharded_result, sharded_result))
    finally:
        parallel_state._FS = None
        parallel_state._SP = None
        torch.distributed.destroy_process_group()


def test_hook_synchronizes_full_hybrid_sequence_parallel_group() -> None:
    mp_context = torch.multiprocessing.get_context("spawn")
    manager = mp_context.Manager()
    result_queue = manager.Queue()
    torch.multiprocessing.spawn(
        _hybrid_sp_worker,
        args=(get_file_store_init_method(), result_queue),
        nprocs=4,
    )

    results = sorted(result_queue.get(timeout=2) for _ in range(4))
    assert results == [
        (0, True, True),
        (1, True, True),
        (2, True, True),
        (3, True, True),
    ]


def _plain_tp_worker(
    rank: int,
    init_method: str,
    result_queue: torch.multiprocessing.Queue,
) -> None:
    import vllm.distributed.parallel_state as vllm_parallel_state

    from vllm_omni.diffusion.distributed import parallel_state

    torch.distributed.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=10),
    )
    previous_tp = getattr(vllm_parallel_state, "_TP", None)
    previous_pp = getattr(vllm_parallel_state, "_PP", None)
    try:
        tp_group = torch.distributed.new_group([0, 1], timeout=datetime.timedelta(seconds=10))
        parallel_state._SP = SimpleNamespace(world_size=1, device_group=None)
        vllm_parallel_state._TP = SimpleNamespace(world_size=2, device_group=tp_group)
        vllm_parallel_state._PP = SimpleNamespace(world_size=1, device_group=None)

        hook = SeaCacheRootHook(SeaCacheConfig())
        synced_compute = hook._synchronize_decision(1 if rank == 1 else 0, torch.device("cpu"))
        synced_bypass = hook._synchronize_decision(2 if rank == 1 else 0, torch.device("cpu"))

        # End-to-end forward under plain TP: rank 0 would skip step 1 while rank 1 hits
        # a recoverable indicator error; both must bypass, reset state, and run the TP
        # collective inside _run_gen_layers without mismatching.
        transformer = TinyCosmos3Transformer()
        gen_calls = 0

        def tp_gen_layers(hidden_gen: torch.Tensor) -> torch.Tensor:
            nonlocal gen_calls
            gen_calls += 1
            marker = torch.tensor([1], dtype=torch.int32)
            torch.distributed.all_reduce(marker, group=tp_group)
            return hidden_gen * int(marker.item())

        transformer._run_gen_layers = tp_gen_layers  # type: ignore[method-assign]
        metadata = SimpleNamespace(step=0, sigma=0.5, num_steps=4)
        e2e_hook = _apply_test_hook(transformer, metadata, SeaCacheConfig(threshold=100.0))
        e2e_hook.begin_step(("cond",))
        _run_step(transformer, 500, 1.0, hook=e2e_hook)

        metadata.step = 1
        e2e_hook.begin_step(("cond",))
        if rank == 1:

            def fail_indicator(vision_items, sigma):
                raise RuntimeError("rank-1 indicator failure")

            e2e_hook._build_indicator = fail_indicator  # type: ignore[method-assign]
        _run_step(transformer, 500, 1.0, hook=e2e_hook)

        result_queue.put(
            (
                rank,
                synced_compute,
                synced_bypass,
                gen_calls,
                e2e_hook.full_count,
                e2e_hook.skip_count,
                len(e2e_hook.state_manager._states),
            )
        )
    finally:
        vllm_parallel_state._TP = previous_tp
        vllm_parallel_state._PP = previous_pp
        parallel_state._SP = None
        torch.distributed.destroy_process_group()


def test_hook_synchronizes_tensor_parallel_group() -> None:
    mp_context = torch.multiprocessing.get_context("spawn")
    manager = mp_context.Manager()
    result_queue = manager.Queue()
    torch.multiprocessing.spawn(
        _plain_tp_worker,
        args=(get_file_store_init_method(), result_queue),
        nprocs=2,
    )

    results = sorted(result_queue.get(timeout=5) for _ in range(2))
    assert results == [
        (0, 1, 2, 2, 1, 0, 0),
        (1, 1, 2, 2, 1, 0, 0),
    ]


class _DLORegistry:
    def __init__(self, group: object) -> None:
        self._hook = SimpleNamespace(dp_group=group, dp_size=2)

    def get_hook(self, name: str) -> object | None:
        return self._hook if name == "distributed_layerwise_offload" else None


def _dlo_block(group: object) -> torch.nn.Module:
    block = torch.nn.Module()
    block._hook_registry = _DLORegistry(group)
    return block


@pytest.mark.parametrize("attr, declared", [("blocks", ["blocks"]), ("gen_layers", [])])
def test_hook_collects_dlo_groups_from_declared_offload_blocks(attr: str, declared: list[str]) -> None:
    group = object()

    class Transformer(torch.nn.Module):
        _layerwise_offload_blocks_attrs = declared

        def __init__(self) -> None:
            super().__init__()
            setattr(self, attr, torch.nn.ModuleList([_dlo_block(group), _dlo_block(group)]))

    hook = SeaCacheRootHook(SeaCacheConfig(), extractor_fn=lambda *args, **kwargs: None)
    hook.initialize_hook(Transformer())

    assert hook._collective_skip_groups == [group]


def test_parameter_sharded_hook_fails_open_without_distributed_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hook = SeaCacheRootHook(SeaCacheConfig())
    hook._parameter_sharded = True
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    assert hook._synchronize_compute(False, torch.device("cpu")) is True


def test_hook_keeps_three_transfer_branches_separate() -> None:
    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=1.0, num_steps=3)
    hook = _apply_test_hook(transformer, metadata)
    hook.refresh(transformer)

    contexts = ("cond", "cond_no_control", "uncond")
    for step, (timestep, value) in enumerate(((1000, 1.0), (500, 0.9))):
        metadata.step = step
        metadata.sigma = timestep / 1000
        _run_step(transformer, timestep, value, hook=hook, context=contexts[0], control=0.5)
        _run_step(transformer, timestep, value, hook=hook, context=contexts[1])
        _run_step(transformer, timestep, value, hook=hook, context=contexts[2], control=0.5)

    assert set(hook.state_manager._states) == set(contexts)
    assert hook.full_count == 3
    assert hook.skip_count == 3
    assert len(hook.state_manager._states["cond"].previous_indicator) == 1
    assert len(hook.state_manager._states["cond_no_control"].previous_indicator) == 1


def test_hook_fails_open_without_noisy_vision() -> None:
    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=1.0, num_steps=3)
    hook = _apply_test_hook(transformer, metadata)
    hook.refresh(transformer)
    all_clean = torch.zeros(1, 1, 2, 1, 1)

    _run_step(transformer, 1000, 1.0, hook=hook, noisy_frame_mask=all_clean)
    metadata.step = 1
    metadata.sigma = 0.5
    _run_step(transformer, 500, 0.9, hook=hook, noisy_frame_mask=all_clean)

    assert hook.full_count == 0
    assert hook.skip_count == 0


def test_conditioning_only_model_failure_runs_forward_once(monkeypatch: pytest.MonkeyPatch) -> None:
    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=1.0, num_steps=3)
    hook = _apply_test_hook(transformer, metadata)
    hook.refresh(transformer)
    forward_calls = 0

    def fail_forward(hidden_gen: torch.Tensor) -> torch.Tensor:
        nonlocal forward_calls
        forward_calls += 1
        raise RuntimeError("model forward failed")

    monkeypatch.setattr(transformer, "_run_gen_layers", fail_forward)
    all_clean = torch.zeros(1, 1, 2, 1, 1)

    with pytest.raises(RuntimeError, match="model forward failed"):
        _run_step(transformer, 1000, 1.0, hook=hook, noisy_frame_mask=all_clean)

    assert forward_calls == 1


def test_hook_fails_open_without_explicit_context() -> None:
    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=1.0, num_steps=2)
    hook = _apply_test_hook(transformer, metadata)
    hook.refresh(transformer)

    _run_step(transformer, 1000, 1.0)

    assert hook.full_count == 0
    assert hook.skip_count == 0
    assert hook.state_manager._states == {}


def test_hook_uses_exact_sigma_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.cache.seacache import hook as hook_module

    transformer = TinyCosmos3Transformer()
    metadata = SimpleNamespace(step=0, sigma=0.37, num_steps=2)
    observed_sigmas: list[float] = []
    original_filter = hook_module.apply_sea_filter

    def recording_filter(hidden_states: torch.Tensor, sigma: float, power_exp: float) -> torch.Tensor:
        observed_sigmas.append(sigma)
        return original_filter(hidden_states, sigma, power_exp)

    monkeypatch.setattr(hook_module, "apply_sea_filter", recording_filter)
    hook = _apply_test_hook(transformer, metadata)
    hook.refresh(transformer)
    _run_step(transformer, timestep=999, value=1.0, hook=hook)

    assert observed_sigmas
    assert all(sigma == pytest.approx(0.37) for sigma in observed_sigmas)


def test_backend_selector_and_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(EXTRACTOR_REGISTRY, "TinyCosmos3Transformer", _extract_tiny_cosmos3_context)

    class FSDPTinyCosmos3Transformer(TinyCosmos3Transformer):
        pass

    assert get_extractor(FSDPTinyCosmos3Transformer) is _extract_tiny_cosmos3_context
    backend = get_cache_backend(
        "sea_cache",
        {
            "sea_threshold": 0.4,
            "sea_residual_order": 0,
        },
    )
    assert isinstance(backend, SeaCacheBackend)
    assert backend.config.sea_threshold == 0.4

    pipeline = Cosmos3OmniDiffusersPipeline()
    backend.enable(pipeline)
    hook = pipeline.transformer._hook_registry.get_hook(SeaCacheRootHook._HOOK_NAME)
    assert isinstance(hook, SeaCacheRootHook)
    assert callable(getattr(pipeline, "_cache_context_factory", None))
    assert getattr(pipeline, "_cache_begin_step", None) == hook.begin_step
    for name in ("_seacache_skip", "_seacache_record", "_seacache_residual", "_seacache_last_residual"):
        assert not hasattr(pipeline.transformer, name)
    pipeline._current_step_index = 0
    pipeline._current_sigma = 1.0
    pipeline._num_timesteps = 7
    _run_step(pipeline.transformer, 1000, 1.0, hook=hook)
    assert hook.full_count == 1

    backend.refresh(pipeline, num_inference_steps=7)
    assert getattr(pipeline, "_cache_begin_step", None) == hook.begin_step
    assert hook.full_count == 0
    assert hook.skip_count == 0
    assert hook.state_manager._states == {}


def test_backend_uses_resolved_pipeline_metadata_not_refresh_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(EXTRACTOR_REGISTRY, "TinyCosmos3Transformer", _extract_tiny_cosmos3_context)
    pipeline = Cosmos3OmniDiffusersPipeline()
    backend = SeaCacheBackend(DiffusionCacheConfig())
    backend.enable(pipeline)
    hook = pipeline.transformer._hook_registry.get_hook(SeaCacheRootHook._HOOK_NAME)
    assert isinstance(hook, SeaCacheRootHook)
    backend.refresh(pipeline, num_inference_steps=35)
    pipeline._num_timesteps = 50
    pipeline._current_step_index = 0
    pipeline._current_sigma = 1.0
    _run_step(pipeline.transformer, 1000, 1.0, hook=hook)
    assert hook.full_count == 1
    assert hook.num_inference_steps_callback is not None
    assert hook.num_inference_steps_callback() == 50

    pipeline._current_step_index = 1
    pipeline._current_sigma = 0.98
    _run_step(pipeline.transformer, 980, 0.99, hook=hook)
    assert hook.full_count == 1
    assert hook.skip_count == 1


def test_shared_config_defaults() -> None:
    config = DiffusionCacheConfig()
    assert config.sea_threshold == 0.25
    assert config.sea_residual_order == 1
    assert config.sea_max_consecutive_cached == 2
    assert config.sea_power_exp == 3.0


def test_strategy_cache_misses_dispatch_without_resetting_history():
    from vllm_omni.diffusion.attention.strategy import AttentionStrategyRunner, ForwardStrategyPlan
    from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

    metadata = SimpleNamespace(step=0, sigma=1.0, num_steps=4)
    layouts = []

    class StrategyTransformer(TinyCosmos3Transformer):
        _run_gen_stack = Cosmos3VFMTransformer._run_gen_stack

        def _run_gen_layers(self, hidden_gen):
            return self._run_gen_stack(hidden_gen)

        def _run_gen_layers_from_prep(self, prep, attention_layout, attention_context):
            layouts.append(attention_layout)
            return prep * (2 + attention_layout)

    transformer = StrategyTransformer()
    transformer.norm_moe_gen = torch.nn.Identity()
    plan = ForwardStrategyPlan(("dense", "sparse"), "step_index", ((1, 0), (None, 1)))
    transformer.forward_with_attention_layout = lambda **kwargs: None
    runner = AttentionStrategyRunner(transformer, plan)
    transformer._attention_strategy_runner = runner
    hook = _apply_test_hook(transformer, metadata, SeaCacheConfig(threshold=100.0, max_consecutive_cached=2))
    hook.refresh(transformer)
    for step, timestep in enumerate((1000, 750, 500, 250)):
        metadata.step = step
        metadata.sigma = timestep / 1000
        with override_forward_context(ForwardContext(denoise_step_idx=step, total_denoise_steps=4)):
            _run_step(transformer, timestep, 1.0 - step * 0.01, hook=hook)
    assert layouts == [0, 1]
    assert hook.full_count == 2
    assert hook.skip_count == 2
    assert [step for step, _ in hook.state_manager._states["cond"].history] == [0, 3]

    # Explicit warmup must exercise both layouts even through the cache boundary.
    runner.set_warmup(True)
    layouts.clear()
    with override_forward_context(ForwardContext(denoise_step_idx=3, total_denoise_steps=4)):
        result = transformer._run_gen_stack(torch.ones(1))
    assert layouts == [0, 1]
    torch.testing.assert_close(result, torch.full((1,), 3.0))
    assert runner.warmup_status()["layouts_pending"] == ()
