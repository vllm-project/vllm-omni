# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The released MAGI-2 transformer on a tiny configuration: checkpoint loading and rank layouts."""

from __future__ import annotations

import json
import os
import tempfile
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

import vllm_omni.diffusion.models.magi2.modeling as modeling_module
from vllm_omni.diffusion.models.magi2.configuration import (
    MAGI2_CONFIG,
    Magi2Config,
    Magi2MoEConfig,
)
from vllm_omni.diffusion.models.magi2.modeling import (
    AUDIO,
    CHECKPOINT_INDEX_FILE,
    EXPERT_WEIGHT_NAMES,
    TEXT,
    VIDEO,
    Magi2Transformer,
)
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

_WORLD_SIZE = 4
_TEXT_CHANNELS = 40
_TIME_CHANNELS = 16
pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def _tiny_config() -> Magi2Config:
    # Four key / value heads and four MoE heads split over one, two and four ranks.
    return Magi2Config(
        num_layers=4,
        hidden_size=64,
        head_dim=16,
        num_heads_q=8,
        num_heads_kv=4,
        video_in_channels=48,
        audio_in_channels=64,
        text_in_channels=_TEXT_CHANNELS,
        intermediate_size=96,
        multimodal_layers=(0, 3),
        num_streams=4,
        moe=Magi2MoEConfig(
            num_heads=4,
            num_experts=6,
            top_k=2,
            route_scale=5.16,
            layers=(1, 2),
            expert_intermediate_size=24,
            shared_expert_intermediate_size=20,
            modality_specific_expert_intermediate_size=28,
            split_merge_intermediate_size=48,
        ),
    )


def _initialize(model: Magi2Transformer) -> None:
    generator = torch.Generator(device="cpu").manual_seed(71)
    with torch.no_grad():
        for parameter in model.parameters():
            values = torch.randn(parameter.shape, dtype=torch.float32, generator=generator)
            parameter.copy_((values * (0.3 if parameter.dim() > 1 else 1.0)).to(parameter.dtype))
        for name, buffer in model.named_buffers():
            if name.endswith("expert_bias"):
                buffer.copy_(torch.randn(buffer.shape, generator=generator) * 0.2)


def _oracle(config: Magi2Config | None = None) -> Magi2Transformer:
    model = Magi2Transformer(config if config is not None else _tiny_config()).eval()
    _initialize(model)
    return model


def _inputs(
    padding: int = 3,
    *,
    width: int = 64,
    video_rows: int = 20,
    audio_rows: int = 8,
    text_rows: int = 6,
    references: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Rows in pipeline order: video, audio, text, reference audio, reference video, then TEXT padding."""

    generator = torch.Generator(device="cpu").manual_seed(113)
    kinds = [VIDEO] * video_rows + [AUDIO] * audio_rows + [TEXT] * text_rows
    if references:
        kinds += [AUDIO, AUDIO, VIDEO]
    valid = len(kinds)
    modality = torch.tensor(kinds + [TEXT] * padding)
    # The token rows are drawn first, so they are the same for every amount of padding.
    x = torch.randn(valid, width, generator=generator)
    text = torch.randn(text_rows, _TEXT_CHANNELS, generator=generator).bfloat16()
    coords = torch.rand(valid, 10, generator=generator) * 5
    coords[:, 4:7] = torch.randint(1, 6, (valid, 3), generator=generator).float()
    coords[:, 7:10] = coords[:, 4:7]
    time_features = torch.randn(valid, _TIME_CHANNELS, generator=generator)

    def pad(rows: torch.Tensor) -> torch.Tensor:
        return torch.cat([rows, rows.new_zeros(padding, rows.shape[1])])

    return pad(x), pad(text), pad(coords), modality, pad(time_features), valid


def _checkpoint_dir(model: Magi2Transformer, directory: str) -> None:
    """Write ``model`` the way the release ships it: safetensors shards and an index."""

    state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    _write_checkpoint(state, directory)


def _write_checkpoint(state: dict[str, torch.Tensor], directory: str) -> None:
    names = sorted(state)
    shards = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    weight_map = {}
    for shard, shard_names in shards.items():
        save_file({name: state[name] for name in shard_names}, os.path.join(directory, shard))
        weight_map.update(dict.fromkeys(shard_names, shard))
    with open(os.path.join(directory, CHECKPOINT_INDEX_FILE), "w") as handle:
        json.dump({"metadata": {}, "weight_map": weight_map}, handle)


def _is_expert_bank(name: str) -> bool:
    return name.rpartition(".")[2] in EXPERT_WEIGHT_NAMES


def test_released_configuration_matches_the_checkpoint_geometry():
    config = MAGI2_CONFIG
    config.validate()
    assert (config.num_layers, config.hidden_size, config.num_heads_q, config.num_heads_kv) == (40, 6144, 64, 8)
    assert config.virtual_width == 4 * 6144
    assert config.rope_dim == 96
    assert config.multimodal_layers == (0, 1, 38, 39)
    assert config.moe.layers == tuple(range(2, 38))
    assert (config.moe.num_heads, config.moe.num_experts, config.moe.top_k) == (16, 256, 8)


def test_strict_load_reproduces_the_forward():
    oracle = _oracle()
    model = Magi2Transformer(_tiny_config()).eval()
    loaded = model.load_weights((f"transformer.{name}", tensor) for name, tensor in oracle.state_dict().items())
    assert loaded == set(model.state_dict())

    inputs = _inputs()
    with torch.no_grad():
        expected, actual = oracle(*inputs), model(*inputs)
    assert expected.shape == (inputs[0].shape[0], 64)
    assert expected.dtype == torch.float32
    assert torch.isfinite(expected).all()
    assert torch.equal(actual, expected)


def test_load_rejects_unknown_missing_and_mistyped_weights():
    oracle = _oracle()
    state = dict(oracle.state_dict())
    model = Magi2Transformer(_tiny_config())

    with pytest.raises(ValueError, match="unexpected MAGI-2 checkpoint weight"):
        model.load_weights([("block.layers.0.not_a_weight", torch.zeros(1))])

    name = next(iter(state))
    with pytest.raises(ValueError, match="missing"):
        model.load_weights((key, tensor) for key, tensor in state.items() if key != name)

    wrong_dtype = torch.float32 if state[name].dtype != torch.float32 else torch.bfloat16
    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        model.load_weights([(name, state[name].to(wrong_dtype))])


def test_expert_banks_are_read_from_the_checkpoint_directory(tmp_path):
    oracle = _oracle()
    _checkpoint_dir(oracle, str(tmp_path))
    state = oracle.state_dict()
    dense = [(name, tensor) for name, tensor in state.items() if not _is_expert_bank(name)]
    assert len(dense) < len(state)

    model = Magi2Transformer(_tiny_config()).eval()
    with pytest.raises(ValueError, match="missing"):
        model.load_weights(dense)
    loaded = model.load_weights(dense, expert_checkpoint_dir=str(tmp_path))
    assert loaded == set(state)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, state[name]), name


def test_padding_rows_leave_the_tokens_unchanged():
    oracle = _oracle()
    short, long = _inputs(padding=3), _inputs(padding=7)
    valid = short[-1]
    with torch.no_grad():
        expected, actual = oracle(*short), oracle(*long)
    assert torch.equal(actual[:valid], expected[:valid])


@torch.no_grad()
def _check_video_cache(model: Magi2Transformer, oracle: Magi2Transformer) -> None:
    """Compare suffix replay with a dense pass that freezes the video input to each middle layer."""
    import cache_dit

    from vllm_omni.diffusion.cache.cachedit.model_specific import enable_cache_for_magi2
    from vllm_omni.diffusion.data import DiffusionCacheConfig
    from vllm_omni.diffusion.models.magi2.video_cache import VideoCachePlan

    video = 48
    x, text, coords, ids, times, valid = _inputs(padding=2, video_rows=video, references=False)
    config = DiffusionCacheConfig(
        Fn_compute_blocks=1,
        Bn_compute_blocks=1,
        max_warmup_steps=1,
        scm_steps_mask=[1, 0, 0, 1],
        scm_steps_policy="static",
    )
    model.video_cache_plan = VideoCachePlan(model, config)
    pipe = type("Magi2VideoTestPipeline", (), {"transformer": model})()
    result = enable_cache_for_magi2(pipe, config)
    rows = []
    hook = model.layers[1].register_forward_hook(lambda _, args, out: rows.append(len(out)))
    before_back = []
    back_hook = model.layers[-1].register_forward_pre_hook(lambda *_: before_back.append(len(rows)))
    try:
        result.refresh(pipe, 4, verbose=False)
        metadata = model.prepare_metadata(coords, ids, valid, video)
        ctx, rope, _, _ = oracle.prepare_metadata(coords, ids, valid, video)
        for step in range(4):
            x[ids == AUDIO] += 0.25
            actual = model(x, text, coords, ids, times, valid, video_rows=video, packed_metadata=metadata)

            hidden = oracle.pre_adapter(x, text, ctx)
            hidden[:, :_TIME_CHANNELS] = times
            front = oracle.layers[0](hidden, rope, ctx)
            hidden = front
            if step == 0:
                frozen = []
            for i, layer in enumerate(oracle.layers[1:-1]):
                if step == 0:
                    frozen.append(hidden[:video])
                elif step in (1, 2):
                    hidden = torch.cat((frozen[i], hidden[video:]))
                hidden = layer(hidden, rope, ctx)
            if step == 0:
                residual = hidden[:video] - front[:video]
            elif step in (1, 2):
                hidden = torch.cat((front[:video] + residual, hidden[video:]))
            expected = oracle.post_adapter(oracle.layers[-1](hidden, rope, ctx), ctx)
            torch.testing.assert_close(actual[:valid], expected[:valid], atol=2e-5, rtol=2e-4)
        degree = model.layout.sp.world_size
        suffix = (valid - video + degree - 1) // degree
        assert rows == [len(ids) // degree, suffix, suffix, len(ids) // degree]
        assert before_back == [1, 2, 3, 4]
    finally:
        back_hook.remove()
        hook.remove()
        cache_dit.disable_cache(result.targets[0])


def test_video_cache_recomputes_audio_and_text():
    _check_video_cache(_oracle(), _oracle())


@pytest.mark.parametrize(
    ("mode", "offload", "storage"),
    [
        ("recompute", None, "gpu"),
        ("recompute", "always", "cpu"),
        ("recompute", "fallback", "cpu"),
        ("recompute", "never", "disabled"),
        ("split", None, "disabled"),
        ("unified", None, None),
    ],
)
@torch.no_grad()
def test_cache_mode_routes_nonvideo_rows(mode, offload, storage):
    import cache_dit

    from vllm_omni.diffusion.cache.cachedit.model_specific import enable_cache_for_magi2
    from vllm_omni.diffusion.data import DiffusionCacheConfig
    from vllm_omni.diffusion.models.magi2.cache_modes import configure_cache_mode

    model = _oracle()
    config = DiffusionCacheConfig(
        Fn_compute_blocks=1,
        Bn_compute_blocks=1,
        max_warmup_steps=4,
        enable_taylorseer=True,
        taylorseer_order=2,
        scm_steps_mask=[1, 1, 1, 1, 0, 0, 1],
        scm_steps_policy="static",
    )
    options = {"magi2_cache_mode": mode}
    if offload:
        options["magi2_kv_offload"] = offload
        if offload != "always":
            options["magi2_kv_max_gib"] = 1 / 1024**3
    configure_cache_mode(model, config, options)
    x, text, coords, ids, times, valid = _inputs(padding=2, video_rows=48, references=False)
    metadata = model.prepare_metadata(coords, ids, valid, 48)
    pipe = type("Magi2VideoTestPipeline", (), {"transformer": model})()
    fronts, backs, rows = [], [], []
    hooks = [
        model.layers[0].register_forward_hook(lambda _, args, out: fronts.append(out.clone())),
        model.layers[1].register_forward_hook(lambda _, args, out: rows.append(len(out))),
        model.layers[-1].register_forward_pre_hook(lambda _, args: backs.append(args[0].clone())),
    ]
    result = enable_cache_for_magi2(pipe, config)
    try:
        result.refresh(pipe, 7, verbose=False)
        for step in range(7):
            x[ids == AUDIO] += 0.25
            model(x, text, coords, ids, times, valid, video_rows=48, packed_metadata=metadata)
            if step == 4:
                cache = metadata[0].video_cache
                assert (cache.storage if cache else None) == storage
        replay = storage in ("gpu", "cpu")
        assert rows == [64] * 4 + ([14, 14] if replay else []) + [64]
        if storage == "disabled":
            residual = backs[3] - fronts[3]
            delta = residual.float() - (backs[2] - fronts[2]).float()
            for step in (4, 5):
                prediction = residual.clone()
                audio = residual[ids == AUDIO].float() + delta[ids == AUDIO] * (step - 3)
                prediction[ids == AUDIO] = audio.to(residual.dtype)
                expected = fronts[step] + prediction
                torch.testing.assert_close(backs[step][48:valid], expected[48:valid], rtol=0, atol=0)
        if metadata[0].video_cache is not None:
            assert not metadata[0].video_cache.kv
    finally:
        for hook in hooks:
            hook.remove()
        cache_dit.disable_cache(result.targets[0])


@pytest.mark.parametrize("copy_engine", [False, True])
def test_video_cache_limits_eager_transfers_to_replay(copy_engine):
    from dataclasses import replace

    from vllm_omni.diffusion.data import DiffusionCacheConfig
    from vllm_omni.diffusion.distributed import a2a_permute
    from vllm_omni.diffusion.models.magi2.video_cache import VideoCache, VideoCachePlan

    model = _oracle()
    model.layout = replace(model.layout, copy_engine=copy_engine)
    config = DiffusionCacheConfig(
        scm_steps_mask=[1, 0], scm_steps_policy="static", Fn_compute_blocks=1, Bn_compute_blocks=1
    )
    plan = VideoCachePlan(model, config)
    x, _, coords, ids, _, valid = _inputs(video_rows=48, references=False)
    cache = VideoCache(model, plan, coords, ids, valid, video_rows=48)
    cache.save_suffix(x, step=1)
    cache.kv[plan.first] = (x, x)

    def abort(*args):
        assert a2a_permute._EAGER_CE.get() is copy_engine
        assert cache.ctx.replay_kv is not None
        raise RuntimeError("aborted")

    with patch.object(plan.layers[0], "forward", side_effect=abort), pytest.raises(RuntimeError, match="aborted"):
        cache.replay(x, step=1)
    assert cache.ctx.replay_kv is None
    assert not a2a_permute._EAGER_CE.get()


def test_video_cache_rejects_adaptive_schedule_and_missing_back_blocks():
    from vllm_omni.diffusion.data import DiffusionCacheConfig
    from vllm_omni.diffusion.models.magi2.video_cache import VideoCachePlan

    model = _oracle()
    config = DiffusionCacheConfig(scm_steps_mask=[1, 0], Bn_compute_blocks=1)
    with pytest.raises(ValueError, match="static"):
        VideoCachePlan(model, config)
    config.scm_steps_policy = "static"
    config.Bn_compute_blocks = 0
    with pytest.raises(ValueError, match="back blocks"):
        VideoCachePlan(model, config)


def _distributed_worker(rank: int, rendezvous: str, checkpoint_dir: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=_WORLD_SIZE)
    try:
        singleton = Magi2ParallelGroup(None, world_size=1, rank=0)
        with patch.object(modeling_module, "get_magi2_ulysses_group", return_value=singleton):
            oracle = _oracle()
            # Seven padding rows make the 44 rows divisible by two and by four.
            inputs = _inputs(padding=7)
            with torch.no_grad():
                expected = oracle(*inputs)
        state = oracle.state_dict()
        dense = [(name, tensor) for name, tensor in state.items() if not _is_expert_bank(name)]
        if rank == 0:
            _checkpoint_dir(oracle, checkpoint_dir)
        dist.barrier()

        # Every rank creates every subgroup, in the same order, as torch.distributed requires.
        pairs = [dist.new_group(ranks=list(ranks), backend="gloo") for ranks in ((0, 1), (2, 3))]
        layouts = (
            ("sp2", Magi2ParallelGroup(pairs[rank // 2], world_size=2, rank=rank % 2)),
            ("sp4", Magi2ParallelGroup(dist.group.WORLD, world_size=_WORLD_SIZE, rank=rank)),
        )
        for layout_name, group in layouts:
            with patch.object(modeling_module, "get_magi2_ulysses_group", return_value=group):
                model = Magi2Transformer(_tiny_config()).eval()
                # Each rank holds only its own MoE heads' experts.
                moe = model.block.layers[1].mlp.moe_mlp
                assert moe.W_down.shape[0] == moe.num_heads // group.world_size * moe.num_experts
                assert model.load_weights(dense, expert_checkpoint_dir=checkpoint_dir) == set(model.state_dict())
                with torch.no_grad():
                    actual = model(*inputs)
                if layout_name == "sp4":
                    _check_video_cache(model, oracle)

            max_abs_error = (actual - expected).abs().max()
            dist.all_reduce(max_abs_error, op=dist.ReduceOp.MAX)
            close = torch.tensor(int(torch.allclose(actual, expected, atol=2e-5, rtol=2e-4)), dtype=torch.int32)
            dist.all_reduce(close, op=dist.ReduceOp.MIN)
            if not close.item():
                raise AssertionError(
                    f"{layout_name} differs from the single-rank oracle; "
                    f"global max absolute error={max_abs_error.item():.8g}"
                )
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_sequence_parallel_layouts_match_single_rank_oracle() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        rendezvous = f"file://{os.path.join(temp_dir, 'gloo-rendezvous')}"
        checkpoint_dir = os.path.join(temp_dir, "checkpoint")
        os.makedirs(checkpoint_dir)
        mp.spawn(_distributed_worker, args=(rendezvous, checkpoint_dir), nprocs=_WORLD_SIZE, join=True)


def test_sequence_parallel_degree_must_divide_the_key_value_heads():
    group = Magi2ParallelGroup(None, world_size=3, rank=0)
    with patch.object(modeling_module, "get_magi2_ulysses_group", return_value=group):
        with pytest.raises(ValueError, match="key / value heads"):
            Magi2Transformer(_tiny_config())


def test_custom_block_uses_valid_rows_and_scales_sink_once():
    q = torch.ones(11, 8, 128, dtype=torch.bfloat16)
    kv = q[:, :1]
    sinks = torch.linspace(-3, 4, 8)
    lse = torch.arange(7, dtype=torch.float32).expand(8, -1)
    calls = []

    def block(query, key, value):
        calls.append(len(query))
        assert len(query) == len(key) == len(value) == 7
        return query, lse

    actual = modeling_module.attention_with_sinks(q, kv, kv, sinks, 7, block=block)
    weight = torch.sigmoid(lse.T - sinks)
    assert torch.equal(actual[:7], weight[..., None].expand_as(q[:7]).bfloat16())
    assert not actual[7:].count_nonzero()
    assert not modeling_module.attention_with_sinks(q, kv, kv, sinks, 0, block=block).count_nonzero()
    assert calls == [7]


def test_sparse_target_with_global_references_and_sinks():
    from vllm_omni.diffusion.models.magi2.sparse import get_sparse_attention

    generator = torch.Generator().manual_seed(504)
    q, k, v = (torch.randn(19, heads, 16, generator=generator) for heads in (4, 2, 2))
    sinks = torch.randn(4, generator=generator)
    assert get_sparse_attention(q, k, v, sinks, 17, window=12, video_rows=12) is None
    actual = get_sparse_attention(q, k, v, sinks, 17, window=3, video_rows=12)
    assert actual is not None
    scores = torch.einsum("qhd,khd->qhk", q[:17], k[:17].repeat_interleave(2, 1)) / 4
    for i in range(12):
        start = i // 3 * 3
        scores[i, :, : max(start - 3, 0)] = -torch.inf
        scores[i, :, start + 6 : 12] = -torch.inf
    probs = torch.cat((scores, sinks[None, :, None].expand(17, -1, -1)), dim=-1).softmax(-1)
    expected = torch.einsum("qhk,khd->qhd", probs[..., :-1], v[:17].repeat_interleave(2, 1))
    torch.testing.assert_close(actual[:17], expected)
    assert not actual[17:].count_nonzero()


def test_base_cache_hits_nested_dit_and_releases_state():
    import cache_dit

    from vllm_omni.diffusion.cache.cachedit.model_specific import enable_cache_for_magi2
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    model = _oracle()
    pipe = type("Magi2VideoTestPipeline", (), {"transformer": model})()
    config = DiffusionCacheConfig(
        Fn_compute_blocks=1, Bn_compute_blocks=0, max_warmup_steps=1, residual_diff_threshold=1.0
    )
    result = enable_cache_for_magi2(pipe, config)
    result.refresh(pipe, 4, verbose=False)
    counts = [0] * len(model.layers)
    hooks = [
        layer.register_forward_hook(
            lambda _module, _args, _output, index=i: counts.__setitem__(index, counts[index] + 1)
        )
        for i, layer in enumerate(model.layers)
    ]
    try:
        with torch.no_grad():
            x = _inputs()
            assert torch.isfinite(model(*x)).all()
            assert torch.isfinite(model(*x)).all()
        assert counts == [2, 1, 1, 1]
    finally:
        for hook in hooks:
            hook.remove()
        cache_dit.disable_cache(result.targets[0])
    assert not getattr(model.block, "_is_cached", False)
