# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU checks that Kandinsky 6 acceleration hooks are actually wired."""

import sys

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.cache.cachedit import CUSTOM_DIT_ENABLERS, CacheDiTBackend
from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.models.kandinsky6 import pipeline_kandinsky6 as k6
from vllm_omni.diffusion.models.kandinsky6.cache_accel import K6_PRO_MAG_RATIOS, K6StepCache
from vllm_omni.diffusion.models.kandinsky6.kandinsky6_transformer import Kandinsky6Transformer3DModel, RoPE1D, RoPE3D
from vllm_omni.diffusion.models.kandinsky6.pipeline_kandinsky6 import _shard_loaded_weight
from vllm_omni.diffusion.registry import _NO_CACHE_ACCELERATION
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_shard_loaded_weight_narrows_column_parallel_output():
    class _Owner:
        tp_rank = 1

        def weight_loader(self, param, loaded):
            del param, loaded

    param = nn.Parameter(torch.empty(2, 4))
    param.output_dim = 0
    param.weight_loader = _Owner().weight_loader
    loaded = torch.arange(16, dtype=torch.float32).reshape(4, 4)

    shard = _shard_loaded_weight(param, loaded)

    assert tuple(shard.shape) == (2, 4)
    torch.testing.assert_close(shard, loaded[2:4])


def test_row_bias_is_not_sharded_when_shapes_match():
    class _Owner:
        tp_rank = 1

        def weight_loader(self, param, loaded):
            del param, loaded

    param = nn.Parameter(torch.empty(4))
    param.output_dim = 0
    param.weight_loader = _Owner().weight_loader
    loaded = torch.arange(4, dtype=torch.float32)

    shard = _shard_loaded_weight(param, loaded)

    torch.testing.assert_close(shard, loaded)


def test_hsdp_predicate_matches_visual_blocks_only_when_indexed():
    assert Kandinsky6Transformer3DModel._is_transformer_block("visual_transformer_blocks.3", nn.Identity())
    assert Kandinsky6Transformer3DModel._is_transformer_block("video_text_transformer_blocks.0", nn.Identity())
    assert not Kandinsky6Transformer3DModel._is_transformer_block("visual_embeddings", nn.Identity())
    assert Kandinsky6Transformer3DModel._hsdp_shard_conditions


def test_sp_plan_shards_visual_tokens_and_gathers_before_the_head():
    plan = Kandinsky6Transformer3DModel._sp_plan
    assert "_sp_visual_shard" in plan
    assert "_sp_visual_rope" in plan
    assert plan["_sp_visual_gather"].gather_dim == 1
    assert Kandinsky6Transformer3DModel._magcache_block_attrs == ("visual_transformer_blocks",)


def test_k6_is_not_on_the_no_cache_list_and_enablers_are_registered():
    from vllm_omni.diffusion.cache.teacache.backend import CUSTOM_TEACACHE_ENABLERS

    assert "Kandinsky6TI2VAPipeline" not in _NO_CACHE_ACCELERATION
    assert "Kandinsky6TI2VAPipeline" in CUSTOM_TEACACHE_ENABLERS
    assert "Kandinsky6TI2VAPipeline" in CUSTOM_DIT_ENABLERS
    assert len(K6_PRO_MAG_RATIOS) == 100


def test_step_cache_skips_only_after_a_real_step():
    cache = K6StepCache(
        kind="mag",
        threshold=0.24,
        max_skip_steps=3,
        retention_ratio=0.0,
        mag_ratios=(1.0, 1.0),
    )
    assert cache.should_skip(0) is False
    cache.store(torch.zeros(1), torch.zeros(1))
    assert cache.should_skip(1) is True


class _FusedBlock(nn.Module):
    def forward(self, video, audio):
        return video + 1, audio + 1


class _TinyDiT(nn.Module):
    visual_cond = False
    dtype = torch.float32

    def __init__(self, grid):
        super().__init__()
        self.grid = grid
        self.visual_transformer_blocks = nn.ModuleList([_FusedBlock(), _FusedBlock()])
        self.visual_rope_embeddings = RoPE3D((4, 4, 4))
        self.text_rope_embeddings = RoPE1D(4)
        self.audio_rope_embeddings = RoPE1D(4)

    def clear_text_proj_cache(self):
        pass

    def forward(self, x_video, x_audio, **_kwargs):
        for block in self.visual_transformer_blocks:
            x_video, x_audio = block(x_video, x_audio)
        return x_video.repeat_interleave(self.grid, dim=-1), x_audio.repeat_interleave(self.grid, dim=-1)


def _make_pipeline(monkeypatch, distilled=False):
    monkeypatch.setattr(k6, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(k6, "postprocess_audio", lambda bundle, vae, normalization_mode: None)
    scheduler = (
        k6.KandinskyPiFlowScheduler(n_grid=2, num_policy_substeps=4) if distilled else k6.KandinskyFlowMatchScheduler()
    )
    pipeline = k6.Kandinsky6TI2VAPipeline(
        transformer=_TinyDiT(getattr(scheduler, "n_grid", 1)).eval(),
        vae=nn.Identity(),
        audio_vae=nn.Identity(),
        text_encoder=nn.Identity(),
        scheduler=scheduler,
    )
    embeds = {"text_embeds": torch.ones(1, 4), "pooled_embed": torch.ones(1, 4)}
    monkeypatch.setattr(pipeline, "encode_prompt", lambda prompt: (embeds, torch.tensor([0, 1]), None))
    return pipeline


def _run_request(pipeline, entrypoint, scale):
    sampling = OmniDiffusionSamplingParams(
        height=16, width=16, num_frames=5, num_inference_steps=4, guidance_scale=scale, seed=7, output_type="latent"
    )
    req = OmniDiffusionRequest(prompt="a fox", request_id="k6", sampling_params=sampling)
    if entrypoint == "diffuse":
        pipeline(DiffusionRequestBatch(requests=[req]))
        assert pipeline.scheduler.step_index == 4
    else:
        state = StepRequestState(request_id=req.request_id, sampling=sampling, prompt=req.prompt)
        pipeline.prepare_encode(state)
        for _ in range(state.total_steps):
            pipeline.step_scheduler(state, pipeline.denoise_step(None, states=[state]))
        assert state.scheduler.step_index == 4


@pytest.mark.parametrize("entrypoint", ["diffuse", "prepare_encode"])
@pytest.mark.parametrize("distilled", [False, True], ids=["base", "piflow"])
def test_cache_dit_counts_each_denoise_step(monkeypatch, request, entrypoint, distilled):
    pipeline = _make_pipeline(monkeypatch, distilled)
    model = pipeline.transformer
    backend = CacheDiTBackend({"max_warmup_steps": 2})
    backend.enable(pipeline)
    request.addfinalizer(lambda: backend.disable(pipeline))

    scales = [(1.0, False)] if distilled else [(5.0, True), (1.0, False), (5.0, True), (1.0000005, False), (0.5, True)]
    for scale, paired in scales:
        backend.refresh(pipeline, 4, verbose=False)
        _run_request(pipeline, entrypoint, scale)
        context = model._context_manager.get_context(model._context_names[0])
        assert context.transformer_executed_steps == (8 if paired else 4)
        assert (context.executed_steps, context.cache_config.enable_separate_cfg, context.cached_steps) == (
            4,
            paired,
            [2, 3],
        )
        assert context.cfg_cached_steps == ([2, 3] if paired else [])
        assert context.cache_config.num_inference_steps == 4


@pytest.mark.parametrize("entrypoint", ["diffuse", "prepare_encode"])
@pytest.mark.parametrize("rank", [0, 1])
def test_cache_dit_counts_one_forward_per_cfg_rank(monkeypatch, mocker, request, entrypoint, rank):
    pipeline = _make_pipeline(monkeypatch)
    group = mocker.Mock(spec=parallel_state.GroupCoordinator, world_size=2, rank_in_group=rank)
    group.all_gather.side_effect = lambda pred, separate_tensors: [pred, pred]
    monkeypatch.setattr(parallel_state, "_CFG", group)
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr("vllm.distributed.get_tensor_model_parallel_world_size", lambda: 1)
    backend = CacheDiTBackend({"max_warmup_steps": 2})
    backend.enable(pipeline)
    request.addfinalizer(lambda: backend.disable(pipeline))

    backend.refresh(pipeline, 4, verbose=False)
    _run_request(pipeline, entrypoint, 5.0)
    model = pipeline.transformer
    context = model._context_manager.get_context(model._context_names[0])
    assert group.all_gather.called
    assert model._context_manager._cfg_parallel_only is True
    assert context.cache_config.enable_separate_cfg is False
    assert context.executed_steps == context.transformer_executed_steps == 4
    assert context.cached_steps == [2, 3]


@pytest.mark.parametrize("entrypoint", ["diffuse", "prepare_encode"])
def test_no_cache_dit_refresh_when_disabled_or_magcache_fallback(monkeypatch, mocker, request, entrypoint):
    pipeline = _make_pipeline(monkeypatch)
    refresh = mocker.patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit.refresh_context")
    _run_request(pipeline, entrypoint, 1.0)

    mocker.patch("vllm_omni.diffusion.cache.cachedit.model_specific.enable_cache_for_dit", side_effect=ValueError)
    backend = CacheDiTBackend()
    backend.enable(pipeline)
    request.addfinalizer(lambda: backend.disable(pipeline))
    _run_request(pipeline, entrypoint, 5.0)
    assert pipeline.transformer._k6_step_cache.kind == "mag"
    assert pipeline.transformer._k6_step_cache.last_cond is not None
    refresh.assert_not_called()


@pytest.mark.parametrize("entrypoint", ["diffuse", "prepare_encode"])
@pytest.mark.parametrize("missing", ["cache_dit", "other_dep"])
def test_cache_dit_import_errors(monkeypatch, mocker, entrypoint, missing):
    pipeline = _make_pipeline(monkeypatch)
    error = ModuleNotFoundError(f"No module named '{missing}'", name=missing)
    import_cfg = mocker.PropertyMock(side_effect=error)

    class BrokenCacheDiT:
        set_separate_cfg = import_cfg

    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.cache.cachedit", BrokenCacheDiT())
    if missing == "cache_dit":
        _run_request(pipeline, entrypoint, 1.0)
    else:
        with pytest.raises(ModuleNotFoundError) as exc:
            _run_request(pipeline, entrypoint, 1.0)
        assert exc.value is error
    import_cfg.assert_called_once_with()
