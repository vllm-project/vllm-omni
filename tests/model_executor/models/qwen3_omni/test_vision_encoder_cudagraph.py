# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for Qwen3-Omni stage routing and encoder graph buffers."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
from vllm.config import get_current_vllm_config
from vllm.model_executor.models.interfaces import supports_encoder_cudagraph
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph import BudgetGraphMetadata, EncoderCudaGraphManager

import vllm_omni.model_executor.models.qwen3_omni.qwen3_omni as outer_module
import vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker as thinker_module
import vllm_omni.model_executor.models.qwen3_omni.vision_encoder_cudagraph as graph_module
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3Omni_VisionTransformer,
    Qwen3OmniMoeThinkerForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _first_pipeline_rank(monkeypatch):
    monkeypatch.setattr(graph_module, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True))


class _PatchEmbed(nn.Module):
    patch_size = 2
    temporal_patch_size = 1

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.proj.in_channels = 1
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(4))

    def forward(self, pixels):
        return self.proj(pixels)


class _Block(nn.Module):
    def forward(self, x, *, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen, sequence_lengths):
        return x + rotary_pos_emb_cos[:, None, :] + rotary_pos_emb_sin[:, None, :]


class _Merger(nn.Module):
    def forward(self, x):
        return x.reshape(-1, 4, 4).sum(dim=1)


def _vision():
    model = object.__new__(Qwen3Omni_VisionTransformer)
    nn.Module.__init__(model)
    model.hidden_size = 4
    model.spatial_merge_size = 2
    model.tp_size = 1
    model.attn_backend = AttentionBackendEnum.FLASH_ATTN
    model.apply_vit_abs_pos_embed = True
    model.deepstack_visual_indexes = [0, 1]
    model.patch_embed = _PatchEmbed()
    model.blocks = nn.ModuleList([_Block(), _Block()])
    model.merger = _Merger()
    model.merger_list = nn.ModuleList([_Merger(), _Merger()])

    def positions(grid):
        return torch.cat([torch.arange(int(t * h * w)).float().unsqueeze(1).expand(-1, 4) + int(w) for t, h, w in grid])

    model.fast_pos_embed_interpolate = positions
    model.rot_pos_emb = lambda grid: (positions(grid) / 10, positions(grid) / 20)
    return model


def _config(stage="thinker", *, embeds=False):
    mm = SimpleNamespace(
        enable_mm_embeds=embeds,
        get_limit_per_prompt=lambda modality: 4,
        mm_encoder_tp_mode="weights",
        mm_encoder_attn_dtype=None,
    )
    hf = Qwen3OmniMoeConfig(tts_bos_token_id=1, tts_eos_token_id=2, tts_pad_token_id=3)
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf, multimodal_config=mm, model_stage=stage, max_model_len=32, use_v2_model_runner=False
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
        compilation_config=SimpleNamespace(
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=[2, 4],
            encoder_cudagraph_max_vision_items_per_batch=2,
            encoder_cudagraph_max_frames_per_batch=None,
            encoder_cudagraph_max_token_budget=5120,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        device_config=SimpleNamespace(device="cpu"),
        speculative_config=None,
    )
    cfg.with_hf_config = lambda *args, **kwargs: cfg
    return cfg


def _thinker(cfg=None):
    model = object.__new__(Qwen3OmniMoeThinkerForConditionalGeneration)
    nn.Module.__init__(model)
    model.visual = _vision()
    model.vllm_config = cfg or _config()
    model.multimodal_config = model.vllm_config.model_config.multimodal_config
    model.visual_dim = 4
    model.multiscale_dim = 8
    model.make_empty_intermediate_tensors = lambda **kwargs: None
    # The thinker wrapper reads the first pipeline layer to size captures.
    model.language_model = SimpleNamespace(model=SimpleNamespace(start_layer=0))
    model._enable_image_encoder_cudagraph()
    return model


def _combined(monkeypatch, stage, *, embeds=False):
    cfg = _config(stage, embeds=embeds)
    thinker = _thinker(cfg)
    monkeypatch.setattr(outer_module, "init_vllm_registered_model", lambda **kwargs: thinker)
    monkeypatch.setattr(
        outer_module, "current_omni_platform", SimpleNamespace(supports_talker_mtp_graph_capture=lambda: False)
    )
    cls = outer_module.Qwen3OmniMoeForConditionalGeneration
    monkeypatch.setattr(cls, "_init_special_tokens_embeddings", lambda self: None)
    monkeypatch.setattr(cls, "_get_talker_suppressed_tokens", lambda self: [])
    return cls(vllm_config=cfg), cfg


def test_thinker_construction_enables_the_image_graph(monkeypatch):
    cfg = _config()
    cfg.quant_config = None
    thinker_config = cfg.model_config.hf_config.thinker_config
    thinker_config.architectures = ["Qwen3OmniMoeThinkerForConditionalGeneration"]
    thinker_config.vision_config.deepstack_visual_indexes = [0, 1]
    thinker_config.vision_config.out_hidden_size = 4
    thinker_config.text_config.rms_norm_eps = 1e-6
    thinker_config.text_config.hidden_size = 4
    language_model = nn.Module()
    language_model.make_empty_intermediate_tensors = None
    monkeypatch.setattr(thinker_module, "Qwen3OmniMoeAudioEncoder", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(thinker_module, "Qwen3Omni_VisionTransformer", lambda **kwargs: _vision())
    monkeypatch.setattr(thinker_module, "Qwen3MoeLLMForCausalLM", lambda **kwargs: language_model)
    cls = Qwen3OmniMoeThinkerForConditionalGeneration
    monkeypatch.setattr(cls, "_mark_tower_model", lambda self, *args: nullcontext())
    monkeypatch.setattr(cls, "_mark_language_model", lambda self, *args: nullcontext())
    assert supports_encoder_cudagraph(cls(vllm_config=cfg))


@pytest.mark.parametrize("change", ["no_image_limit", "sdpa_backend", "fp8_attention", "later_pipeline_rank", None])
def test_image_graph_gate(monkeypatch, change):
    model = _thinker()
    del model.supports_encoder_cudagraph
    mm = model.multimodal_config
    if change == "no_image_limit":
        mm.get_limit_per_prompt = lambda modality: 0 if modality == "image" else 4
    elif change == "sdpa_backend":
        model.visual.attn_backend = AttentionBackendEnum.TORCH_SDPA
    elif change == "fp8_attention":
        mm.mm_encoder_attn_dtype = "fp8"
    elif change == "later_pipeline_rank":
        monkeypatch.setattr(graph_module, "get_pp_group", lambda: SimpleNamespace(is_first_rank=False))
    model._enable_image_encoder_cudagraph()
    assert supports_encoder_cudagraph(model) is (change is None)


def _images(grids, offset=0):
    patches = sum(t * h * w for t, h, w in grids)
    return {
        "image_grid_thw": torch.tensor(grids),
        "pixel_values": torch.arange(patches * 4).float().reshape(patches, 4) + offset,
    }


def _cpu_manager(model):
    manager = EncoderCudaGraphManager(model.vllm_config, torch.device("cpu"), torch.float32, model)
    # Replace only CUDA launch/capture; keep production packing, selectors,
    # metadata copy, output slicing and ownership behavior.
    for budget in manager.token_budgets:
        values = model.prepare_encoder_cudagraph_capture_inputs(
            budget, manager.max_batch_size, manager.max_frames_per_batch, torch.device("cpu"), torch.float32
        ).values
        output = torch.empty_like(model.encoder_cudagraph_forward(values))

        def replay(values=values, output=output):
            output.copy_(model.encoder_cudagraph_forward(values))

        manager.budget_graphs.setdefault("default", {})[budget] = BudgetGraphMetadata(
            token_budget=budget,
            max_batch_size=manager.max_batch_size,
            max_frames_per_batch=manager.max_frames_per_batch,
            graph=SimpleNamespace(replay=replay),
            input_buffers=values,
            output_buffer=output,
        )
    return manager


def test_manager_preserves_item_order_deepstack_and_previous_outputs():
    model = _thinker()
    manager = _cpu_manager(model)
    inputs = _images([[1, 2, 4], [1, 2, 2]])  # 2/1-token images in one replay
    expected = model.encoder_eager_forward(inputs).split([2, 1])
    outputs = manager.execute(inputs)
    assert manager.graph_hits == 2
    assert [output.shape for output in outputs] == [(2, 12), (1, 12)]
    for output, reference in zip(outputs, expected):
        torch.testing.assert_close(output, reference)
        # The two captured intermediate levels must remain in their own slots.
        assert not torch.equal(output[:, 4:8], output[:, 8:12])
    saved = [output.clone() for output in outputs]
    changed = _images([[1, 4, 2], [1, 2, 4]], offset=1000)
    actual = manager.execute(changed)
    for output, reference in zip(actual, model.encoder_eager_forward(changed).split([2, 2])):
        torch.testing.assert_close(output, reference)
    for output, reference in zip(outputs, saved):
        torch.testing.assert_close(output, reference)


def test_empty_shard_is_valid():
    model = _thinker()
    manager = _cpu_manager(model)
    inputs = _images([[1, 2, 10]])
    empty = model.select_encoder_cudagraph_items(inputs, [])
    assert empty["pixel_values"].shape == (0, 4)
    assert manager.execute(empty) == []


def test_budget_range_follows_scheduler_and_model_limits():
    model = _thinker()
    cfg = _config()
    assert model.get_encoder_cudagraph_budget_range(cfg) == (32, 32)
    cfg.scheduler_config.max_num_batched_tokens = 128
    cfg.model_config.max_model_len = 4096
    assert model.get_encoder_cudagraph_budget_range(cfg) == (64, 128)
    # The shipped deploy's 32768-token batch stops at the replay-profitable cap.
    cfg.scheduler_config.max_num_batched_tokens = 32768
    cfg.model_config.max_model_len = 65536
    assert model.get_encoder_cudagraph_budget_range(cfg) == (64, 256)


@pytest.mark.parametrize("grid", [[2, 2, 2], [1, 3, 2], [1, 2, 0]])
def test_multi_frame_or_unmergeable_image_grid_is_rejected(grid):
    with pytest.raises(ValueError, match="Invalid Qwen3-Omni image grid"):
        _thinker().get_encoder_cudagraph_item_specs(_images([grid]))


def test_capture_has_full_budget_and_replay_keeps_scalar_bound():
    model = _thinker()
    values = model.prepare_encoder_cudagraph_capture_inputs(3, 2, 0, torch.device("cpu"), torch.float32).values
    assert values["pixel_values"].shape == (12, 4)  # non-divisible budget/max-items
    replay = model.prepare_encoder_cudagraph_replay_buffers(_images([[1, 2, 2]]), 2, 0)
    assert "max_seqlen" not in replay.values
    assert values["max_seqlen"].item() == 12
    model.get_encoder_cudagraph_config().padding_logics["cu_seqlens"](values["cu_seqlens"], replay.values["cu_seqlens"])
    assert values["cu_seqlens"].tolist() == [0, 4, 4]


def test_graph_entry_preserves_vision_module_hooks():
    model = _thinker()
    values = model.prepare_encoder_cudagraph_capture_inputs(2, 2, 0, torch.device("cpu"), torch.float32).values
    calls = []
    hook = model.visual.register_forward_pre_hook(lambda module, args: calls.append(args[0]))
    try:
        model.encoder_cudagraph_forward(values)
    finally:
        hook.remove()
    assert len(calls) == 1 and calls[0] is values["pixel_values"]


def test_eager_vision_chunks_follow_frame_boundaries():
    """A 60x22x40 video is 52800 patches; chunks stay on frame edges and cover it."""
    grid = torch.tensor([[60, 22, 40]], dtype=torch.int32)
    chunks = Qwen3Omni_VisionTransformer._eager_vision_chunks(grid, max_tokens=8192)
    frame = 22 * 40
    assert all(count % frame == 0 for _, count, _, _, _ in chunks)
    assert sum(count for _, count, _, _, _ in chunks) == 60 * frame
    assert all(count <= 8192 or frames == 1 for _, count, frames, _, _ in chunks)
    assert chunks[0][0] == 0
    assert [offset for offset, _, _, _, _ in chunks] == list(
        torch.cumsum(torch.tensor([0, *[count for _, count, _, _, _ in chunks[:-1]]]), dim=0).tolist()
    )


class _FrameMixingBlock(nn.Module):
    """Mixes rows only inside each ``cu_seqlens`` span, as frame attention does."""

    def forward(self, x, *, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen, sequence_lengths):
        bounds = cu_seqlens.tolist()
        mixed = torch.empty_like(x)
        for start, end in zip(bounds[:-1], bounds[1:]):
            span = x[start:end]
            mixed[start:end] = span + span.mean(dim=0, keepdim=True)
        return mixed + rotary_pos_emb_cos[:, None, :] + rotary_pos_emb_sin[:, None, :]


class _Rotary:
    def get_cos_sin(self, size):
        angles = torch.arange(int(size)).float()[:, None] * torch.tensor([1.0, 0.5])
        return angles.cos(), angles.sin()


@pytest.mark.parametrize(
    "budget, grids, expected_rows, fallback_rows",
    [
        (24, [[1, 2, 4], [1, 6, 2]], [20], [20]),
        (20, [[1, 2, 4], [1, 6, 2]], [20], [20]),
        (19, [[1, 2, 4], [1, 6, 2]], [8, 12], [12, 8]),
        # The 24-patch image must run alone, then packing resumes.
        (20, [[1, 2, 4], [1, 6, 2], [1, 2, 2], [1, 4, 6], [1, 4, 2], [1, 2, 4]], [20, 4, 24, 16], [24, 20, 20]),
        (8192, [[1, 14, 14]] * 57, [8036, 3136], [8036, 3136]),
    ],
)
def test_eager_image_batch_respects_patch_budget(monkeypatch, budget, grids, expected_rows, fallback_rows):
    model = _thinker()
    manager = _cpu_manager(model)
    model.vllm_config = get_current_vllm_config()
    model.visual.blocks = nn.ModuleList([_FrameMixingBlock(), _FrameMixingBlock()])
    monkeypatch.setattr(thinker_module, "_MAX_EAGER_VISION_TOKENS", budget)
    inputs = _images(grids)
    pixels, grid = inputs["pixel_values"], inputs["image_grid_thw"]
    parts = pixels.split(grid.prod(dim=-1).tolist())
    reference = [model.visual(part, row[None]) for part, row in zip(parts, grid, strict=True)]
    rows = []
    model.visual.patch_embed.register_forward_pre_hook(lambda _, args: rows.append(args[0].shape[0]))

    outputs = model.embed_multimodal(**inputs)
    assert rows == expected_rows
    for actual, expected in zip(outputs, reference, strict=True):
        torch.testing.assert_close(actual, expected)

    # The manager sorts by descending token count before the eager fallback.
    rows.clear()
    outputs = manager.execute(inputs)
    assert manager.graph_misses == len(grids)
    assert rows == fallback_rows
    for actual, expected in zip(outputs, reference, strict=True):
        torch.testing.assert_close(actual, expected)


def test_eager_single_frame_videos_stay_separate():
    model = _thinker()
    model.vllm_config = get_current_vllm_config()
    inputs = _images([[1, 2, 4], [1, 6, 2]])
    rows = []
    model.visual.patch_embed.register_forward_pre_hook(lambda _, args: rows.append(args[0].shape[0]))
    model.embed_multimodal(pixel_values_videos=inputs["pixel_values"], video_grid_thw=inputs["image_grid_thw"])
    assert rows == [8, 12]


def test_chunked_eager_video_matches_one_forward(monkeypatch):
    """The real positional helpers repeat per frame, so time chunks reproduce one pass."""
    model = _vision()
    del model.fast_pos_embed_interpolate
    del model.rot_pos_emb
    torch.manual_seed(0)
    model.num_grid_per_side = 4
    model.pos_embed = nn.Embedding(16, 4)
    model.rotary_pos_emb = _Rotary()
    model.blocks = nn.ModuleList([_FrameMixingBlock(), _FrameMixingBlock()])
    grid = torch.tensor([[5, 4, 4], [3, 4, 6]], dtype=torch.int32)
    x = torch.randn(5 * 16 + 3 * 24, 4)
    monkeypatch.setattr(thinker_module, "_MAX_EAGER_VISION_TOKENS", 48)

    assert len(Qwen3Omni_VisionTransformer._eager_vision_chunks(grid, 48)) > len(grid)
    with torch.no_grad():
        chunked = model(x, grid)
        whole = model.forward_with_encoder_metadata(x, model.prepare_encoder_metadata(grid))
    torch.testing.assert_close(chunked, whole)


@pytest.mark.parametrize("method", ["eagle3", "extract_hidden_states"])
def test_thinker_rejects_unsupported_aux_method_before_loading(monkeypatch, method):
    cfg = _config()
    cfg.speculative_config = SimpleNamespace(method=method)
    monkeypatch.setattr(outer_module, "init_vllm_registered_model", lambda **kwargs: pytest.fail("loaded model"))
    with pytest.raises(ValueError, match="only supports DFlash"):
        outer_module.Qwen3OmniMoeForConditionalGeneration(vllm_config=cfg)


@pytest.mark.parametrize("dflash_config", [None, {}, {"target_layer_ids": []}])
def test_thinker_rejects_missing_dflash_layers_before_loading(monkeypatch, dflash_config):
    cfg = _config()
    cfg.speculative_config = SimpleNamespace(
        method="dflash",
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(dflash_config=dflash_config)),
    )
    monkeypatch.setattr(outer_module, "init_vllm_registered_model", lambda **kwargs: pytest.fail("loaded model"))
    with pytest.raises(ValueError, match="requires non-empty dflash_config.target_layer_ids"):
        outer_module.Qwen3OmniMoeForConditionalGeneration(vllm_config=cfg)


def test_thinker_rejects_dflash_pipeline_parallel_before_loading(monkeypatch):
    cfg = _config()
    cfg.parallel_config.pipeline_parallel_size = 2
    cfg.speculative_config = SimpleNamespace(
        method="dflash",
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(dflash_config={"target_layer_ids": [3, 31]})),
    )
    monkeypatch.setattr(outer_module, "init_vllm_registered_model", lambda **kwargs: pytest.fail("loaded model"))
    with pytest.raises(ValueError, match="DFlash requires pipeline_parallel_size=1"):
        outer_module.Qwen3OmniMoeForConditionalGeneration(vllm_config=cfg)


@pytest.mark.parametrize("method, tp, pp", [("dflash", 2, 1), ("ngram", 1, 2)])
def test_thinker_supported_speculation_reaches_model_loading(monkeypatch, method, tp, pp):
    cfg = _config()
    cfg.parallel_config.tensor_parallel_size = tp
    cfg.parallel_config.pipeline_parallel_size = pp
    cfg.speculative_config = SimpleNamespace(
        method=method,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(dflash_config={"target_layer_ids": [1, 3]})),
    )

    def load_model(**kwargs):
        raise RuntimeError("reached weight loading")

    monkeypatch.setattr(outer_module, "init_vllm_registered_model", load_model)
    with pytest.raises(RuntimeError, match="reached weight loading"):
        outer_module.Qwen3OmniMoeForConditionalGeneration(vllm_config=cfg)


@pytest.mark.parametrize("use_v2", [False, True])
@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_thinker_duplex_dflash_admission(monkeypatch, use_v2, async_chunk, async_scheduling):
    cfg = _config()
    cfg.model_config.session_mode = "duplex"
    cfg.model_config.use_v2_model_runner = use_v2
    cfg.model_config.async_chunk = async_chunk
    cfg.speculative_config = SimpleNamespace(
        method="dflash",
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(dflash_config={"target_layer_ids": [1, 3]})),
    )
    cfg.scheduler_config.async_scheduling = async_scheduling

    def load_model(**kwargs):
        raise RuntimeError("reached weight loading")

    monkeypatch.setattr(outer_module, "init_vllm_registered_model", load_model)
    if use_v2 and async_chunk and not async_scheduling:
        with pytest.raises(RuntimeError, match="reached weight loading"):
            outer_module.Qwen3OmniMoeForConditionalGeneration(vllm_config=cfg)
        return
    with pytest.raises(ValueError, match="DFlash.*duplex"):
        outer_module.Qwen3OmniMoeForConditionalGeneration(vllm_config=cfg)


def test_thinker_duplex_without_dflash_reaches_model_loading(monkeypatch):
    cfg = _config()
    cfg.model_config.session_mode = "duplex"
    cfg.speculative_config = None

    def load_model(**kwargs):
        raise RuntimeError("reached weight loading")

    monkeypatch.setattr(outer_module, "init_vllm_registered_model", load_model)
    with pytest.raises(RuntimeError, match="reached weight loading"):
        outer_module.Qwen3OmniMoeForConditionalGeneration(vllm_config=cfg)


def _spec(method):
    return SimpleNamespace(
        method=method,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(dflash_config={"target_layer_ids": [1, 3]})),
    )


@pytest.mark.parametrize("method", ["ngram", "draft_model", "mtp", "suffix"])
def test_thinker_rejects_unsupported_async_chunk_speculation_before_loading(monkeypatch, method):
    cfg = _config()
    cfg.model_config.async_chunk = True
    cfg.speculative_config = _spec(method)
    monkeypatch.setattr(outer_module, "init_vllm_registered_model", lambda **kwargs: pytest.fail("loaded model"))
    with pytest.raises(ValueError, match="async_chunk speech supports only DFlash and ngram_gpu"):
        outer_module.Qwen3OmniMoeForConditionalGeneration(vllm_config=cfg)


def test_thinker_rejects_duplex_ngram_gpu_async_chunk_before_loading(monkeypatch):
    cfg = _config()
    cfg.model_config.async_chunk = True
    cfg.model_config.session_mode = "duplex"
    cfg.speculative_config = _spec("ngram_gpu")
    monkeypatch.setattr(outer_module, "init_vllm_registered_model", lambda **kwargs: pytest.fail("loaded model"))
    with pytest.raises(ValueError, match="ngram_gpu.*duplex"):
        outer_module.Qwen3OmniMoeForConditionalGeneration(vllm_config=cfg)


@pytest.mark.parametrize(
    "method, async_chunk, session_mode",
    [
        ("dflash", True, "turn"),
        ("ngram_gpu", True, "turn"),
        ("ngram_gpu", False, "duplex"),
        ("ngram", False, "turn"),
        ("draft_model", False, "turn"),
    ],
)
def test_thinker_supported_async_chunk_speculation_reaches_model_loading(
    monkeypatch, method, async_chunk, session_mode
):
    cfg = _config()
    cfg.model_config.async_chunk = async_chunk
    cfg.model_config.session_mode = session_mode
    cfg.speculative_config = _spec(method)

    def load_model(**kwargs):
        raise RuntimeError("reached weight loading")

    monkeypatch.setattr(outer_module, "init_vllm_registered_model", load_model)
    with pytest.raises(RuntimeError, match="reached weight loading"):
        outer_module.Qwen3OmniMoeForConditionalGeneration(vllm_config=cfg)
