# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audex audio-tower encoder CUDA graph protocol and graph-vs-eager contracts."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.audex.audex_omni import (
    AudexProjector,
    NemotronDenseAudexForConditionalGeneration,
    _build_qwen2_audio_encoder,
)
from vllm_omni.model_executor.models.audex.audex_omni_processing import SOUND_EMBEDDING_SIZE

pytestmark = [pytest.mark.core_model]

HIDDEN = 32
NUM_MEL_BINS = 128
NUM_FRAMES = 3000


def _tiny_audex(device: str = "cpu", dtype: torch.dtype = torch.float32) -> NemotronDenseAudexForConditionalGeneration:
    torch.manual_seed(0)
    model = NemotronDenseAudexForConditionalGeneration.__new__(NemotronDenseAudexForConditionalGeneration)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=HIDDEN)
    model.audio_tower = _build_qwen2_audio_encoder(
        dict(
            num_mel_bins=NUM_MEL_BINS,
            d_model=64,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=128,
            max_source_positions=NUM_FRAMES // 2,
        )
    )
    model.audio_projector = AudexProjector(
        audio_encoder_hidden_size=64,
        intermediate_size=96,
        text_hidden_size=HIDDEN,
    )
    return model.to(device=device, dtype=dtype).eval()


def _features(num_clips: list[int], device: str = "cpu") -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(sum(num_clips) * 31 + len(num_clips))
    features = torch.randn(sum(num_clips), NUM_MEL_BINS, NUM_FRAMES, generator=generator)
    return {
        "input_features": features.to(device),
        "audio_num_clips": torch.tensor(num_clips, dtype=torch.long, device=device),
    }


def _vllm_config(token_budgets: list[int], max_items: int, max_num_batched_tokens: int = 8192):
    multimodal_config = SimpleNamespace(
        get_limit_per_prompt=lambda modality: 0 if modality == "video" else 8,
        mm_encoder_tp_mode="weights",
    )
    return SimpleNamespace(
        compilation_config=SimpleNamespace(
            encoder_cudagraph_token_budgets=token_budgets,
            encoder_cudagraph_max_vision_items_per_batch=max_items,
            encoder_cudagraph_max_frames_per_batch=None,
            encoder_cudagraph_max_token_budget=None,
        ),
        model_config=SimpleNamespace(multimodal_config=multimodal_config, max_model_len=32768),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )


def _run_encoder_step(monkeypatch, model, manager, items: list[list[int]], device: str) -> list[torch.Tensor]:
    """Run one batched audio group through the MRv2 EncoderRunner entry."""
    import vllm.v1.worker.gpu.mm.encoder_runner as encoder_runner_module
    from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner

    flat = [n for item in items for n in item]
    batch = ("audio", len(flat), _features(flat, device))
    monkeypatch.setattr(encoder_runner_module, "group_and_batch_mm_kwargs", lambda *args, **kwargs: iter([batch]))
    runner = EncoderRunner(
        model=model,
        max_num_tokens=8,
        hidden_size=HIDDEN,
        encoder_cache=SimpleNamespace(),
        dtype=torch.float32,
        device=torch.device(device),
        cudagraph_manager=manager,
    )
    return runner.execute_mm_encoder([("audio", None)] * len(flat))


@pytest.mark.cpu
@torch.inference_mode()
def test_runner_without_manager_stays_eager(monkeypatch):
    model = _tiny_audex()
    calls = []
    embed = model.embed_multimodal

    def spy(**kwargs):
        calls.append(kwargs["audio_num_clips"].tolist())
        return embed(**kwargs)

    model.embed_multimodal = spy
    cached = _run_encoder_step(monkeypatch, model, None, [[1, 2]], "cpu")
    assert calls == [[1, 2]]
    expected = embed(**_features([1, 2]))
    for got, want in zip(cached, expected, strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.cpu
@pytest.mark.parametrize(("cudagraph_mm_encoder", "enforce_eager"), [(False, False), (True, True)])
def test_protocol_is_detected_and_switch_off_creates_no_manager(cudagraph_mm_encoder, enforce_eager):
    from vllm.model_executor.models.interfaces import supports_encoder_cudagraph
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    model = _tiny_audex()
    assert supports_encoder_cudagraph(model)
    assert model.get_encoder_cudagraph_config().modalities == ["audio"]
    assert model.get_input_modality(_features([1])) == "audio"

    # Concrete stub: only ModelState.__init__, which decides whether to build the manager, runs.
    state_cls = type(
        "_State", (ModelState,), {name: lambda *args, **kwargs: None for name in ModelState.__abstractmethods__}
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            enforce_eager=enforce_eager, dtype=torch.float32, get_inputs_embeds_size=lambda: HIDDEN
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(cudagraph_mm_encoder=cudagraph_mm_encoder),
        observability_config=None,
    )
    state = state_cls(vllm_config, model, encoder_cache=SimpleNamespace(), device=torch.device("cpu"))
    assert not state.encoder_runner.has_cudagraph()


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("max_num_batched_tokens", "expected"),
    [(8192, (750, 7500)), (32768, (750, 22500)), (500, (750, 750))],
)
def test_budget_range_is_whole_clips(max_num_batched_tokens, expected):
    model = _tiny_audex()
    assert model.get_encoder_cudagraph_budget_range(_vllm_config([], 0, max_num_batched_tokens)) == expected


@pytest.mark.cpu
def test_item_specs_and_select_follow_clip_offsets():
    model = _tiny_audex()
    num_clips = [1, 3, 2]
    mm_kwargs = _features(num_clips)

    specs = model.get_encoder_cudagraph_item_specs(mm_kwargs)
    assert [s.output_tokens for s in specs] == [n * SOUND_EMBEDDING_SIZE for n in num_clips]

    selected = model.select_encoder_cudagraph_items(mm_kwargs, [2, 0])
    features = mm_kwargs["input_features"]
    torch.testing.assert_close(selected["input_features"], torch.cat([features[4:6], features[0:1]]))
    assert selected["audio_num_clips"].tolist() == [2, 1]

    empty = model.select_encoder_cudagraph_items(mm_kwargs, [])
    assert empty["input_features"].shape[0] == 0
    assert empty["audio_num_clips"].tolist() == []


@pytest.mark.cpu
def test_capture_capacity_counts_clips_not_items():
    model = _tiny_audex()
    capture = model.prepare_encoder_cudagraph_capture_inputs(
        3 * SOUND_EMBEDDING_SIZE,
        max_batch_size=1,
        max_frames_per_batch=0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert capture.values["input_features"].shape == (3, NUM_MEL_BINS, NUM_FRAMES)


@pytest.mark.cpu
@torch.inference_mode()
def test_static_forward_matches_embed_multimodal():
    model = _tiny_audex()
    mm_kwargs = _features([2, 1])
    expected = torch.cat(model.embed_multimodal(**mm_kwargs))
    torch.testing.assert_close(model.encoder_eager_forward(mm_kwargs), expected)
    torch.testing.assert_close(
        model.encoder_cudagraph_forward({"input_features": mm_kwargs["input_features"]}), expected
    )


@pytest.mark.cpu
@pytest.mark.parametrize("runtime_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_audio_tower_and_projector_follow_runtime_dtype(monkeypatch, runtime_dtype):
    from contextlib import nullcontext

    import vllm_omni.model_executor.models.audex.audex_omni as audex_omni_module

    checkpoint_lm = nn.Module()
    checkpoint_lm.config = SimpleNamespace(dtype=torch.float32)
    checkpoint_lm.make_empty_intermediate_tensors = None
    monkeypatch.setattr(audex_omni_module, "init_vllm_registered_model", lambda **kwargs: checkpoint_lm)
    cls = NemotronDenseAudexForConditionalGeneration
    monkeypatch.setattr(cls, "_mark_language_model", lambda self, vllm_config: nullcontext())
    monkeypatch.setattr(cls, "_mark_tower_model", lambda self, vllm_config, modalities: nullcontext())

    hf_config = SimpleNamespace(
        dtype=torch.float32,
        hidden_size=HIDDEN,
        audio_config=dict(
            num_mel_bins=NUM_MEL_BINS,
            d_model=64,
            encoder_layers=1,
            encoder_attention_heads=4,
            encoder_ffn_dim=128,
            max_source_positions=NUM_FRAMES // 2,
        ),
        audio_encoder_hidden_size=64,
        audio_projector_intermediate_size=96,
        audio_projector_activation="relu2",
        audio_projector_norm_eps=1e-5,
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config, dtype=runtime_dtype))

    model = cls(vllm_config=vllm_config)

    assert model.llm_dtype == runtime_dtype
    for module in (model.audio_tower, model.audio_projector):
        assert {p.dtype for p in module.parameters()} == {runtime_dtype}


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_graph_replay_matches_eager_and_falls_back_out_of_range():
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    device = "cuda"
    model = _tiny_audex(device)
    budgets = [SOUND_EMBEDDING_SIZE, 2 * SOUND_EMBEDDING_SIZE, 4 * SOUND_EMBEDDING_SIZE]
    manager = EncoderCudaGraphManager(
        vllm_config=_vllm_config(budgets, max_items=3),
        device=torch.device(device),
        dtype=torch.float32,
        model=model,
    )
    manager.capture(graph_pool=torch.cuda.graph_pool_handle())
    assert manager.get_num_graphs_to_capture() == len(budgets)

    cases = [
        ([3], 1, 0),  # one item padded up to the 4-clip budget
        ([1, 2], 2, 0),  # two items merged into one replay
        ([1, 1, 1], 3, 0),  # three items merged into one 4-clip replay
        ([1], 1, 0),  # smaller replay after a larger one: no stale clips leak
        ([5], 0, 1),  # beyond the largest budget: eager fallback
        ([1, 1, 1, 1], 0, 4),  # more items than max_items: whole batch eager
    ]
    for num_clips, hits, misses in cases:
        mm_kwargs = _features(num_clips, device)
        expected = model.embed_multimodal(**mm_kwargs)
        hits_before, misses_before = manager.graph_hits, manager.graph_misses

        actual = manager.execute(mm_kwargs)

        assert manager.graph_hits - hits_before == hits, num_clips
        assert manager.graph_misses - misses_before == misses, num_clips
        assert len(actual) == len(expected)
        for got, want, n in zip(actual, expected, num_clips, strict=True):
            assert got.shape == (n * SOUND_EMBEDDING_SIZE, HIDDEN)
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_runner_entry_replays_graph_and_falls_back_eager(monkeypatch):
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    device = "cuda"
    model = _tiny_audex(device)
    budgets = [SOUND_EMBEDDING_SIZE, 2 * SOUND_EMBEDDING_SIZE]
    manager = EncoderCudaGraphManager(
        vllm_config=_vllm_config(budgets, max_items=2),
        device=torch.device(device),
        dtype=torch.float32,
        model=model,
    )
    manager.capture(graph_pool=torch.cuda.graph_pool_handle())

    for items, hits, misses in [([[1], [1]], 2, 0), ([[3]], 0, 1)]:
        flat = [n for item in items for n in item]
        expected = model.embed_multimodal(**_features(flat, device))
        hits_before, misses_before = manager.graph_hits, manager.graph_misses

        cached = _run_encoder_step(monkeypatch, model, manager, items, device)

        assert (manager.graph_hits - hits_before, manager.graph_misses - misses_before) == (hits, misses)
        for got, want in zip(cached, expected, strict=True):
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
