# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Captured Qwen3-Omni audio encoder graphs replay the eager tower on CUDA."""

import socket
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "L4"}),
]

DTYPE = torch.bfloat16
MEL = 32
# 100-frame chunks of 13 tokens; n_window_infer=400 gives 52-token attention windows,
# which also cap the audio budgets.
BUDGETS = [13, 52]


def _tol(reference):
    return {"rtol": 1.6e-2, "atol": 1.6e-2 * reference.abs().max().item()}


def _audio_config():
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig

    return Qwen3OmniMoeAudioEncoderConfig(
        num_mel_bins=MEL,
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=128,
        d_model=64,
        output_dim=48,
        downsample_hidden_size=16,
        n_window=50,
        n_window_infer=400,
        conv_chunksize=500,
        max_source_positions=1500,
    )


def _engine_config():
    mm = SimpleNamespace(
        enable_mm_embeds=False,
        get_limit_per_prompt=lambda modality: 4,
        mm_encoder_tp_mode="weights",
        mm_encoder_attn_dtype=None,
        is_multimodal_pruning_enabled=lambda: False,
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            multimodal_config=mm,
            max_model_len=256,
            use_v2_model_runner=True,
            enforce_eager=False,
            dtype=DTYPE,
            get_inputs_embeds_size=lambda: 48,
            enable_prompt_embeds=False,
            uses_mrope=False,
            supports_multimodal_inputs=True,
            is_mm_prefix_lm=False,
            model_stage="thinker",
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=256),
        compilation_config=SimpleNamespace(
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=BUDGETS,
            encoder_cudagraph_max_vision_items_per_batch=2,
            encoder_cudagraph_max_frames_per_batch=None,
            encoder_cudagraph_max_token_budget=5120,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        observability_config=None,
        speculative_config=None,
    )
    cfg.with_hf_config = lambda *args, **kwargs: cfg
    return cfg


@pytest.fixture(scope="module")
def _parallel_state():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state

    if parallel_state.model_parallel_is_initialized():
        yield
        return
    previous_device = torch.accelerator.current_device_index()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.accelerator.set_device_index(0)
    parallel_state.init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="nccl"
    )
    with set_current_vllm_config(VllmConfig()):
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
    try:
        yield
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()
        torch.accelerator.set_device_index(previous_device)


@pytest.fixture(scope="module", params=[AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TRITON_ATTN])
def encoder(request, _parallel_state):
    import vllm.model_executor.models.vision as vision_module
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.multimodal import MultiModalConfig
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeAudioEncoder,
        Qwen3OmniMoeThinkerForConditionalGeneration,
    )

    override = MultiModalConfig(mm_encoder_attn_backend=request.param)
    with (
        pytest.MonkeyPatch.context() as patch,
        set_current_vllm_config(VllmConfig()),
        set_default_torch_dtype(DTYPE),
        torch.device("cuda"),
    ):
        patch.setattr(vision_module, "get_multimodal_config", lambda: override)
        tower = Qwen3OmniMoeAudioEncoder(_audio_config())
    assert tower.attn_backend == request.param
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, param in tower.named_parameters():
            if "norm" in name or "ln_post" in name:
                param.fill_(1.0 if name.endswith("weight") else 0.0)
            elif param.dim() > 1:
                fan_in = param[0].numel()
                param.copy_(torch.randn(param.shape, generator=generator) / fan_in**0.5)
            else:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.02)
    model = object.__new__(Qwen3OmniMoeThinkerForConditionalGeneration)
    nn.Module.__init__(model)
    model.audio_tower = tower
    model.vllm_config = _engine_config()
    model.multimodal_config = model.vllm_config.model_config.multimodal_config
    model._enable_audio_encoder_cudagraph(model.vllm_config)
    return model


def _audio(lengths, seed):
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(MEL, sum(lengths), generator=generator)
    # The processor keeps audio_feature_lengths on the CPU; features reach the GPU.
    return {
        "input_audio_features": features.to("cuda", DTYPE),
        "audio_feature_lengths": torch.tensor(lengths),
        "feature_attention_mask": [torch.ones(n, device="cuda") for n in lengths],
    }


def _eager(model, inputs):
    from vllm.config import VllmConfig

    # The thinker's own audio path, which the runner calls without graphs.
    engine_config, model.vllm_config = model.vllm_config, VllmConfig()
    try:
        with torch.inference_mode():
            return list(model.embed_multimodal(**inputs))
    finally:
        model.vllm_config = engine_config


def _forward(model, features, metadata):
    with torch.inference_mode():
        return model.audio_tower.forward_with_encoder_metadata(features, metadata)


def test_tolerance_detects_wrong_encoder_metadata(encoder):
    tower = encoder.audio_tower
    inputs = _audio([250, 150], seed=1)
    right = torch.cat(_eager(encoder, inputs))
    metadata = tower.prepare_encoder_metadata([250, 150])
    shifted = dict(metadata, valid_index=metadata["valid_index"].roll(1))
    total = int(metadata["cu_seqlens"][-1])
    merged = dict(metadata, cu_seqlens=metadata["cu_seqlens"][[0, -1]], max_seqlen=torch.tensor(total))
    for wrong in (shifted, merged):
        actual = _forward(encoder, inputs["input_audio_features"], wrong)
        assert not torch.allclose(actual, right, **_tol(right))


def test_replay_metadata_does_not_read_the_device(encoder):
    # Replay buffers are built from host lengths every step; a device read
    # here would stall the CPU behind the queued GPU work.
    inputs = _audio([250, 150], seed=0)
    torch.accelerator.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        encoder.audio_tower.prepare_encoder_metadata([250, 150])
        encoder.get_encoder_cudagraph_item_specs(inputs)
        encoder.prepare_encoder_cudagraph_replay_buffers(inputs, 2, 0, "audio")
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_captured_graphs_match_eager_and_keep_previous_outputs(monkeypatch, encoder):
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
    from vllm.model_executor.models.interfaces import supports_encoder_cudagraph
    from vllm.model_executor.models.qwen2_5_omni_thinker import (
        create_qwen2_5_omni_thinker_field_factory,
    )
    from vllm.model_executor.models.qwen3_omni_moe_thinker import _get_feat_extract_output_lengths
    from vllm.multimodal.inputs import (
        MultiModalFeatureSpec,
        MultiModalKwargsItems,
        PlaceholderRange,
    )
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    import vllm_omni.model_executor.models.qwen3_omni.qwen3_omni as outer_module
    from vllm_omni.worker.encoder_cudagraph import SingleReplayEncoderCudaGraphManager
    from vllm_omni.worker_v2.model_states import init_omni_model_state
    from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState

    assert supports_encoder_cudagraph(encoder)
    cfg = _engine_config()
    assert not hasattr(cfg, "use_v2_model_runner")
    assert cfg.model_config.use_v2_model_runner is True
    cfg.model_config.hf_config = Qwen3OmniMoeConfig(tts_bos_token_id=1, tts_eos_token_id=2, tts_pad_token_id=3)

    monkeypatch.setattr(encoder, "make_empty_intermediate_tensors", lambda **kwargs: None, raising=False)
    monkeypatch.setattr(encoder, "language_model", SimpleNamespace(model=SimpleNamespace(start_layer=0)), raising=False)
    monkeypatch.setattr(outer_module, "init_vllm_registered_model", lambda **kwargs: encoder)
    monkeypatch.setattr(
        outer_module,
        "current_omni_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_npu=lambda: False,
            supports_talker_mtp_graph_capture=lambda: False,
        ),
    )
    cls = outer_module.Qwen3OmniMoeForConditionalGeneration
    monkeypatch.setattr(cls, "_init_special_tokens_embeddings", lambda self: None)
    monkeypatch.setattr(cls, "_get_talker_suppressed_tokens", lambda self: [])
    stage_model = cls(vllm_config=cfg)

    state = init_omni_model_state(cfg, stage_model, EncoderCache(), torch.device("cuda"))
    assert type(state) is OmniModelState
    manager = state.encoder_runner.cudagraph_manager
    assert type(manager) is SingleReplayEncoderCudaGraphManager
    # Explicit budgets set the audio budgets (whole 13-token chunks).
    assert manager.path_token_budgets == {"audio": [13, 52]}

    try:
        state.encoder_runner.capture()
        eager_batches: list[list[int]] = []
        real_embed_multimodal = stage_model.embed_multimodal

        def spy_embed_multimodal(**kwargs):
            eager_batches.append(kwargs["audio_feature_lengths"].tolist())
            return real_embed_multimodal(**kwargs)

        stage_model.embed_multimodal = spy_embed_multimodal
        field_factory = create_qwen2_5_omni_thinker_field_factory(spatial_merge_size=2)

        def encode_request(req_id: str, lengths: list[int], seed: int) -> list[torch.Tensor]:
            generator = torch.Generator().manual_seed(seed)
            raw = {
                "input_audio_features": torch.randn(MEL, sum(lengths), generator=generator).to(DTYPE),
                "audio_feature_lengths": torch.tensor(lengths),
                "feature_attention_mask": [torch.ones(n, dtype=torch.int32) for n in lengths],
            }
            items = MultiModalKwargsItems.from_hf_inputs(BatchFeature(raw), field_factory(raw))["audio"]
            specs = [
                MultiModalFeatureSpec(
                    data=item,
                    modality="audio",
                    identifier=f"{req_id}:{i}",
                    mm_position=PlaceholderRange(offset=0, length=int(_get_feat_extract_output_lengths(length))),
                )
                for i, (item, length) in enumerate(zip(items, lengths))
            ]
            state.encoder_cache.add_request(req_id, specs)
            state.execute_mm_encoder({req_id: list(range(len(lengths)))})
            return [state.encoder_cache.encoder_outputs[f"{req_id}:{i}"] for i in range(len(lengths))]

        # One full chunk filling the smallest budget; a tail chunk padded to a
        # larger budget; two clips in ascending order in one replay; four chunks filling a budget.
        cases = [[100], [250], [80, 250], [400]]
        exact = {0, 3}
        retained: list[tuple[torch.Tensor, torch.Tensor]] = []
        for seed, lengths in enumerate(cases):
            actual = encode_request(f"graph-{seed}", lengths, seed=seed)
            expected = _eager(encoder, _audio(lengths, seed=seed))
            assert [tuple(x.shape) for x in actual] == [tuple(x.shape) for x in expected]
            for output, reference in zip(actual, expected):
                # Whole chunks that exactly fill a budget give the eager result bit for bit.
                tol = {"rtol": 0, "atol": 0} if seed in exact else _tol(reference)
                torch.testing.assert_close(output, reference, **tol)
                retained.append((output, output.clone()))
        stats = manager.get_cumulative_stats()
        assert stats["graph_hits"] == 5 and stats["graph_misses"] == 0, stats
        assert eager_batches == []
        for output, saved in retained:
            torch.testing.assert_close(output, saved, rtol=0, atol=0)

        # More chunks than the largest budget, more clips than one replay
        # holds, or only sub-chunk clips: the group falls back to one eager call via EncoderRunner.
        expected_misses = 0
        for idx, (lengths, seed) in enumerate([([700], 9), ([100, 100, 100], 10), ([50, 80], 11)]):
            before_calls = len(eager_batches)
            actual = encode_request(f"eager-{idx}", lengths, seed=seed)
            expected = _eager(encoder, _audio(lengths, seed=seed))
            expected_misses += len(lengths)
            assert eager_batches[before_calls:] == [lengths]
            assert [tuple(x.shape) for x in actual] == [tuple(x.shape) for x in expected]
            for output, reference in zip(actual, expected):
                torch.testing.assert_close(output, reference, rtol=0, atol=0)
        assert manager.get_cumulative_stats()["graph_misses"] == expected_misses
    finally:
        state.encoder_runner.clear()
