# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused packed SigLIP layers match the eager packed encode; prefetched frames serve only their own append."""

import contextlib
import gc
from types import SimpleNamespace

import pytest
import torch
from vllm.config import ModelConfig, VllmConfig
from vllm.config.multimodal import MultiModalConfig

from vllm_omni.model_executor.models.minicpmo_4_5 import encoder_graph_adapter, vision_fused
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMO45OmniLLMForConditionalGeneration,
    MiniCPMOConfig,
    SiglipAttention,
    SiglipSdpaAttention,
    SiglipVisionConfig,
    SiglipVisionTransformer,
    _vision_encode_paths,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "is_cuda,session_mode,dtype,default_attention",
    [
        (True, "duplex", torch.bfloat16, "eager"),
        (True, "duplex", torch.float16, "sdpa"),
        (True, "turn", torch.bfloat16, "sdpa"),
        (False, "duplex", torch.bfloat16, "sdpa"),
    ],
)
@pytest.mark.parametrize(
    ("engine_attention", "vision_attention", "expected"),
    [
        (None, None, None),
        (None, "sdpa", SiglipSdpaAttention),
        (None, "eager", SiglipAttention),
        ("eager", "sdpa", SiglipAttention),
        ("sdpa", "eager", SiglipSdpaAttention),
    ],
)
def test_thinker_vision_attention_defaults_and_overrides(
    monkeypatch, engine_attention, vision_attention, expected, is_cuda, session_mode, dtype, default_attention
):
    from vllm_omni import platforms
    from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_4_5_omni_llm as module

    monkeypatch.setattr(platforms.current_omni_platform, "is_cuda", lambda: is_cuda)
    vision = SiglipVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, image_size=28, patch_size=2
    )
    config = MiniCPMOConfig(
        hidden_size=128, query_num=4, init_audio=False, drop_vision_last_layer=False, vision_config=vision.to_dict()
    )
    config.vision_config._attn_implementation = vision_attention
    llm = torch.nn.Module()
    llm.config = SimpleNamespace(hidden_size=128)
    llm.make_empty_intermediate_tensors = lambda *args, **kwargs: None
    monkeypatch.setattr(module, "init_vllm_registered_model", lambda **kwargs: llm)
    model_config = SimpleNamespace(
        hf_config=config,
        multimodal_config=SimpleNamespace(get_limit_per_prompt=lambda modality: 1),
        enforce_eager=True,
        session_mode=session_mode,
        dtype=dtype,
        _attn_implementation=engine_attention,
    )
    model = MiniCPMO45OmniLLMForConditionalGeneration(
        vllm_config=SimpleNamespace(
            model_config=model_config, parallel_config=SimpleNamespace(worker_cls="auto"), additional_config={}
        )
    )
    if expected is None:
        expected = SiglipAttention if default_attention == "eager" else SiglipSdpaAttention
    assert type(model.vpm.encoder.layers[0].self_attn) is expected
    assert model.resampler.attn_implementation == (engine_attention or vision_attention or default_attention)


def test_fused_layers_match_eager_packed_layers() -> None:
    torch.manual_seed(0)
    sizes = dict(hidden_size=32, intermediate_size=72, num_hidden_layers=3, num_attention_heads=4)
    config = SiglipVisionConfig(**sizes, image_size=28, patch_size=2, attention_dropout=0.0)
    config._attn_implementation = "sdpa"
    vpm = SiglipVisionTransformer(config).eval()
    for norm in [module for module in vpm.modules() if isinstance(module, torch.nn.LayerNorm)]:
        torch.nn.init.normal_(norm.weight, mean=1.0, std=0.2)
        torch.nn.init.normal_(norm.bias, std=0.2)
    seq_groups, hidden = [(0, 3, 16), (48, 2, 15)], torch.randn((78, 32), generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        expected = hidden.clone()
        for layer in vpm.encoder.layers:
            expected = layer.forward_packed(expected, seq_groups)
        fused = vision_fused.encode_packed_fused(vpm, hidden.clone(), seq_groups)
        torch.testing.assert_close(fused, vpm.post_layernorm(expected), rtol=1e-5, atol=1e-5)


def test_prefetched_frames_are_chunked_and_keyed_by_append() -> None:
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    runtime.sessions, runtime._prefetched_vision = {}, {}
    runtime.processor = SimpleNamespace(process_image=lambda *args, **kwargs: None)
    runtime.stage_model = runtime.thinker = SimpleNamespace(config=SimpleNamespace(vision_batch_size=2))
    runtime._decode_video_frames_payload = lambda payload: list(payload["video_frames"])
    runtime._preprocess_frames = lambda frames: [f"p{frame}" for frame in frames]
    # Each encoded frame is tagged with its tower call's size: vision_batch_size appends per call.
    runtime._encode_processed_vision_batch = lambda items: [[f"e{item}/{len(items)}"] for item in items]
    frames = ["a", "b", "c"]
    appends = [
        {"session_id": f"s{i}", "epoch": 0, "seq": 1, "payload": {"video_frames": frames[: i + 1]}} for i in range(3)
    ]
    runtime.prefetch_vision(appends)
    assert runtime.take_prefetched_vision({**appends[1], "payload": {"video_frames": ["x", "y"]}}) is None  # changed
    assert runtime.take_prefetched_vision(appends[1]) is None  # and the entry is gone
    assert runtime.take_prefetched_vision({**appends[2], "seq": "2"}) is None  # another append
    last, payload = appends[2], appends[2]["payload"]
    assert runtime.frame_kwargs(last, payload) == {"encoded_frames": [["epa/3"], ["epb/3"], ["epc/3"]]}
    assert runtime.frame_kwargs(last, payload) == {"video_frames": frames}  # taken once


def test_packed_vision_adapter_protocol() -> None:
    shape, out_shape = (1, 3, 16), torch.Size([1, 4, 8])
    adapter = vision_fused._PackedVisionAdapter(lambda px, runs: px[:, :4, :8], [(2, 2, 1)], shape, out_shape)
    assert adapter.supports_encoder_cudagraph is True
    cfg = adapter.get_encoder_cudagraph_config()
    assert cfg.modalities == ["image"]
    assert cfg.buffer_keys == ["pixels"]
    assert cfg.out_hidden_size == 8
    inputs = adapter.prepare_encoder_cudagraph_capture_inputs(4, 1, 0, torch.device("cpu"), torch.float32)
    assert adapter.select_encoder_cudagraph_items(inputs.values, [])["pixels"] is inputs.values["pixels"]
    pixels = inputs.values["pixels"].fill_(9)
    cfg.padding_logics["pixels"](pixels, torch.ones(1, 3, 8))
    torch.testing.assert_close(pixels[..., :8], torch.ones(1, 3, 8))
    torch.testing.assert_close(pixels[..., 8:], torch.zeros(1, 3, 8))

    output = torch.ones(out_shape)
    dest: list[torch.Tensor | None] = [None]
    adapter.postprocess_encoder_output({"default": output}, [0], [4], dest, clone=False)
    output.zero_()
    torch.testing.assert_close(dest[0], torch.ones(out_shape))


@pytest.mark.parametrize(
    ("overrides", "encoder_graphs", "expected"),
    [
        ({}, True, (False, False)),  # default: the padded batch keeps the vpm encoder graph
        ({"vision_cuda_graph": True}, True, (True, True)),
        ({"vision_cuda_graph": True}, False, (False, False)),  # encoder_cuda_graph=False / --enforce-eager
        ({"vision_packed_encode": True}, True, (True, False)),  # packed eager, for A/B
        ({"vision_packed_encode": False, "vision_cuda_graph": True}, True, (False, False)),
    ],
)
def test_vision_encode_paths(overrides, encoder_graphs, expected) -> None:
    assert _vision_encode_paths(SimpleNamespace(**overrides), encoder_graphs=encoder_graphs) == expected


@pytest.mark.parametrize("fail", [False, True])
def test_vision_graph_capture_pauses_gc(monkeypatch, mocker, fail: bool) -> None:
    gc_states: list[bool] = []

    class _FakeManager:
        def __init__(self, *args, **kwargs):
            pass

        def capture(self, graph_pool=None):
            gc_states.append(gc.isenabled())
            if fail:
                raise RuntimeError("capture boom")

    monkeypatch.setattr(torch.cuda, "Stream", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(vision_fused.current_platform, "get_global_graph_pool", lambda: "pool")
    monkeypatch.setattr(vision_fused, "make_single_item_encoder_manager", _FakeManager)

    encoder = vision_fused.VisionGraphEncoder(mocker.Mock(), mocker.Mock())
    monkeypatch.setattr(encoder, "_run", lambda pixels, runs: torch.zeros(1, 4, 8))

    was_enabled = gc.isenabled()
    try:
        gc.enable()
        manager = encoder._capture((2, 2, 1), torch.zeros(1, 3, 2, 8))
        gc_after = gc.isenabled()
    finally:
        (gc.enable if was_enabled else gc.disable)()

    assert gc_states == [False]
    assert gc_after
    assert (manager is None) is fail


def test_vision_graph_capture_isolates_caller_config(monkeypatch, mocker) -> None:
    config = VllmConfig()
    config.model_config = ModelConfig.__new__(ModelConfig)
    config.model_config.multimodal_config = None
    config.parallel_config.tensor_parallel_size = 2
    config.compilation_config.encoder_cudagraph_token_budgets = [32, 64]
    config.compilation_config.encoder_cudagraph_max_vision_items_per_batch = 2

    monkeypatch.setattr(torch.cuda, "Stream", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(vision_fused.current_platform, "get_global_graph_pool", lambda: "pool")
    manager_class = mocker.patch.object(encoder_graph_adapter, "EncoderCudaGraphManager")
    encoder = vision_fused.VisionGraphEncoder(mocker.Mock(), mocker.Mock(), vllm_config=config)
    monkeypatch.setattr(encoder, "_run", lambda pixels, runs: torch.zeros(1, 4, 8))

    assert encoder._capture((2, 2, 1), torch.zeros(1, 3, 2, 8)) is manager_class.return_value
    manager_class.assert_called_once()
    manager_config, _, _, adapter = manager_class.call_args.args
    assert isinstance(manager_config.model_config.multimodal_config, MultiModalConfig)
    assert manager_config.parallel_config.tensor_parallel_size == 1
    assert manager_config.compilation_config.encoder_cudagraph_token_budgets == [adapter.tokens]
    assert manager_config.compilation_config.encoder_cudagraph_max_vision_items_per_batch == 1
    assert config.model_config.multimodal_config is None
    assert config.parallel_config.tensor_parallel_size == 2
    assert config.compilation_config.encoder_cudagraph_token_budgets == [32, 64]
    assert config.compilation_config.encoder_cudagraph_max_vision_items_per_batch == 2
