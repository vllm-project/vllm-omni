# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import io
import json
import tempfile
from contextlib import nullcontext
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest
import torch
from fastapi import HTTPException, UploadFile
from PIL import Image
from safetensors.torch import save_file
from starlette.datastructures import Headers

import vllm_omni.diffusion.models.invoker_render as invoker_render_pkg
import vllm_omni.diffusion.models.invoker_render.codec as invoker_codec
import vllm_omni.diffusion.models.invoker_render.pipeline as invoker_pipeline
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.data import OmniDiffusionConfig, resolve_model_class_name
from vllm_omni.diffusion.models.invoker_render.assets import (
    INVOKER_RENDER_PIPELINE_CLASS_NAME,
    InvokerRenderAssets,
    is_invoker_render_bundle,
)
from vllm_omni.diffusion.models.invoker_render.causal import (
    CausalSession,
    InvokerRenderAttention,
    _CausalContext,
    euler_step,
    generator,
)
from vllm_omni.diffusion.models.invoker_render.codec import CausalVideoDecoder, DecodeState, encode_rgb
from vllm_omni.diffusion.models.invoker_render.pipeline import (
    get_invoker_render_pre_process_func,
    read_proxy_video,
)
from vllm_omni.diffusion.models.invoker_render.schedule import Window, WindowPlanner
from vllm_omni.diffusion.models.invoker_render.tae import TAEProxyEncoder, _make_encoder
from vllm_omni.diffusion.models.taomate_h3.attention import StreamMode
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils import hf_utils
from vllm_omni.entrypoints.openai.serving_video import OmniOpenAIServingVideo
from vllm_omni.entrypoints.openai.video.generation.helpers import (
    VideoRequestResources,
    _persist_uploaded_media_references,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import SegmentHandle
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_extras import get_proxy_stream_spec

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def bundle(tmp_path):
    model = tmp_path / "transformer"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"_class_name": "MiniMaxH3Transformer3DModel", "num_layers": 1}))
    index = model / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"proj_in.weight": "shard.safetensors"}}))
    save_file({"proj_in.weight": torch.ones(2, 2)}, model / "shard.safetensors")
    decoder = tmp_path / "decoder.json"
    decoder.write_text("{}")
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps({"encoders": {"recipe": {"system_prompt": "Render the road"}}}))
    manifest = {
        "schema": "h3_omni_native/v1",
        "recipe": {
            "protocol": "cwm_causal/v1",
            "conditioning_mode": "static_image_qwen_proxy_vae_v1",
            "position_policy": "cwm_frame_aligned_v1",
            "sink_latents": 1,
            "recent_latents": 12,
            "bootstrap_latents": 9,
            "current_latent_schedule": [5],
            "segment_boundaries": [45, 70],
            "rope_reference_latents": 47,
            "guidance": {"mode": "plain", "drop": "proxy", "scale": 1.0},
            "diffusion": {
                "sampling_timesteps": {"args": {"T": 1.0, "num_sampling_steps": 4, "shift": 12.0}},
                "sampler": {"class_name": "EulerSampler"},
            },
        },
        "canvas": {"width": 1344, "height": 768, "proxy_width": 448, "proxy_height": 256},
        "cwm": {"posterior": "mean", "proxy_encode_width": 1344, "proxy_encode_height": 768, "proxy_resize": "nearest"},
        "codec": {
            "encoder": "h3",
            "decoder": "causal",
            "window": 16,
            "decoder_config": str(decoder),
            "decoder_weights": str(model / "shard.safetensors"),
        },
        "recipe_selection": {"source_artifact": str(artifact)},
        "server_args": {
            "transformer_weights_path": str(index),
            "component_paths": {
                "processor": str(tmp_path),
                "text_encoder": str(tmp_path),
                "video_vae": str(tmp_path),
            },
        },
    }
    (tmp_path / "native-runtime.json").write_text(json.dumps(manifest))
    return tmp_path


@pytest.mark.parametrize("model_class_name", [None, INVOKER_RENDER_PIPELINE_CLASS_NAME])
def test_bundle_discovery_and_missing_shard(bundle, mocker, model_class_name):
    assert resolve_model_class_name(str(bundle)) == "InvokerRenderPipeline"
    config = OmniDiffusionConfig.from_kwargs(model=str(bundle), model_class_name=model_class_name)
    resolve_native_model = mocker.spy(hf_utils, "resolve_native_diffusion_model_class")
    config.enrich_config()
    resolve_native_model.assert_called_once_with(str(bundle))
    assert config.model_class_name == "InvokerRenderPipeline"
    assert config.tf_model_config.num_layers == 1
    assert InvokerRenderAssets.read(str(bundle)).proxy_size == (448, 256)
    assert InvokerRenderAssets.read(str(bundle)).tae_weights is None
    (bundle / "transformer" / "shard.safetensors").unlink()
    with pytest.raises(ValueError, match="shard.safetensors"):
        InvokerRenderAssets.read(str(bundle))


def test_bundle_requires_transformer_config(bundle):
    (bundle / "transformer" / "config.json").unlink()
    (bundle / "unet").mkdir()
    (bundle / "unet" / "config.json").write_text("{}")
    config = OmniDiffusionConfig.from_kwargs(model=str(bundle))
    with pytest.raises(ValueError, match=r"InvokerRenderPipeline requires transformer/config\.json"):
        config.enrich_config()


def test_tae_bundle_requires_a_local_weight_file(bundle):
    manifest_path = bundle / "native-runtime.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["codec"]["encoder"] = "tae"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="codec.tae_weights"):
        InvokerRenderAssets.read(str(bundle))

    weights = bundle / "tae.pth"
    weights.touch()
    manifest["codec"]["tae_weights"] = str(weights)
    manifest_path.write_text(json.dumps(manifest))
    assert InvokerRenderAssets.read(str(bundle)).tae_weights == weights


@pytest.mark.parametrize("stateful", [False, True])
def test_tae_encoder_preserves_packet_and_eos_latent_counts(tmp_path, stateful):
    weights = tmp_path / "tae.pth"
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(24)
        checkpoint = {f"encoder.{name}": value for name, value in _make_encoder().state_dict().items()}
        tail = torch.rand(5, 3, 16, 32)
    checkpoint["decoder.1.weight"] = torch.ones(1)
    torch.save(checkpoint, weights)
    encoder = TAEProxyEncoder(weights, torch.device("cpu"))
    full = torch.cat((tail, tail[-1:].expand(12, -1, -1, -1)))

    regular_latents = encoder(full, eos=False)
    eos_latents = encoder(tail, eos=True)

    assert regular_latents.shape == (24, 5, 1, 2)
    assert eos_latents.shape == (24, 2, 1, 2)
    assert eos_latents.dtype == torch.bfloat16
    torch.testing.assert_close(eos_latents, regular_latents[:, :2], rtol=0, atol=0)
    for index, count in enumerate((1, 5, 9, 13, 17), 1):
        torch.testing.assert_close(encoder.encode_prefix(full[:count]), regular_latents[:, :index], rtol=0, atol=0)
    pipeline = object.__new__(invoker_pipeline.InvokerRenderPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.assets = Mock(proxy_resize=None)
    pipeline.proxy_encoder = encoder
    pipeline.stateful_tae = stateful
    source = np.random.default_rng(42).integers(0, 256, size=(34, 16, 32, 3), dtype=np.uint8)
    session = SimpleNamespace(tae_state=None, proxy_prefix=None)
    batches = np.split(source, [5, 13, 18, 26])
    paired = torch.cat([pipeline._encode_paired_proxy(session, part) for part in batches], dim=1)
    if stateful:
        assert session.tae_state is not None and session.tae_state.block_frames == 0
        assert all(frame is None for frame in session.tae_state.memory)
    else:
        assert session.tae_state is None
    assert session.proxy_prefix is None
    full_clips = torch.cat(
        [encoder(invoker_pipeline.prepare_rgb(part, pipeline.device, None), eos=False) for part in np.split(source, 2)],
        dim=1,
    )
    if stateful:
        torch.testing.assert_close(
            paired, full_clips, rtol=torch.finfo(torch.bfloat16).eps, atol=torch.finfo(torch.float32).eps
        )
    else:
        torch.testing.assert_close(paired, full_clips, rtol=0, atol=0)
    with pytest.raises(ValueError, match="expects 17 frames"):
        encoder(tail, eos=False)
    del checkpoint["encoder.0.weight"]
    torch.save(checkpoint, weights)
    with pytest.raises(RuntimeError, match="Missing key"):
        TAEProxyEncoder(weights, torch.device("cpu"))


def test_short_history_applies_after_bootstrap():
    planner = WindowPlanner(recent_latents=4)
    windows = [window for _ in range(4) for window in planner.append()]

    assert [(window.start, window.stop, window.recent_start) for window in windows] == [
        (0, 9, 1),
        (9, 14, 1),
        (14, 19, 10),
    ]
    assert Window(14, 19, False).recent_start == 2


def test_paired_proxy_noise_matches_the_original_clip_seeds():
    kwargs = {
        "model": Mock(),
        "features": torch.empty(0, 1),
        "tags": torch.empty(0, dtype=torch.long),
        "image": torch.zeros(24, 1, 4, 4),
        "seed": 42,
        "ulysses": 1,
    }
    full = CausalSession(**kwargs)
    short = CausalSession(**kwargs, paired_windows=True)
    source = torch.arange(24 * 20 * 4 * 4).reshape(24, 20, 4, 4).float()
    for clip in source.split(5, dim=1):
        full.append(clip, eos=False)
    for clip in source[:, :10].split(5, dim=1):
        short.append(clip, eos=False)
    for pair in source[:, 10:].split(2, dim=1):
        short.append(pair, eos=False, paired_packet=True)
    for index, expected in full.frames.items():
        for field in ("proxy", "proxy_noise", "noise", "clean_noise"):
            torch.testing.assert_close(getattr(short.frames[index], field), getattr(expected, field), rtol=0, atol=0)


@pytest.mark.parametrize("recent_latents", [True, 0, 13, "4"])
def test_invalid_recent_latents_rejected_before_loading_models(bundle, monkeypatch, recent_latents):
    config = OmniDiffusionConfig.from_kwargs(
        model=str(bundle), cache_config={"invoker_render_recent_latents": recent_latents}
    )
    monkeypatch.setattr(invoker_pipeline, "get_local_device", lambda: torch.device("cpu"))
    with pytest.raises(ValueError, match="invoker_render_recent_latents must be an integer"):
        invoker_pipeline.InvokerRenderPipeline(od_config=config)


def test_tp1_passes_single_rank_group_to_text_encoder(bundle, monkeypatch):
    config = OmniDiffusionConfig.from_kwargs(model=str(bundle))
    assert config.parallel_config.tensor_parallel_size == 1
    device = torch.device("cpu")
    group = Mock(rank_in_group=0, world_size=1)
    encoder = Mock(side_effect=RuntimeError("text encoder reached"))
    monkeypatch.setattr(invoker_pipeline, "get_local_device", lambda: device)
    monkeypatch.setattr(invoker_pipeline, "get_tp_group", lambda: group)
    monkeypatch.setattr(invoker_pipeline, "MiniMaxH3DiTModel", Mock(return_value=Mock(blocks=[])))
    monkeypatch.setattr(invoker_pipeline.Qwen3VLProcessor, "from_pretrained", Mock())
    monkeypatch.setattr(invoker_pipeline, "MiniMaxH3Qwen3VLEncoder", encoder)

    with pytest.raises(RuntimeError, match="text encoder reached"):
        invoker_pipeline.InvokerRenderPipeline(od_config=config)

    encoder.assert_called_once_with(str(bundle), device=device, load_model=True, encoder_group=group)


def test_admission_keeps_request_identity(bundle):
    pre_process = get_invoker_render_pre_process_func(OmniDiffusionConfig.from_kwargs(model=str(bundle)))
    sampling = OmniDiffusionSamplingParams(seed=42, extra_args={"session_id": "other"})
    request = OmniDiffusionRequest(
        {
            "prompt": "Render the road",
            "multi_modal_data": {
                "image": Image.new("RGB", (1344, 768)),
                "video": np.zeros((39, 256, 448, 3), dtype=np.uint8),
            },
        },
        sampling,
        "file-1",
    )
    result = pre_process(request)
    assert result.sampling_params.extra_args == {"session_id": "file-1", "close_session": True, "reset": True}
    assert result.sampling_params.num_frames == 39
    assert sampling.num_frames == 1
    result.prompt["multi_modal_data"]["video"] = result.prompt["multi_modal_data"]["video"][:-1]
    with pytest.raises(OmniClientError, match="at least 39 frames"):
        pre_process(result)


def test_file_request_rejects_caller_owned_tick_session(bundle):
    pre_process = get_invoker_render_pre_process_func(OmniDiffusionConfig.from_kwargs(model=str(bundle)))
    tick = ARDiffusionTickRequest(session_id="shared", request_id="tick", chunk_index=0)
    request = OmniDiffusionRequest(
        {
            "prompt": "Render the road",
            "multi_modal_data": {
                "image": Image.new("RGB", (1344, 768)),
                "video": np.zeros((39, 256, 448, 3), dtype=np.uint8),
            },
        },
        OmniDiffusionSamplingParams(extra_args=tick.to_extra_args()),
        "file-2",
    )
    with pytest.raises(OmniClientError, match="ar_diffusion_tick"):
        pre_process(request)


def test_window_boundaries_and_eos():
    short = WindowPlanner()
    assert not short.append()
    assert [(w.start, w.stop, w.eos) for w in short.append()] == [(0, 9, False)]
    assert [(w.start, w.stop, w.eos) for w in short.append(eos=True)] == [(9, 12, True)]
    with pytest.raises(ValueError, match="after EOS"):
        short.append()
    long = WindowPlanner()
    windows = [w for _ in range(15) for w in long.append()] + list(long.append(eos=True))
    assert [w.stop for w in windows] == [9, 14, 19, 24, 29, 34, 39, 44, 45, 50, 55, 60, 65, 70, 75, 77]
    assert [(w.start, w.rope_shift_blocks) for w in windows if w.start in (44, 45, 70)] == [(44, 0), (45, 1), (70, 6)]
    assert windows[-1].recent_start == 63


def test_euler_uses_bfloat16_projection_and_seed_scope():
    values = torch.randn((2, 2, 3), generator=generator("cpu", 42, "proxy", 0))
    assert torch.equal(values, torch.randn(values.shape, generator=generator("cpu", 42, "proxy", 0)))
    assert not torch.equal(values, torch.randn(values.shape, generator=generator("cpu", 42, "proxy", 1)))
    velocity = torch.full_like(values, 0.5)
    result = euler_step(
        values, velocity, torch.tensor(0.75, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)
    )
    torch.testing.assert_close(result, values.bfloat16().float() + 0.75 * velocity, atol=0, rtol=0)


@pytest.mark.parametrize("read_history, mode", [(True, StreamMode.NOISY), (False, StreamMode.CLEAN_COMMIT)])
@pytest.mark.parametrize("kv_cache_dtype", [None, "fp8"])
def test_streaming_attention_uses_rank_local_backend(read_history, mode, kv_cache_dtype):
    attention = InvokerRenderAttention.__new__(InvokerRenderAttention)
    torch.nn.Module.__init__(attention)
    attention.layer_index = 2
    query = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    keys = torch.cat((query + 100, query[:2] + 200))
    values = keys + 1000
    cache = Mock()
    cache.assemble.return_value = keys, values
    local_attention = Attention.__new__(Attention)
    torch.nn.Module.__init__(local_attention)
    local_attention._kv_cache_dtype = kv_cache_dtype
    local_attention._kv_cache_skip_steps = None
    local_attention._kv_cache_skip_layers = None
    backend = Mock(return_value=query[None, :2] + 1)
    local_attention._run_local_attention = backend
    attention.attention = local_attention
    context = _CausalContext(
        cache,
        mode,
        torch.empty(0, dtype=torch.long),
        torch.arange(2),
        3,
        media_span=(0, 2),
        read_history=read_history,
    )

    output = attention._streaming_attention(query, query, query, context)

    backend.assert_called_once()
    backend_query, backend_key, backend_value, metadata = backend.call_args.args
    torch.testing.assert_close(backend_query, query[None, :2])
    key_start = 0 if read_history else -2
    torch.testing.assert_close(backend_key, keys[None, key_start:])
    torch.testing.assert_close(backend_value, values[None, key_start:])
    if kv_cache_dtype is None:
        assert metadata is None
    else:
        assert metadata.extra == {"kv_cache_dtype": kv_cache_dtype}
    torch.testing.assert_close(output[:2], query[:2] + 1)
    torch.testing.assert_close(output[2:], torch.zeros_like(query[2:]))
    if mode is StreamMode.CLEAN_COMMIT:
        cache.stage.assert_called_once_with(2)
    else:
        cache.stage.assert_not_called()


def test_fused_proxy_attention_preserves_separate_key_ranges():
    def dense(query, key, value, metadata=None):
        return torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        ).transpose(1, 2)

    attention = InvokerRenderAttention.__new__(InvokerRenderAttention)
    torch.nn.Module.__init__(attention)
    attention.layer_index = 2
    attention.attention = Mock()
    attention.attention._with_kv_cache_dtype.return_value = None
    attention.attention._run_local_attention.side_effect = dense
    rng = torch.Generator().manual_seed(42)
    query, key, value = (torch.randn(5, 2, 4, generator=rng) for _ in range(3))
    history_key, history_value = (torch.randn(3, 2, 4, generator=rng) for _ in range(2))
    cache = Mock()

    def assemble(layer, scratch_key, scratch_value, media_key, media_value):
        assert layer == 2
        torch.testing.assert_close(media_key, key[:2])
        torch.testing.assert_close(media_value, value[:2])
        torch.testing.assert_close(scratch_key, key[2:4])
        torch.testing.assert_close(scratch_value, value[2:4])
        return torch.cat((history_key, media_key, scratch_key)), torch.cat((history_value, media_value, scratch_value))

    cache.assemble.side_effect = assemble
    context = _CausalContext(
        cache,
        StreamMode.CLEAN_COMMIT,
        torch.empty(0, dtype=torch.long),
        torch.arange(4),
        5,
        media_span=(0, 4),
        proxy_tokens=2,
    )

    result = attention._streaming_attention(query, key, value, context)

    expected_proxy = dense(
        query[None, :2], torch.cat((history_key, key[:2]))[None], torch.cat((history_value, value[:2]))[None]
    )[0]
    expected_noisy = dense(
        query[None, 2:4], torch.cat((history_key, key[:4]))[None], torch.cat((history_value, value[:4]))[None]
    )[0]
    torch.testing.assert_close(result, torch.cat((expected_proxy, expected_noisy, torch.zeros_like(query[4:]))))
    cache.stage.assert_called_once_with(2)


def test_fused_first_denoise_publishes_proxy_rows_once():
    def forward(**kwargs):
        target_rows = kwargs["img_pos_for_infer_output_info"]["position_ids"]
        return torch.zeros(len(target_rows), 4), None

    model = Mock(side_effect=forward)
    model.arch.audio_latents_dim = 1
    session = CausalSession(
        model,
        features=torch.empty(0, 1),
        tags=torch.empty(0, dtype=torch.long),
        image=torch.zeros(1, 1, 2, 2),
        seed=42,
        ulysses=1,
        fuse_proxy_prefill=True,
    )
    for _ in range(4):
        session.append(torch.zeros(1, 5, 2, 2), eos=False)
    prefix = SegmentHandle(3)
    session.handles = [(None, prefix)]
    proxies = tuple(SegmentHandle(1) for _ in range(5))
    cache = Mock()
    cache.begin_commit.return_value = proxies
    window = Window(14, 19, False)

    latents = session.prepare(cache, window)
    model.assert_not_called()
    cache.retain.assert_called_once_with([prefix])
    with pytest.raises(RuntimeError, match="requires the first denoise step"):
        session.predict(cache, window, latents, 1)

    session.predict(cache, window, latents, 0)
    cache.prepare_layer_views.assert_called_once_with(5, 5)
    cache.begin_commit.assert_called_once_with([1] * 5)
    cache.commit.assert_called_once_with(retain=[prefix, *proxies])
    first = model.call_args.kwargs
    assert first["x"].shape == (1, 10, 4)
    torch.testing.assert_close(first["img_pos_for_infer_output_info"]["position_ids"], torch.arange(5, 10))

    session.predict(cache, window, latents, 0)
    cache.prepare_layer_views.assert_called_with(5, 0)
    cache.begin_commit.assert_called_once()
    cache.commit.assert_called_once()
    torch.testing.assert_close(model.call_args.kwargs["img_pos_for_infer_output_info"]["position_ids"], torch.arange(5))


def test_static_timesteps_avoid_torch_unique(monkeypatch):
    def forward(**kwargs):
        target_rows = kwargs["img_pos_for_infer_output_info"]["position_ids"]
        return torch.zeros(len(target_rows), 4), None

    model = Mock(side_effect=forward)
    model.arch.audio_latents_dim = 1
    session = CausalSession(
        model,
        features=torch.zeros(2, 1),
        tags=torch.ones(2, dtype=torch.long),
        image=torch.zeros(1, 1, 2, 2),
        seed=42,
        ulysses=1,
        fuse_proxy_prefill=True,
    )
    for _ in range(3):
        session.append(torch.zeros(1, 5, 2, 2), eos=False)
    cache = Mock()
    cache.begin_commit.side_effect = lambda lengths: tuple(SegmentHandle(n) for n in lengths)
    monkeypatch.setattr(torch, "unique", Mock(side_effect=AssertionError("torch.unique must not be called")))

    boot_window = Window(0, 9, False)
    latents = session.prepare(cache, boot_window)
    session.predict(cache, boot_window, latents, 1)
    boot_kwargs = model.call_args.kwargs
    expected_t = (1.0 - session.sigmas[1].float()).item()
    torch.testing.assert_close(boot_kwargs["unique_timesteps"], torch.tensor([expected_t, 0.999]))
    assert boot_kwargs["inverse_indices"][:3].tolist() == [1, 1, 1]
    assert int((boot_kwargs["inverse_indices"] == 0).sum()) == 9
    session.commit(cache, boot_window, latents)

    session.handles = [(None, SegmentHandle(3))]
    cont_window = Window(9, 14, False)
    cont_latents = session.prepare(cache, cont_window)
    session.predict(cache, cont_window, cont_latents, 0)
    fused_kwargs = model.call_args.kwargs
    torch.testing.assert_close(fused_kwargs["unique_timesteps"], torch.tensor([0.0, 0.999]))
    assert fused_kwargs["inverse_indices"].tolist() == [1] * 5 + [0] * 5

    session.predict(cache, cont_window, cont_latents, 2)
    denoise_kwargs = model.call_args.kwargs
    torch.testing.assert_close(denoise_kwargs["unique_timesteps"], (1.0 - session.sigmas[2].float()).reshape(1))
    assert denoise_kwargs["inverse_indices"].tolist() == [0] * 5

    session.commit(cache, cont_window, cont_latents)
    commit_kwargs = model.call_args.kwargs
    torch.testing.assert_close(commit_kwargs["unique_timesteps"], torch.tensor([0.999]))
    assert commit_kwargs["inverse_indices"].tolist() == [0] * 5


@pytest.mark.parametrize("shift", [0, 8])
def test_decoder_window_partition_keeps_spatial_geometry(shift):
    values = torch.arange(2 * 17 * 31 * 6).view(1, 2, 17, 31, 2, 3)
    windows, mask, shape = CausalVideoDecoder._windows(values, shift)
    decoded = CausalVideoDecoder._unwindow(windows, shape, shift)
    assert mask.sum().item() == 2 * 17 * 31
    assert torch.equal(decoded, values.flatten(-2))


@pytest.mark.parametrize("shift", [0, 8])
@pytest.mark.parametrize("frames,suffix", [(2, 0), (2, 5), (4, 5), (6, 5)])
def test_packed_decoder_windows_keep_spatial_and_suffix_rows(shift, frames, suffix):
    height, width = 48, 84
    layout = CausalVideoDecoder._packed_window_indices((frames, height, width), shift, suffix, torch.device("cpu"))
    spatial_rows = frames * height * width
    lengths = layout.offsets.diff()
    assert layout.offsets[0] == 0 and layout.offsets[-1] == len(layout.rows)
    assert lengths.max() == layout.max_tokens and bool((lengths > suffix).all())
    counts = torch.bincount(layout.rows, minlength=spatial_rows + suffix)
    assert torch.equal(counts[:spatial_rows], torch.ones(spatial_rows, dtype=torch.long))
    assert torch.equal(counts[spatial_rows:], torch.full((suffix,), len(lengths)))


@pytest.mark.parametrize("ranks,rank", [(2, 1), (4, 2)])
@pytest.mark.parametrize("gated", [False, True])
def test_decoder_tensor_parallel_shards_heads_and_gate_weights(ranks, rank, gated):
    decoder = CausalVideoDecoder.__new__(CausalVideoDecoder)
    torch.nn.Module.__init__(decoder)
    decoder.heads = 4
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.ff = torch.nn.Module()
    block.ff.use_gated = gated
    qkv = block.attn.to_qkv = torch.nn.Linear(8, 24)
    projection = block.attn.to_out = torch.nn.Linear(8, 8)
    gate_up = block.ff.w1 = torch.nn.Linear(8, 16 * (2 if gated else 1))
    down = block.ff.w2 = torch.nn.Linear(16, 8, bias=False)
    decoder.blocks = torch.nn.ModuleList([block])
    group = Mock()

    decoder._shard_blocks(group, rank, ranks)

    heads = 4 // ranks
    assert decoder.heads == heads
    head_rows = slice(rank * heads * 6, (rank + 1) * heads * 6)
    torch.testing.assert_close(block.attn.to_qkv.weight, qkv.weight[head_rows])
    torch.testing.assert_close(block.attn.to_qkv.bias, qkv.bias[head_rows])
    gate_rows = slice(rank * (16 // ranks), (rank + 1) * (16 // ranks))
    gate_up_rows = [gate_rows]
    if gated:
        gate_up_rows.append(slice(16 + gate_rows.start, 16 + gate_rows.stop))
    torch.testing.assert_close(block.ff.w1.weight, torch.cat([gate_up.weight[rows] for rows in gate_up_rows]))
    torch.testing.assert_close(block.ff.w1.bias, torch.cat([gate_up.bias[rows] for rows in gate_up_rows]))
    torch.testing.assert_close(
        block.attn.to_out.weight, projection.weight[:, rank * 2 * heads : (rank + 1) * 2 * heads]
    )
    torch.testing.assert_close(block.attn.to_out.bias, projection.bias)
    torch.testing.assert_close(block.ff.w2.weight, down.weight[:, gate_rows])
    assert block.ff.w2.bias is None
    assert block.attn.to_out.group is block.ff.w2.group is group


@pytest.mark.parametrize("position", range(5))
def test_decoder_pair_slices_preserve_presentation_frames(position):
    samples = torch.arange(8).reshape(1, 1, 8, 1, 1)
    keep = torch.ones(8, dtype=torch.bool)
    for offset in range(2):
        if (position + offset) % 5 == 0:
            keep[offset * 4 : offset * 4 + 3] = False

    frames = CausalVideoDecoder._trim_pair(samples, position)

    torch.testing.assert_close(frames, samples[:, :, keep])


@pytest.mark.parametrize("commit_fails", [False, True])
def test_decoder_overlap_publishes_after_commit_and_copy(monkeypatch, commit_fails):
    pipeline = invoker_pipeline.InvokerRenderPipeline.__new__(invoker_pipeline.InvokerRenderPipeline)
    torch.nn.Module.__init__(pipeline)
    decoder_stream = Mock()
    compute_stream = object()
    platform = Mock()
    platform.current_stream.return_value = compute_stream
    platform.stream.return_value = nullcontext()
    monkeypatch.setattr(invoker_pipeline, "current_omni_platform", platform)
    make_empty_like = torch.empty_like

    def host_buffer(tensor, *, device, pin_memory):
        assert device == "cpu" and pin_memory
        return make_empty_like(tensor, device=device)

    monkeypatch.setattr(invoker_pipeline.torch, "empty_like", host_buffer)
    cache = object()
    pipeline._cache = Mock(return_value=cache)
    pipeline._decoder_stream = decoder_stream
    pipeline.decoder = Mock()
    latents = torch.ones(1, 5, 2, 2)
    frames = torch.arange(17 * 2 * 3 * 3, dtype=torch.int64).to(torch.uint8).reshape(17, 2, 3, 3)
    initial_key = torch.zeros(1)
    previous = DecodeState([initial_key], [initial_key], position=12)
    causal = Mock()
    session = invoker_pipeline._Session(causal, previous, delivered=40)
    window = Window(14, 19, False)
    order = []

    def decode(state, source, *, eos):
        order.append("decode")
        assert source is latents and not eos
        assert session.decoder is previous
        state.keys[0] = torch.ones(1)
        state.position += 4
        return frames

    def commit(active_cache, active_window, source):
        order.append("commit")
        assert active_cache is cache and active_window is window and source is latents
        assert session.decoder is previous
        if commit_fails:
            raise RuntimeError("history commit failed")

    pipeline.decoder.decode_to_device.side_effect = decode
    causal.commit.side_effect = commit
    decoder_stream.synchronize.side_effect = lambda: order.append("synchronize")

    if commit_fails:
        with pytest.raises(RuntimeError, match="history commit failed"):
            pipeline._decode(session, window, latents)
        assert session.decoder is previous and session.delivered == 40
    else:
        video = pipeline._decode(session, window, latents)
        torch.testing.assert_close(video, frames)
        assert session.decoder.position == 16 and session.delivered == 57
        torch.testing.assert_close(session.decoder.keys[0], torch.ones(1))

    assert previous.keys[0] is initial_key and previous.position == 12
    assert order == ["decode", "commit", "synchronize"]
    decoder_stream.wait_stream.assert_called_once_with(compute_stream)
    platform.stream.assert_called_once_with(decoder_stream)


def test_mixed_matroska_upload_preserves_full_proxy(bundle, monkeypatch):
    path = bundle / "original.mkv"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=24)
        stream.width, stream.height, stream.pix_fmt = 448, 256, "bgr0"
        for index in range(39):
            frame = av.VideoFrame.from_ndarray(np.full((256, 448, 3), index, dtype=np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    rgb = io.BytesIO()
    Image.new("RGB", (1344, 768)).save(rgb, format="PNG")

    def uploads():
        return [
            UploadFile(
                io.BytesIO(rgb.getvalue()), filename="first.png", headers=Headers({"content-type": "image/png"})
            ),
            UploadFile(
                io.BytesIO(path.read_bytes()),
                filename="proxy.mkv",
                headers=Headers({"content-type": "video/x-matroska"}),
            ),
        ]

    monkeypatch.setattr(tempfile, "tempdir", str(bundle))
    rejected_resources = VideoRequestResources()
    with pytest.raises(HTTPException, match="MP4 or MOV"):
        asyncio.run(_persist_uploaded_media_references(uploads(), rejected_resources))
    assert not rejected_resources.paths
    resources = VideoRequestResources()
    try:
        images, videos, audios = asyncio.run(_persist_uploaded_media_references(uploads(), resources, proxy_video=True))
        assert len(images) == len(videos) == 1 and not audios
        assert resources.paths == videos
        pre_process = get_invoker_render_pre_process_func(OmniDiffusionConfig.from_kwargs(model=str(bundle)))
        request = OmniDiffusionRequest(
            {"prompt": "Render the road", "multi_modal_data": {"image": images[0], "video": videos}},
            OmniDiffusionSamplingParams(seed=42),
            "upload",
        )
        proxy = pre_process(request).prompt["multi_modal_data"]["video"]
        np.testing.assert_array_equal(proxy[:, 0, 0, 0], np.arange(39))
    finally:
        resources.cleanup()


@pytest.mark.parametrize(
    ("frame_count", "proxy_resize", "eos", "latent_count", "output_count"),
    [(1, None, False, 1, 1), (17, "nearest", False, 5, 5), (5, "nearest", True, 5, 2)],
)
def test_h3_proxy_encoding_normalizes_and_preserves_tail(
    monkeypatch, frame_count, proxy_resize, eos, latent_count, output_count
):
    monkeypatch.setattr(invoker_codec, "VIDEO_SIZE", (32, 32))
    pixels = np.zeros((frame_count, 32, 32, 3), dtype=np.uint8)
    pixels[-1] = 255
    model = torch.nn.Linear(1, 1)
    model.processor = SimpleNamespace(transform_tensor=lambda values: values)

    def adaptive_encode(values):
        assert values.shape == (1, 3, 17 if eos else frame_count, 32, 32)
        if eos:
            torch.testing.assert_close(values[:, :, frame_count:], torch.ones_like(values[:, :, frame_count:]))
        means = (torch.arange(latent_count, dtype=torch.float32) * 2 + 1).view(1, 1, latent_count, 1, 1)
        means = means.expand(1, 24, latent_count, 2, 2)
        return torch.cat((means, torch.zeros_like(means)), dim=1)

    model._adaptive_encode = adaptive_encode
    vae = SimpleNamespace(model=model, config_dict={"latents_mean": [1] * 24, "latents_std": [2] * 24})

    output = encode_rgb(vae, pixels, proxy_resize=proxy_resize, eos=eos)

    expected = torch.arange(output_count, dtype=torch.bfloat16).view(1, output_count, 1, 1)
    torch.testing.assert_close(output, expected.expand(24, output_count, 2, 2), rtol=0, atol=0)
    assert output.is_contiguous()


def test_bundle_detection_handles_malformed_manifest_and_root_config_stub(bundle, tmp_path):
    assert not hasattr(invoker_render_pkg, "InvokerRenderPipeline")
    for name, content in (
        ("bad_json", "{invalid"),
        ("not_dict", "[]"),
        ("null_recipe", '{"schema": "h3_omni_native/v1", "recipe": null}'),
    ):
        bad = tmp_path / name
        bad.mkdir()
        (bad / "native-runtime.json").write_text(content)
        assert not is_invoker_render_bundle(str(bad))

    (bundle / "config.json").write_text(json.dumps({"architectures": ["MiniMaxH3CausalDiTModel"]}))
    config = OmniDiffusionConfig.from_kwargs(model=str(bundle))
    config.enrich_config()
    assert config.model_class_name == INVOKER_RENDER_PIPELINE_CLASS_NAME
    assert config.tf_model_config.num_layers == 1
    spec = get_proxy_stream_spec(config.model_class_name, model=str(bundle))
    assert spec is not None
    assert (spec.width, spec.height, spec.fps, spec.min_source_frames) == (448, 256, 24, 39)


@pytest.mark.parametrize("projection", ["diffusion_config", "engine_args"])
def test_live_proxy_spec_from_remote_stage(bundle, projection):
    config = SimpleNamespace(model_class_name=INVOKER_RENDER_PIPELINE_CLASS_NAME)
    settings = {"streaming_output": True}
    stage = {"stage_type": "diffusion", projection: settings}
    engine = SimpleNamespace(od_config=config, model=str(bundle), stage_configs=[stage])
    handler = OmniOpenAIServingVideo.for_diffusion(engine, model_name="served-alias")
    try:
        spec = handler.live_proxy_spec()
        assert spec is not None and spec.size == (448, 256)
        config.streaming_output = False
        assert handler.live_proxy_spec() is None
        del config.streaming_output
        settings["streaming_output"] = False
        assert handler.live_proxy_spec() is None
    finally:
        handler.shutdown()


def test_ulysses_padding_is_zero_when_tokens_divide_degree():
    seen: list[tuple[tuple[int, ...], int]] = []

    class _FakeDiT:
        arch = SimpleNamespace(audio_latents_dim=4)

        def __call__(self, *, x, unique_timesteps, packed_seq_params, img_pos_for_infer_output_info, **kwargs):
            seen.append((packed_seq_params["cu_seqlens_q_host"], int(unique_timesteps.numel())))
            out_len = int(img_pos_for_infer_output_info["position_ids"].numel())
            return torch.zeros(out_len, x.shape[-1]), None

    class _FakeCache:
        def prepare_layer_views(self, media_tokens: int, condition_tokens: int) -> None:
            return None

    image = torch.zeros(2, 1, 4, 8)
    session = CausalSession(
        _FakeDiT(),
        features=torch.zeros(3, 4),
        tags=torch.zeros(3, dtype=torch.long),
        image=image,
        seed=42,
        ulysses=8,
    )
    session.append(torch.zeros(2, 5, 4, 8), eos=False)
    session.append(torch.zeros(2, 5, 4, 8), eos=False)
    session.predict(_FakeCache(), Window(9, 10, False), torch.zeros(2, 1, 4, 8), step=0)
    assert seen == [((0, 8), 1)]


@pytest.mark.parametrize(
    ("timestamps", "max_frames", "max_rgb_bytes", "error", "converted"),
    [
        ((0, 2, 3), 3, 32 * 32 * 3 * 3, "24 FPS timeline", [0]),
        ((0, 1, 2), 2, 32 * 32 * 3 * 3, "2-frame decode limit", [0, 1]),
        ((0, 1, 2), 3, 32 * 32 * 3 * 2, "2-frame decode limit", [0, 1]),
    ],
)
def test_read_proxy_video_validates_before_rgb_conversion(
    monkeypatch, timestamps, max_frames, max_rgb_bytes, error, converted
):
    converted_frames = []

    class _FakeFrame:
        width = height = 32

        def __init__(self, pts: int):
            self.pts = pts
            self.time_base = Fraction(1, 24)

        def to_ndarray(self, format: str) -> np.ndarray:
            assert format == "rgb24"
            converted_frames.append(self.pts)
            return np.zeros((32, 32, 3), dtype=np.uint8)

    class _FakeContainer:
        streams = SimpleNamespace(video=[SimpleNamespace(width=32, height=32, average_rate=Fraction(24, 1))])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def decode(self, stream):
            return [_FakeFrame(pts) for pts in timestamps]

    monkeypatch.setattr(av, "open", lambda path: _FakeContainer())
    monkeypatch.setattr(invoker_pipeline, "MAX_FILE_PROXY_FRAMES", max_frames)
    monkeypatch.setattr(invoker_pipeline, "MAX_FILE_PROXY_RGB_BYTES", max_rgb_bytes)
    with pytest.raises(OmniClientError, match=error):
        read_proxy_video("proxy.mp4", (32, 32))
    assert converted_frames == converted


def test_cache_only_forward_skips_final_layer_and_last_block_tail(monkeypatch):
    import vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks as h3_blocks
    import vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer as h3
    from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import (
        _FakeAttention,
        _small_od_config,
    )
    from vllm_omni.diffusion.models.taomate_h3.attention import stream_context

    class _RunnableLinear(torch.nn.Module):
        def __init__(self, *args, bias=False, params_dtype=torch.float32, **kwargs):
            super().__init__()
            if "total_num_heads" in kwargs:
                in_dim = kwargs["hidden_size"]
                self.num_heads = kwargs["total_num_heads"]
                self.num_kv_heads = kwargs["total_num_kv_heads"]
                out_dim = (self.num_heads + 2 * self.num_kv_heads) * kwargs["head_size"]
            else:
                in_dim = args[0]
                out_arg = args[1]
                out_dim = sum(out_arg) if isinstance(out_arg, list) else out_arg
            self.weight = torch.nn.Parameter(torch.randn(out_dim, in_dim, dtype=params_dtype) * 0.02)
            self.bias = torch.nn.Parameter(torch.zeros(out_dim, dtype=params_dtype)) if bias else None

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight, self.bias), None

    for name in ("ColumnParallelLinear", "RowParallelLinear"):
        monkeypatch.setattr(h3, name, _RunnableLinear)
    for name in ("ColumnParallelLinear", "RowParallelLinear", "MergedColumnParallelLinear", "QKVParallelLinear"):
        monkeypatch.setattr(h3_blocks, name, _RunnableLinear)
    monkeypatch.setattr(h3_blocks, "Attention", _FakeAttention)
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)

    config = _small_od_config()
    config.tf_model_config.update(
        {
            "num_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 2,
            "attention_head_dim": 16,
            "ffn_hidden_size": 64,
            "time_embed_hidden_size": 32,
            "adaln_out_features": 18 * 32,
            "final_adaln_out_features": 2 * 32,
        }
    )
    model = h3.MiniMaxH3DiTModel(config, diffusers_weights=False, attention_cls=InvokerRenderAttention)
    for idx, block in enumerate(model.blocks):
        block.attn.layer_name = f"blocks.{idx}.attn"
        block.attn.layer_index = idx
        block.attn.attention._with_kv_cache_dtype = lambda _meta: None
        block.attn.attention._run_local_attention = lambda q, _k, _v, _m: q

    monkeypatch.setattr(
        model.final_layer,
        "forward",
        Mock(side_effect=AssertionError("final_layer must be skipped when no outputs are requested")),
    )
    assembled: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    staged: list[int] = []
    cache = Mock()
    cache.assemble.side_effect = lambda layer_idx, _kc, _vc, km, vm: (
        assembled.setdefault(layer_idx, (km.clone(), vm.clone()))
    )
    cache.stage.side_effect = lambda layer_idx: staged.append(layer_idx)

    seq_len = 4
    empty = torch.empty(0, dtype=torch.long)
    img_ids = torch.arange(seq_len, dtype=torch.long)
    ctx = _CausalContext(
        cache=cache,
        mode=StreamMode.CLEAN_COMMIT,
        condition_rows=empty,
        media_rows=img_ids,
        seq_len=seq_len,
        media_span=(0, seq_len),
        read_history=True,
        proxy_tokens=0,
    )
    video_width = model.arch.latents_dim * 4
    model.rope.inv_freq.fill_(1)
    inputs = dict(
        x=torch.randn(1, seq_len, video_width),
        audio_x=torch.zeros(1, seq_len, model.arch.audio_latents_dim),
        img_position_ids=torch.zeros(1, seq_len, 3, dtype=torch.float64),
        unique_timesteps=torch.tensor([0.999]),
        inverse_indices=torch.zeros(seq_len, dtype=torch.long),
        update_mask=torch.empty(0, dtype=torch.float32),
        token_tags=torch.zeros(seq_len, dtype=torch.long),
        prompt_embeds=torch.zeros(0, model.arch.text_dim),
        img_pos_info={"position_ids": img_ids},
        audio_pos_info={"position_ids": empty},
        text_pos_info={"position_ids": empty},
        img_pos_for_infer_output_info={"position_ids": empty},
        packed_seq_params={
            "cu_seqlens_q": torch.tensor([0, seq_len], dtype=torch.int32),
            "max_seqlen_q": seq_len,
        },
        refiner_packed_seq_params={
            "cu_seqlens_q": torch.tensor([0], dtype=torch.int32),
            "max_seqlen_q": 0,
        },
    )
    last_attention = model.blocks[-1].attn
    with monkeypatch.context() as baseline, stream_context(ctx):
        baseline.setattr(last_attention, "can_stage_kv_only", lambda: False)
        model(**inputs)
    reference = assembled.copy()
    assert staged == [0, 1]
    assembled.clear()
    staged.clear()

    monkeypatch.setattr(
        last_attention.out_proj,
        "forward",
        Mock(side_effect=AssertionError("last block out_proj must be skipped")),
    )
    monkeypatch.setattr(
        model.blocks[-1].mlp,
        "forward",
        Mock(side_effect=AssertionError("last block mlp must be skipped")),
    )
    with stream_context(ctx):
        video_logits, audio_logits = model(**inputs)
    assert video_logits.shape == (0, video_width)
    assert audio_logits.shape == (0, model.arch.audio_latents_dim)
    assert staged == [0, 1]
    assert set(assembled) == {0, 1}
    for layer, (key, value) in assembled.items():
        torch.testing.assert_close(key, reference[layer][0], rtol=0, atol=0)
        torch.testing.assert_close(value, reference[layer][1], rtol=0, atol=0)


def test_decoder_pixel_output_false_skips_pixel_head_and_preserves_frame_counts():
    decoder = CausalVideoDecoder.__new__(CausalVideoDecoder)
    torch.nn.Module.__init__(decoder)
    decoder._pixel_output = False
    decoder._packed_fa_options = None
    decoder._compiled_ops = None
    decoder._silu_and_mul = None
    decoder.latents_mean = torch.zeros(24)
    decoder.latents_std = torch.ones(24)
    decoder.post_quant_conv = torch.nn.Identity()
    decoder.x_embedder = torch.nn.Linear(24, 8)
    decoder.register_tokens = torch.nn.Parameter(torch.zeros(1, 2, 8), requires_grad=False)
    decoder.blocks = torch.nn.ModuleList()
    decoder.rope = lambda pos: (torch.ones(1, pos.shape[1], 4), torch.zeros(1, pos.shape[1], 4))
    decoder.norm_out = Mock(side_effect=AssertionError("norm_out must be skipped when pixel_output=False"))
    decoder.proj_out = Mock(side_effect=AssertionError("proj_out must be skipped when pixel_output=False"))

    state = decoder.start()
    counts = []
    for frames, eos in ((2, False), (2, False), (2, False), (1, True)):
        out = decoder.decode(state, torch.zeros(24, frames, 1, 1), eos=eos)
        assert out.device.type == "cpu" and out.dtype == torch.uint8 and out.shape[1:] == (0, 0, 3)
        counts.append(len(out))
    assert counts == [5, 8, 5, 4]


def test_row_parallel_decoder_linear_uses_coordinator_all_reduce():
    from vllm_omni.diffusion.models.invoker_render.codec import _RowParallelDecoderLinear

    src = torch.nn.Linear(8, 4, bias=True).to(torch.bfloat16)
    x = torch.randn(2, 3, 8, dtype=torch.bfloat16)
    reduced = []

    class _FakeCoordinator:
        def all_reduce(self, tensor):
            reduced.append(tensor.dtype)
            return tensor.clone()

    rank0 = _RowParallelDecoderLinear(src, _FakeCoordinator(), 0, 2)
    rank1 = _RowParallelDecoderLinear(src, _FakeCoordinator(), 1, 2)
    out0 = rank0(x[..., :4]) - src.bias
    out1 = rank1(x[..., 4:]) - src.bias
    expected = src(x)
    assert reduced == [torch.bfloat16, torch.bfloat16]
    torch.testing.assert_close((out0 + out1 + src.bias).float(), expected.float(), rtol=2e-2, atol=2e-2)
