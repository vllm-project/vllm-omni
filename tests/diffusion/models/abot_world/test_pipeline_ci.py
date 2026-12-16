# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small CPU tests for ABot-World tensor geometry and checkpoint mapping."""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import PIL.Image
import PIL.ImageOps
import pytest
import torch

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.streaming_decode import (
    StreamingDecodeState,
    SupportsStreamingDecode,
)
from vllm_omni.diffusion.distributed.autoencoders.wan_streaming_decode import (
    WanStreamingDecoder,
    WanStreamingDecodeState,
)
from vllm_omni.diffusion.models.abot_world import pipeline_abot_world
from vllm_omni.diffusion.models.abot_world.abot_world_transformer import (
    ABotAttentionCache,
    ABotSimpleAdapter,
    ABotTransformerCache,
    ABotWorldCausalTransformer3DModel,
)
from vllm_omni.diffusion.models.abot_world.actions import (
    PREPROCESSED_CAMERA_ACTION_SCRIPT_KEY,
    parse_abot_camera_action_script,
)
from vllm_omni.diffusion.models.abot_world.fantasydecoder import (
    FantasyStreamingDecoder,
    FlashDecoder,
    FlashDecoderConfig,
    _FantasyState,
)
from vllm_omni.diffusion.models.abot_world.interaction import ABotCameraSession, ABotPromptSession
from vllm_omni.diffusion.models.abot_world.iris_text import IrisText
from vllm_omni.diffusion.models.abot_world.pipeline_abot_world import (
    ABotWorldCausalPipeline,
    _ABotRequestInputs,
    _build_shifted_flow_schedule,
    _wan_decode_cache_bytes,
    get_abot_world_pre_process_func,
)
from vllm_omni.diffusion.models.abot_world.taew2_2 import TAEW2Decoder, TAEW2DecodeState
from vllm_omni.diffusion.models.interface import SupportsInteractionApply
from vllm_omni.diffusion.offloader import sequential_backend
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec
from vllm_omni.experimental.ar_diffusion.kv_cache import ARDiffusionKVCache, ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _tiny_transformer() -> ABotWorldCausalTransformer3DModel:
    return ABotWorldCausalTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=1,
        attention_head_dim=8,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=8,
        ffn_dim=16,
        num_layers=1,
        downscale_factor_control_adapter=2,
    )


def test_action_adapter_preserves_patch_token_geometry() -> None:
    adapter = ABotSimpleAdapter(dim=8, downscale_factor=2, control_in_dim=2)
    tokens = torch.zeros(1, 3 * 4 * 4, 8)
    actions = torch.zeros(1, 2, 3, 16, 16)

    output = adapter(tokens, actions, num_frames=3, spatial_tokens=16)

    assert output.shape == tokens.shape


def test_timestep_projection_expands_framewise_values_to_tokens() -> None:
    model = _tiny_transformer()
    temb, projection = model._timestep_embeddings(
        torch.tensor([[0.0, 500.0, 500.0]]),
        batch_size=1,
        frames=3,
        dtype=torch.float32,
    )

    assert temb.shape == (1, 3, 8)
    assert projection.shape == (1, 3, 6, 8)
    assert not torch.equal(projection[:, 0], projection[:, 1])


def test_temporal_rope_supports_the_35th_three_frame_tick() -> None:
    model = _tiny_transformer()

    cosine, sine = model._rotary_embedding(
        frames=3,
        height=2,
        width=2,
        start_frame=34 * 3,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    assert cosine.shape == sine.shape == (12, 4)


def test_unknown_checkpoint_weight_is_rejected() -> None:
    model = _tiny_transformer()

    with pytest.raises(KeyError, match="Unexpected ABot model weight"):
        model.load_weights([("model.not_a_real_parameter", torch.zeros(1))])


def test_official_generator_prefix_is_normalized() -> None:
    model = _tiny_transformer()
    weight = torch.ones_like(model.blocks[0].norm3.weight)

    loaded = model.load_weights([("generator.model.blocks.0.norm3.weight", weight)])

    assert "blocks.0.norm3.weight" in loaded
    assert torch.equal(model.blocks[0].norm3.weight, weight)


@pytest.mark.parametrize("backend", ["taew2_2", "fantasydecoder"])
def test_realtime_vae_decode_keeps_state_across_chunks(backend) -> None:
    class Decoder:
        dtype = torch.float32

        def new_decode_state(self, session_id):
            return StreamingDecodeState(session_id)

        def decode_chunk(self, latents, state):
            torch.testing.assert_close(latents, chunk)
            history = state.frames_decoded
            frames = 9 if not state.started else 12
            output = latents.new_full((*latents.shape[:2], frames, *latents.shape[3:]), history / 10)
            state.frames_decoded += latents.shape[2]
            return output

    vae = Decoder()
    pipeline = SimpleNamespace(vae=vae, _streaming_decoder=vae, _vae_backend=backend)
    chunk = torch.randn(1, 48, 3, 2, 2)

    first, cache = ABotWorldCausalPipeline._decode_realtime_chunk(pipeline, chunk, None)
    continued, _ = ABotWorldCausalPipeline._decode_realtime_chunk(pipeline, chunk, cache)
    restarted, _ = ABotWorldCausalPipeline._decode_realtime_chunk(pipeline, chunk, None)

    assert first.shape[2] == restarted.shape[2] == 9
    assert continued.shape[2] == 12
    assert continued[:, :, 0].eq(0.3).all()
    assert restarted[:, :, 0].eq(0).all()


def test_fantasy_decoder_group_must_divide_ar_block(monkeypatch, tmp_path) -> None:
    for name in ("_load_text_encoder", "_load_vae"):
        monkeypatch.setattr(ABotWorldCausalPipeline, name, Mock(return_value=torch.nn.Identity()))
    monkeypatch.setattr(pipeline_abot_world, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(pipeline_abot_world, "_validate_local_model_files", Mock())
    monkeypatch.setattr(pipeline_abot_world.AutoTokenizer, "from_pretrained", Mock())
    monkeypatch.setattr(
        pipeline_abot_world, "FantasyStreamingDecoder", Mock(return_value=SimpleNamespace(group_size=2))
    )
    config = OmniDiffusionConfig(model=str(tmp_path), model_config={"abot_vae": "fantasydecoder"}, enforce_eager=True)

    with pytest.raises(ValueError, match="latent_chunk_size must divide"):
        ABotWorldCausalPipeline(od_config=config)


def test_fantasy_decoder_offloads_wan_after_encoding(monkeypatch) -> None:
    latent = torch.ones(1, 48, 1, 2, 2)
    encoder = Mock(dtype=torch.float32, config=SimpleNamespace(latents_mean=None, latents_std=None))
    encoder.encode.return_value = SimpleNamespace(latents=latent)
    pipeline = _bare_pipeline(
        device=torch.device("cpu"),
        vae_encoder=encoder,
        _vae_backend="fantasydecoder",
        transformer=SimpleNamespace(config=SimpleNamespace(in_channels=48, use_relative_rope=True)),
    )
    empty_cache = Mock()
    monkeypatch.setattr(torch.accelerator, "empty_cache", empty_cache)

    result = pipeline._encode_first_frame(torch.zeros(3, 32, 32), 32, 32, torch.float32)

    torch.testing.assert_close(result, latent)
    assert encoder.to.call_args_list == [call(pipeline.device), call("cpu")]
    assert empty_cache.call_count == 1


@pytest.mark.parametrize("backend", ["taew2_2", "fantasydecoder"])
def test_encode_condition_images_offloads_wan_encoder_once_for_5_references(monkeypatch, backend) -> None:
    latent = torch.ones(1, 48, 1, 2, 2)
    encoder = Mock(dtype=torch.float32, config=SimpleNamespace(latents_mean=None, latents_std=None))
    encoder.encode.return_value = SimpleNamespace(latents=latent)
    pipeline = _bare_pipeline(
        device=torch.device("cpu"),
        vae_encoder=encoder,
        _vae_backend=backend,
        vae_scale_factor_spatial=16,
        transformer=SimpleNamespace(config=SimpleNamespace(in_channels=48, use_relative_rope=True)),
    )
    empty_cache = Mock()
    monkeypatch.setattr(torch.accelerator, "empty_cache", empty_cache)
    refs = tuple(torch.zeros(3, 32, 32) for _ in range(5))
    inputs = SimpleNamespace(image=torch.zeros(3, 32, 32), height=32, width=32, reference_images=refs)

    first_frame, ref_kwargs = pipeline._encode_condition_images(inputs, torch.float32, relative=True)

    torch.testing.assert_close(first_frame, latent)
    assert ref_kwargs["ref_latents"].shape == (1, 5, 48, 1, 2, 2)
    assert ref_kwargs["ref_mask"].tolist() == [[1.0, 1.0, 1.0, 1.0, 1.0]]
    # All 6 encodes share a single GPU transfer, a single CPU offload, and a single empty_cache() call.
    assert encoder.to.call_args_list == [call(pipeline.device), call("cpu")]
    assert empty_cache.call_count == 1
    assert encoder.encode.call_count == 6


def test_realtime_decode_chunk_with_tiny_fantasydecoder(tmp_path) -> None:
    """Exercise a real tiny FantasyStreamingDecoder through _decode_realtime_chunk without Wan stats."""
    cfg = FlashDecoderConfig(dim=32, depth=1, refinement_depth=1, num_heads=2, num_kv_heads=1, window_frames=1)
    ckpt = tmp_path / "model.pt"
    torch.save(
        {"config": {"model": vars(cfg), "training": {"latent_chunk_size": 3}}, "model": FlashDecoder(cfg).state_dict()},
        ckpt,
    )
    decoder = FantasyStreamingDecoder(str(ckpt), torch.float32)
    pipeline = _bare_pipeline(
        vae=decoder,
        _streaming_decoder=decoder,
        _vae_backend="fantasydecoder",
        vae_encoder=SimpleNamespace(config=SimpleNamespace(latents_mean=[99.0] * 48, latents_std=[99.0] * 48)),
    )
    z = torch.randn(1, 48, 7, 2, 2, generator=torch.Generator().manual_seed(91))
    first, second = z.split((4, 3), dim=2)

    out_first, state = ABotWorldCausalPipeline._decode_realtime_chunk(pipeline, first, None)
    out_second, state = ABotWorldCausalPipeline._decode_realtime_chunk(pipeline, second, state)

    ref_state = decoder.new_decode_state("ref")
    ref_first = decoder.decode_chunk(first, ref_state)
    ref_second = decoder.decode_chunk(second, ref_state)
    assert out_first.shape == (1, 3, 13, 32, 32)
    assert out_second.shape == (1, 3, 12, 32, 32)
    torch.testing.assert_close(out_first, ref_first, rtol=0, atol=0)
    torch.testing.assert_close(out_second, ref_second, rtol=0, atol=0)
    assert state.frames_decoded == 7 and state.chunks_decoded == 2


@pytest.mark.parametrize(("backend", "vae_cache_bytes"), [("taew2_2", 17_891_328), ("fantasydecoder", 4096)])
def test_ar_diffusion_spec_reserves_persistent_vae_state(monkeypatch, backend, vae_cache_bytes) -> None:
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.abot_world.pipeline_abot_world.get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    cache_budget = (
        Mock(return_value=vae_cache_bytes) if backend == "fantasydecoder" else TAEW2Decoder.persistent_state_bytes
    )
    pipeline = SimpleNamespace(
        transformer=SimpleNamespace(
            config=SimpleNamespace(
                patch_size=(1, 2, 2),
                num_attention_heads=1,
                out_channels=48,
                num_layers=1,
                attention_head_dim=8,
                text_dim=4096,
                use_relative_rope=False,
                local_attn_size=7,
            ),
            dtype=torch.bfloat16,
        ),
        vae=SimpleNamespace(dtype=torch.bfloat16, persistent_state_bytes=cache_budget),
        _vae_backend=backend,
        vae_scale_factor_spatial=16,
        vae_scale_factor_temporal=4,
        _ar_height=512,
        _ar_width=832,
        _num_frame_per_block=3,
        _AR_BRANCH="main",
        _AR_TEXT_CACHE="text",
    )

    spec = ABotWorldCausalPipeline.ar_diffusion_kv_cache_spec(pipeline)

    assert spec.window_frames == 7
    if backend == "fantasydecoder":
        cache_budget.assert_called_once_with(32, 52, torch.bfloat16)
    else:
        assert TAEW2Decoder.persistent_state_bytes(32, 52, torch.bfloat16) == vae_cache_bytes
    assert (
        spec.model_owned_state_bytes_per_session
        == 4_792_320 + vae_cache_bytes + 512 * 4096 * 2 + 32 * 3 * 512 * 832 * 2
    )


def test_stepwise_camera_script_has_one_three_frame_action_block_per_chunk() -> None:
    script = parse_abot_camera_action_script([[["w"], [], ["d"]], [[], ["i"], []]])

    assert script == ((("w",), (), ("d",)), ((), ("i",), ()))
    assert ABotWorldCausalPipeline.supports_step_execution is True


@pytest.mark.parametrize("backend", ["wan", "taew2_2"])
def test_streaming_decode_matches_whole_clip_and_isolates_sessions(backend, monkeypatch) -> None:
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d, WanDecoder3d

    decoder: SupportsStreamingDecode
    if backend == "wan":
        module = WanDecoder3d(
            dim=4,
            z_dim=48,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            temperal_upsample=[True, True, False],
            out_channels=12,
            is_residual=True,
        ).eval()
        vae = SimpleNamespace(
            decoder=module,
            post_quant_conv=torch.nn.Identity(),
            config=SimpleNamespace(patch_size=2),
            _cached_conv_counts={"decoder": sum(isinstance(m, WanCausalConv3d) for m in module.modules())},
        )
        decoder = WanStreamingDecoder(vae)
        # Simulate the GPU case: BF16 weights do not imply BF16 feature caches.
        budget = _wan_decode_cache_bytes(module, 2, 2, torch.bfloat16)
    else:
        monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {})
        monkeypatch.setattr(torch.nn.Sequential, "load_state_dict", lambda *args, **kwargs: None)
        decoder = TAEW2Decoder("unused", torch.float32)
        budget = decoder.persistent_state_bytes(2, 2, torch.float32)

    latent = torch.randn(1, 48, 6, 2, 2, generator=torch.Generator().manual_seed(42))
    a, b = decoder.new_decode_state("a"), decoder.new_decode_state("b")
    assert isinstance(decoder, SupportsStreamingDecode)
    foreign: StreamingDecodeState
    if backend == "wan":
        assert isinstance(a, WanStreamingDecodeState)
        foreign = TAEW2DecodeState("foreign", memory=[None] * len(a.feat_map))
    else:
        assert isinstance(a, TAEW2DecodeState)
        foreign = WanStreamingDecodeState("foreign", feat_map=[None] * len(a.memory))
    with pytest.raises(ValueError, match="decoder state|Decoder state"):
        decoder.decode_chunk(latent=latent[:, :, :3], state=foreign)
    assert not foreign.started
    with torch.inference_mode():
        first = decoder.decode_chunk(latent=latent[:, :, :3], state=a)
        other = decoder.decode_chunk(-latent[:, :, :3], b)
        second = decoder.decode_chunk(latent[:, :, 3:], a)
        whole_state = decoder.new_decode_state("whole")
        whole = decoder.decode_chunk(latent, whole_state)
    assert first.shape == other.shape == (1, 3, 9, 32, 32)
    assert second.shape == (1, 3, 12, 32, 32)
    assert torch.equal(torch.cat([first, second], dim=2), whole)
    assert 0 < a.nbytes() <= budget
    assert a.nbytes() == b.nbytes() == whole_state.nbytes()
    assert a.nbytes_by_device() == {"cpu": a.nbytes()}
    assert {tensor.data_ptr() for tensor in a._cached_tensors()}.isdisjoint(
        tensor.data_ptr() for tensor in b._cached_tensors()
    )
    decoder.release(a)
    assert a.nbytes() == 0 and not a.started
    assert b.nbytes() > 0


@pytest.mark.parametrize("backend", ["taew2_2", "fantasydecoder"])
def test_decode_failure_releases_partial_session_cache(backend) -> None:
    if backend == "taew2_2":
        state: StreamingDecodeState = TAEW2DecodeState("failed", memory=[torch.ones(2)], frames_decoded=3)
    else:
        state = _FantasyState("failed", feat_map=[torch.ones(2)], frames_decoded=3)

    class Decoder:
        def decode_chunk(self, latent, cache):
            if isinstance(cache, TAEW2DecodeState):
                cache.memory[0] = torch.ones(4)
            else:
                cache.feat_map[0] = torch.ones(4)
            raise RuntimeError("decode failed")

    pipeline = SimpleNamespace(
        _streaming_decoder=Decoder(),
        _vae_backend=backend,
        vae=SimpleNamespace(dtype=torch.float32),
    )
    with pytest.raises(RuntimeError, match="decode failed"):
        ABotWorldCausalPipeline._decode_realtime_chunk(pipeline, torch.zeros(1, 48, 3, 2, 2), state)
    assert state.nbytes() == 0


def test_fantasydecoder_benchmark_wan_preprocessing_matches_pipeline() -> None:
    """Replay Wan preprocessing must hand the exact same BF16 tensor to the decoder as serving."""
    from benchmarks.diffusion.abot_fantasydecoder import make_wan_stats, prepare_wan_chunk

    gen = torch.Generator().manual_seed(123)
    z_fp32 = torch.randn(1, 48, 7, 2, 3, generator=gen, dtype=torch.float32)
    mean_vals = torch.randn(48, generator=gen, dtype=torch.float32).tolist()
    std_vals = (torch.rand(48, generator=gen, dtype=torch.float32) + 0.5).tolist()

    captured: list[torch.Tensor] = []

    class CaptureDecoder:
        def decode_chunk(self, latent, cache):
            captured.append(latent.clone())
            return torch.zeros(1, 3, 1, 16, 16)

    pipeline = _bare_pipeline(
        _streaming_decoder=CaptureDecoder(),
        _vae_backend="wan",
        vae=SimpleNamespace(dtype=torch.bfloat16),
        vae_encoder=SimpleNamespace(config=SimpleNamespace(latents_mean=mean_vals, latents_std=std_vals)),
    )
    ABotWorldCausalPipeline._decode_realtime_chunk(pipeline, z_fp32, StreamingDecodeState("capture"))
    assert len(captured) == 1
    assert captured[0].dtype == torch.bfloat16

    stats = make_wan_stats(mean_vals, std_vals, device=z_fp32.device, dtype=z_fp32.dtype)
    bench_input = prepare_wan_chunk(z_fp32, stats, torch.bfloat16)
    assert torch.equal(bench_input, captured[0])


def test_session_close_releases_decode_state_without_touching_other_session() -> None:
    a = TAEW2DecodeState("a", memory=[torch.ones(2)], frames_decoded=3)
    b = TAEW2DecodeState("b", memory=[torch.ones(2)], frames_decoded=3)
    pipeline = SimpleNamespace(_streaming_decode_states={"a": a, "b": b})
    ABotWorldCausalPipeline.close_ar_diffusion_session(pipeline, "a")
    ABotWorldCausalPipeline.close_ar_diffusion_session(pipeline, "a")
    assert a.nbytes() == 0 and b.nbytes() > 0
    assert list(pipeline._streaming_decode_states) == ["b"]


def test_pipeline_exposes_the_chunk_boundary_interaction_contract() -> None:
    assert issubclass(ABotWorldCausalPipeline, SupportsInteractionApply)


def _bare_pipeline(**attributes) -> ABotWorldCausalPipeline:
    """A real pipeline instance without checkpoint loading."""
    pipeline = ABotWorldCausalPipeline.__new__(ABotWorldCausalPipeline)
    torch.nn.Module.__init__(pipeline)
    for name, value in attributes.items():
        setattr(pipeline, name, value)
    return pipeline


@pytest.mark.parametrize(
    ("relative", "chunk_index", "fps", "expected"),
    [
        (False, 0, None, (9, 9.0)),
        (False, 1, None, (12, 12.0)),
        (False, 1, 16, (12, 16.0)),
        (True, 0, None, (13, 13.0)),
        (True, 1, None, (12, 12.0)),
    ],
)
def test_peek_chunk_media_reports_the_opening_and_steady_chunk_lengths(relative, chunk_index, fps, expected) -> None:
    pipeline = _bare_pipeline(
        _num_frame_per_block=3,
        vae_scale_factor_temporal=4,
        transformer=SimpleNamespace(config=SimpleNamespace(use_relative_rope=relative)),
    )
    state = StepRequestState(request_id="r", sampling=OmniDiffusionSamplingParams(fps=fps), chunk_index=chunk_index)

    media = pipeline.peek_chunk_media(state)

    assert (media.num_media_frames, media.fps, media.num_latent_frames) == (*expected, 3)


_NO_SESSION = object()
_SCRIPT = (((), (), ()), (("d",), (), ()))


def _stepwise_pipeline(seen: list) -> ABotWorldCausalPipeline:
    pipeline = _bare_pipeline(
        transformer=_tiny_transformer(),
        vae_scale_factor_spatial=16,
        device=torch.device("cpu"),
    )

    def build_action_tensor(actions, *args):
        seen.append(actions)
        return torch.zeros(1)

    pipeline._build_action_tensor = build_action_tensor
    pipeline._ar_text_caches = lambda *args, **kwargs: []
    return pipeline


def _stepwise_state(*, script=None, live=_NO_SESSION) -> StepRequestState:
    inputs = _ABotRequestInputs(
        prompt="p",
        image=torch.zeros(3, 32, 32),
        reference_images=None,
        camera_action_script=script,
        height=32,
        width=32,
        num_frames=33,
        num_latent_frames=9,
        num_frame_per_block=3,
        output_type="pil",
        max_sequence_length=512,
        flow_shift=5.0,
        generator=torch.Generator().manual_seed(0),
    )
    state = StepRequestState(
        request_id="r",
        sampling=OmniDiffusionSamplingParams(),
        prompt_embeds=torch.zeros(1, 1, 16),
        chunk_index=1,
        total_chunks=3,
        chunk_num_steps=4,
        extra={"inputs": inputs, "dtype": torch.float32, "schedule": ((1000, 1.0), (750, 0.75))},
    )
    if live is not _NO_SESSION:
        state.interaction_sessions["camera"] = ABotCameraSession(chunk_actions=live)
    return state


@pytest.mark.parametrize(
    ("script", "live", "expected"),
    [
        (None, _NO_SESSION, None),
        (None, None, None),
        (None, (("w",), (), ()), (("w",), (), ())),
        (_SCRIPT, _NO_SESSION, _SCRIPT[1]),
        (_SCRIPT, None, _SCRIPT[1]),
    ],
)
def test_next_chunk_takes_live_or_scripted_actions(script, live, expected) -> None:
    seen: list = []
    state = _stepwise_state(script=script, live=live)

    _stepwise_pipeline(seen).prepare_next_chunk(state)

    assert seen == [expected]
    assert state.extra["start_frame"] == 3
    assert state.latents.shape == (1, 4, 3, 2, 2)


def test_next_chunk_rejects_live_actions_for_a_scripted_request() -> None:
    state = _stepwise_state(script=_SCRIPT, live=(("w",), (), ()))
    with pytest.raises(ValueError, match="camera_action_script"):
        _stepwise_pipeline([]).prepare_next_chunk(state)


def test_finished_rollout_prepares_no_further_chunk() -> None:
    seen: list = []
    state = _stepwise_state()
    state.chunk_index = state.total_chunks

    _stepwise_pipeline(seen).prepare_next_chunk(state)

    assert seen == [] and state.latents is None


def test_request_mode_rejects_ar_diffusion_session_binding() -> None:
    pipeline = _bare_pipeline(_ar_diffusion_kv_state=object())
    request = OmniDiffusionRequest(prompt="p", sampling_params=OmniDiffusionSamplingParams(), request_id="r")
    with pytest.raises(ValueError, match="enable step execution"):
        pipeline.forward(DiffusionRequestBatch(requests=[request]))


class _RecordingTextCache:
    """Stands in for the runner-owned KV state; records where projection ran."""

    def __init__(self, moves: list) -> None:
        self._moves = moves
        self.moves_at_projection: list = []
        self._layers: list = []

    def is_cross_attention_populated(self, kv_branch: str, cache_name: str) -> bool:
        return bool(self._layers)

    def populate_cross_attention(self, kv_branch: str, cache_name: str, layer_kv) -> None:
        self._layers = [{"k": key, "v": value} for key, value in layer_kv]
        self.moves_at_projection = list(self._moves)

    def get_cross_attention_kv(self, kv_branch: str, cache_name: str) -> list:
        return self._layers


@pytest.mark.parametrize("module_offload", [True, False])
def test_text_cache_projection_activates_the_offloaded_transformer(monkeypatch, module_offload) -> None:
    transformer = _tiny_transformer()
    text_encoder = torch.nn.Linear(2, 2)
    names = {id(transformer): "transformer", id(text_encoder): "text_encoder"}
    moves: list = []

    def move_params(module, target_device, **kwargs):
        moves.append((names[id(module)], target_device.type))
        return False

    monkeypatch.setattr(sequential_backend.SequentialOffloadHook, "_move_params", staticmethod(move_params))
    monkeypatch.setattr(sequential_backend.current_omni_platform, "synchronize", lambda: None)
    monkeypatch.setattr(sequential_backend.current_omni_platform, "get_free_memory", lambda: 0)
    sequential_backend.apply_sequential_offload(
        dit_modules=[transformer],
        encoder_modules=[text_encoder],
        device=torch.device("cuda:0"),
        pin_memory=False,
    )
    cache = _RecordingTextCache(moves)
    pipeline = _bare_pipeline(transformer=transformer, _ar_diffusion_kv_state=cache, _module_offload=module_offload)

    caches = pipeline._ar_text_caches(torch.zeros(1, 4, 16))

    assert len(caches) == 1
    if module_offload:
        assert cache.moves_at_projection == [("text_encoder", "cpu"), ("transformer", "cuda")]
        assert moves[2:] == [("transformer", "cpu")]
    else:
        assert moves == []


class _WordTokenizer:
    """One id per word plus EOS, padded with zeros like the UMT5 tokenizer."""

    def __call__(self, texts, *, max_length, **kwargs):
        words = texts[0].split()[: max_length - 1]
        ids = torch.zeros(1, max_length, dtype=torch.long)
        ids[0, : len(words) + 1] = torch.tensor([len(word) + 1 for word in words] + [1])
        return SimpleNamespace(input_ids=ids, attention_mask=(ids > 0).long())


def _text_encoder(input_ids, attention_mask):
    return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1).expand(-1, -1, 2))


@pytest.mark.parametrize(("relative", "eos_at"), [(False, [3]), (True, [3, 384])])
def test_iris_prompt_is_a_global_row_and_an_empty_local_row(relative: bool, eos_at: list[int]) -> None:
    pipeline = _bare_pipeline(
        transformer=SimpleNamespace(config=SimpleNamespace(use_relative_rope=relative)),
        tokenizer=_WordTokenizer(),
        text_encoder=_text_encoder,
        device=torch.device("cpu"),
    )

    embeds = pipeline.encode_prompt("a red  car", max_sequence_length=512, dtype=torch.float32)

    assert embeds.shape == (1, 512, 2)
    assert embeds[0, :3, 0].tolist() == [2.0, 4.0, 4.0]
    assert torch.nonzero(embeds[0, :, 0] == 1.0).flatten().tolist() == eos_at
    assert int(torch.count_nonzero(embeds[0, :, 0])) == 3 + len(eos_at)


@pytest.mark.parametrize("model_type", ["ti2v", "ci2v"])
def test_native_abot_checkpoint_resolves_without_a_pipeline_index(tmp_path, model_type: str) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"_class_name": "CausalWanModel", "model_type": model_type}))
    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name="ABotWorldCausalPipeline")

    config.enrich_config()

    assert config.model_class_name == "ABotWorldCausalPipeline"


def _relative_transformer() -> ABotWorldCausalTransformer3DModel:
    model = ABotWorldCausalTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=1,
        attention_head_dim=8,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=8,
        ffn_dim=16,
        num_layers=1,
        downscale_factor_control_adapter=2,
        use_relative_rope=True,
        local_attn_size=7,
    )
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    for block in model.blocks:
        rope = block.self_attn.rotary_embedding
        rope._forward_method = rope.forward_native
    return model.eval()


def test_relative_rope_rollout_stays_finite_past_the_window_and_keeps_reference_sink() -> None:
    model = _relative_transformer()
    refs = torch.randn(1, 2, 4, 1, 4, 4)
    mask = torch.tensor([[1.0, 0.0]])
    ref_tokens = 2 * 4
    cache = model.allocate_cache(
        batch_size=1,
        latent_height=4,
        latent_width=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
        ref_tokens=ref_tokens,
    )
    text = torch.randn(1, 5, 16)

    def call(frames: int, start: int, t: float, commit: bool) -> torch.Tensor:
        return model(
            torch.randn(1, 4, frames, 4, 4),
            torch.full((1, frames), t),
            text,
            cache=cache,
            start_frame=start,
            update_cache=commit,
            ref_latents=refs,
            ref_mask=mask,
        )

    with torch.no_grad():
        assert call(1, 0, 0.0, True).shape == (1, 4, 1, 4, 4)
        sink = cache.self_attention[0].key[:, :ref_tokens].clone()
        for block in range(6):
            start = 1 + 3 * block
            assert torch.isfinite(call(3, start, 500.0, False)).all()
            assert torch.isfinite(call(3, start, 0.0, True)).all()

    assert torch.equal(cache.self_attention[0].key[:, :ref_tokens], sink)


def test_masked_reference_slot_contributes_no_tokens() -> None:
    model = _relative_transformer()
    refs = torch.randn(1, 2, 4, 1, 4, 4)

    tokens = model._ref_tokens(refs, torch.tensor([[1.0, 0.0]]))

    assert tokens.shape[1] == 2 * 4
    assert tokens[:, :4].abs().sum() > 0
    assert torch.count_nonzero(tokens[:, 4:]) == 0


def _request_batch(
    *,
    num_frames: int | None,
    refs: tuple | None,
    output_type: str = "np",
    script: tuple | None = None,
    size: tuple[int, int] | tuple[None, None] = (704, 1280),
) -> DiffusionRequestBatch:
    mm_data = {"image": torch.zeros(3, 64, 64), "reference_images": refs}
    sampling = OmniDiffusionSamplingParams(
        height=size[0],
        width=size[1],
        num_frames=num_frames,
        output_type=output_type,
        generator=torch.Generator(),
        extra_args={PREPROCESSED_CAMERA_ACTION_SCRIPT_KEY: script},
    )
    request = OmniDiffusionRequest(
        prompt={"prompt": "p", "multi_modal_data": mm_data}, sampling_params=sampling, request_id="r"
    )
    return DiffusionRequestBatch(requests=[request])


def _parse(
    pipeline: ABotWorldCausalPipeline,
    *,
    num_frames: int | None,
    refs: tuple | None,
    output_type: str = "np",
    script: tuple | None = None,
) -> _ABotRequestInputs:
    return pipeline._parse_request(
        _request_batch(num_frames=num_frames, refs=refs, output_type=output_type, script=script)
    )


def _parsing_pipeline(*, relative: bool) -> ABotWorldCausalPipeline:
    config = SimpleNamespace(patch_size=(1, 2, 2), use_relative_rope=relative)
    return _bare_pipeline(
        transformer=SimpleNamespace(config=config),
        od_config=SimpleNamespace(),
        vae_scale_factor_spatial=16,
        vae_scale_factor_temporal=4,
        _num_frame_per_block=3,
    )


def test_reference_images_need_a_relative_rope_checkpoint() -> None:
    refs = (torch.zeros(3, 8, 8),)

    with pytest.raises(NotImplementedError, match="Iris"):
        _parse(_parsing_pipeline(relative=False), num_frames=9, refs=refs)

    assert _parse(_parsing_pipeline(relative=True), num_frames=13, refs=refs).reference_images == refs


@pytest.mark.parametrize(("num_frames", "ok"), [(13, True), (25, True), (9, False), (5, False)])
def test_relative_rope_prefills_one_frame_then_whole_blocks(num_frames: int, ok: bool) -> None:
    pipeline = _parsing_pipeline(relative=True)

    if ok:
        assert _parse(pipeline, num_frames=num_frames, refs=None).num_latent_frames == (num_frames - 1) // 4 + 1
    else:
        with pytest.raises(ValueError, match="generated latent frames"):
            _parse(pipeline, num_frames=num_frames, refs=None)


@pytest.mark.parametrize("num_frames", [None, OmniDiffusionSamplingParams().num_frames])
@pytest.mark.parametrize(("relative", "expected"), [(False, (9, 512, 832)), (True, (13, 704, 1280))])
def test_default_frame_count_and_geometry_follow_the_checkpoint(
    num_frames: int | None, relative: bool, expected: tuple[int, int, int]
) -> None:
    batch = _request_batch(num_frames=num_frames, refs=None, size=(None, None))
    parsed = _parsing_pipeline(relative=relative)._parse_request(batch)

    assert (parsed.num_frames, parsed.height, parsed.width) == expected


@pytest.mark.parametrize(("relative", "num_frames"), [(False, 21), (True, 25)])
def test_camera_action_script_needs_one_chunk_per_generated_chunk(relative: bool, num_frames: int) -> None:
    with pytest.raises(ValueError, match="one action chunk per generated chunk"):
        _parse(_parsing_pipeline(relative=relative), num_frames=num_frames, refs=None, script=_SCRIPT[:1])


class _NoOpTransformer:
    dtype = torch.float32

    def __init__(self, relative: bool) -> None:
        self.config = SimpleNamespace(patch_size=(1, 2, 2), use_relative_rope=relative, out_channels=4)

    def allocate_cache(self, **kwargs) -> None:
        return None

    def __call__(self, **kwargs) -> None:
        return None


@pytest.mark.parametrize(("relative", "num_frames", "prefill"), [(False, 21, []), (True, 25, [((("w",),), 1)])])
def test_request_mode_conditions_the_prefill_and_every_block_on_the_script(
    relative: bool, num_frames: int, prefill: list
) -> None:
    script = ((("w",), (), ()), (("d",), (), ()))
    built: list = []
    pipeline = _parsing_pipeline(relative=relative)
    pipeline.transformer = _NoOpTransformer(relative)
    pipeline._ar_diffusion_kv_state = None
    pipeline.device = torch.device("cpu")

    def build_action_tensor(actions, frames, *args):
        built.append((actions, frames))
        return torch.zeros(1)

    pipeline._build_action_tensor = build_action_tensor
    pipeline.encode_prompt = lambda *args, **kwargs: torch.zeros(1, 1, 16)
    pipeline._encode_first_frame = lambda *args, **kwargs: torch.zeros(1, 4, 1, 44, 80)
    pipeline._encode_references = lambda *args: {}
    pipeline._draw_noise = lambda shape, generator: torch.zeros(shape)
    pipeline._generate_block = lambda **kwargs: torch.zeros(1, 4, 3, 44, 80)
    pipeline.progress_bar = lambda total: contextlib.nullcontext()

    pipeline.forward(_request_batch(num_frames=num_frames, refs=None, output_type="latent", script=script))

    assert built == [*prefill, (script[0], 3), (script[1], 3)]


@pytest.mark.parametrize("relative", [False, True])
def test_offline_frame_cap_applies_only_to_pixel_decode(relative: bool) -> None:
    pipeline = _parsing_pipeline(relative=relative)
    num_frames = 121 if relative else 129

    assert _parse(pipeline, num_frames=num_frames, refs=None, output_type="latent").num_frames == num_frames
    with pytest.raises(ValueError, match="when decoding to pixels"):
        _parse(pipeline, num_frames=num_frames, refs=None)


@pytest.mark.parametrize(
    ("filled", "mask"), [((1, 1), [1.0, 1.0, 0.0, 0.0, 0.0]), ((0, 1, 0, 1), [0.0, 1.0, 0.0, 1.0, 0.0])]
)
def test_reference_slots_are_positional_and_unfilled_ones_are_zero_and_masked(filled, mask) -> None:
    pipeline = _bare_pipeline(
        transformer=SimpleNamespace(config=SimpleNamespace(in_channels=4)),
        vae_scale_factor_spatial=16,
        device=torch.device("cpu"),
    )
    pipeline._encode_first_frame = lambda image, height, width, dtype: torch.ones(1, 4, 1, 32, 32, dtype=dtype)

    encoded = pipeline._encode_references(tuple(torch.zeros(3, 8, 8) if f else None for f in filled), torch.float32)

    assert encoded["ref_mask"].tolist() == [mask]
    assert encoded["ref_latents"].shape[:3] == (1, 5, 4)
    assert encoded["ref_latents"][:, [m == 0.0 for m in mask]].abs().sum() == 0


def test_pre_process_keeps_a_none_placeholder_in_its_slot() -> None:
    pre_process = get_abot_world_pre_process_func(SimpleNamespace())
    image = PIL.Image.new("RGB", (8, 8))
    request = OmniDiffusionRequest(
        prompt={"prompt": "p", "multi_modal_data": {"image": image, "reference_images": [None, image]}},
        sampling_params=OmniDiffusionSamplingParams(),
        request_id="r",
    )

    refs = pre_process(request).prompt["multi_modal_data"]["reference_images"]

    assert refs[0] is None and isinstance(refs[1], PIL.Image.Image)


def test_iris_source_frame_is_preprocessed_as_the_official_stream() -> None:
    image = PIL.Image.fromarray(np.random.default_rng(0).integers(0, 256, (40, 60, 3), dtype=np.uint8))
    pipeline = _bare_pipeline(
        transformer=SimpleNamespace(config=SimpleNamespace(use_relative_rope=True)), device=torch.device("cpu")
    )

    source = pipeline._prepare_image_tensor(image, height=16, width=32, source=True)

    fitted = PIL.ImageOps.fit(image, (32, 16), method=PIL.Image.BICUBIC, centering=(0.5, 0.5))
    official = torch.from_numpy(np.array(fitted, dtype=np.uint8)).permute(2, 0, 1).unsqueeze(0)
    official = official.to(dtype=torch.bfloat16).mul_(2.0 / 255.0).sub_(1.0)
    assert torch.equal(source, official.float())
    assert not torch.equal(pipeline._prepare_image_tensor(image, height=16, width=32), source)


@pytest.mark.parametrize(
    ("script", "live", "expected"),
    [
        (None, (("w",), (), ()), (("w",), (), ())),
        (_SCRIPT, _NO_SESSION, _SCRIPT[0]),
        (None, _NO_SESSION, None),
    ],
)
def test_source_frame_is_prefilled_once_with_the_first_chunks_actions(script, live, expected) -> None:
    pipeline = _bare_pipeline(
        transformer=SimpleNamespace(config=SimpleNamespace(use_relative_rope=True, out_channels=4)),
        vae_scale_factor_spatial=16,
        device=torch.device("cpu"),
    )
    prefilled: list = []
    pipeline._prefill_source_frame = lambda state, caches, actions: prefilled.append(actions)
    pipeline._build_action_tensor = lambda *args: torch.zeros(1)
    pipeline._ar_text_caches = lambda *args, **kwargs: []
    pipeline._ar_reference_caches = lambda: []
    state = _stepwise_state(script=script, live=live)
    state.extra["iris_text"] = IrisText(global_prompt="")
    state.chunk_index = 0

    pipeline.prepare_next_chunk(state)
    state.chunk_index = 1
    pipeline.prepare_next_chunk(state)

    assert prefilled == [expected]


def test_iris_noise_is_the_official_bf16_frame_major_draw() -> None:
    iris = _bare_pipeline(transformer=SimpleNamespace(config=SimpleNamespace(use_relative_rope=True)))
    iris.device = torch.device("cpu")
    shape = (1, 6, 3, 4, 5)

    drawn = iris._draw_noise(shape, torch.Generator().manual_seed(7))

    official = torch.randn((1, 3, 6, 4, 5), generator=torch.Generator().manual_seed(7), dtype=torch.bfloat16)
    assert drawn.dtype == torch.float32
    assert torch.equal(drawn, official.permute(0, 2, 1, 3, 4).float())

    v0 = _bare_pipeline(transformer=SimpleNamespace(config=SimpleNamespace(use_relative_rope=False)))
    v0.device = torch.device("cpu")
    assert torch.equal(
        v0._draw_noise(shape, torch.Generator().manual_seed(7)),
        torch.randn(shape, generator=torch.Generator().manual_seed(7)),
    )


_REF_TOKENS = 2 * 4


def _relative_kv_state(model: ABotWorldCausalTransformer3DModel, *, text_tokens: int = 5) -> ARDiffusionKVState:
    kv = ARDiffusionKVCache(
        ARDiffusionKVConfig(enable=True, chunk_size=4, window_chunks=7, sink_chunks=0),
        num_layers=1,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
        block_size=4,
        max_model_len=4096,
        available_bytes=1 << 24,
        kv_branches=(ARDiffusionKVBranchSpec("main", 0),),
        session_capacity=1,
        frames_per_block=3,
        max_scratch_tokens_per_branch=3 * 4,
        cross_attention_lengths={"text": text_tokens, "ref": _REF_TOKENS},
        device=torch.device("cpu"),
    )
    return ARDiffusionKVState(kv, "s", {"main": kv.begin_request("s")}, num_layers=1)


def test_paged_relative_rope_matches_the_dense_cache_past_the_window() -> None:
    model = _relative_transformer()
    generator = torch.Generator().manual_seed(0)
    refs = torch.randn(1, 2, 4, 1, 4, 4, generator=generator)
    text = torch.randn(1, 5, 16, generator=generator)
    calls = [(1, 0, 0.0, True)] + [(3, 1 + 3 * block, t, t == 0.0) for block in range(6) for t in (750.0, 500.0, 0.0)]
    inputs = [torch.randn(1, 4, frames, 4, 4, generator=generator) for frames, *_ in calls]

    dense = model.allocate_cache(
        batch_size=1,
        latent_height=4,
        latent_width=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
        ref_tokens=_REF_TOKENS,
    )
    state = _relative_kv_state(model)
    holder = ABotAttentionCache(key=torch.empty(0), value=torch.empty(0))
    paged = ABotTransformerCache(self_attention=[], cross_attention=[None], reference=[holder])

    with torch.no_grad():
        for (frames, start, t, commit), latent in zip(calls, inputs):
            paged.self_attention = state.get_kv_caches("main", seq_len=frames * 4, commit_current=commit)
            outputs = [
                model(
                    latent,
                    torch.full((1, frames), t),
                    text,
                    cache=cache,
                    start_frame=start,
                    update_cache=commit,
                    ref_latents=refs,
                    ref_mask=torch.ones(1, 2),
                )
                for cache in (dense, paged)
            ]
            if commit:
                state.commit_paged_context("main")
            torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=1e-6)
            sink = dense.self_attention[0].key[:, :_REF_TOKENS]
            assert torch.equal(holder.key, sink)


def test_paged_relative_rope_refuses_a_call_without_cached_reference_tokens() -> None:
    model = _relative_transformer()
    state = _relative_kv_state(model)
    holder = ABotAttentionCache(key=torch.empty(0), value=torch.empty(0))
    cache = ABotTransformerCache(
        self_attention=state.get_kv_caches("main", seq_len=12, commit_current=False),
        cross_attention=[None],
        reference=[holder],
    )

    with torch.no_grad(), pytest.raises(RuntimeError, match="cached reference tokens"):
        model(
            torch.randn(1, 4, 3, 4, 4),
            torch.full((1, 3), 500.0),
            torch.randn(1, 5, 16),
            cache=cache,
            start_frame=1,
            update_cache=False,
            ref_latents=torch.randn(1, 2, 4, 1, 4, 4),
        )


def test_stepwise_publishes_reference_kv_beside_text_and_runs_the_first_chunk() -> None:
    model = _relative_transformer()
    state = _relative_kv_state(model)
    pipeline = _bare_pipeline(
        transformer=model,
        device=torch.device("cpu"),
        vae_scale_factor_spatial=16,
        _ar_diffusion_kv_state=state,
        _module_offload=False,
    )
    built: list = []
    pipeline._build_action_tensor = lambda *args: built.append(args[0])
    generator = torch.Generator().manual_seed(0)
    inputs = _ABotRequestInputs(
        prompt="p",
        image=torch.zeros(3, 64, 64),
        reference_images=None,
        camera_action_script=None,
        height=64,
        width=64,
        num_frames=13,
        num_latent_frames=4,
        num_frame_per_block=3,
        output_type="latent",
        max_sequence_length=5,
        flow_shift=5.0,
        generator=generator,
    )
    ref_kwargs = {"ref_latents": torch.randn(1, 2, 4, 1, 4, 4, generator=generator), "ref_mask": torch.ones(1, 2)}
    step = StepRequestState(
        request_id="s",
        sampling=OmniDiffusionSamplingParams(),
        prompt_embeds=torch.randn(1, 5, 16, generator=generator),
        chunk_index=0,
        total_chunks=1,
        chunk_num_steps=4,
        extra={
            "inputs": inputs,
            "dtype": torch.float32,
            "schedule": _build_shifted_flow_schedule(flow_shift=5.0),
            "first_frame_latent": torch.randn(1, 4, 1, 4, 4, generator=generator),
            "ref_kwargs": ref_kwargs,
            "iris_text": IrisText(global_prompt="p"),
        },
    )

    with pytest.raises(RuntimeError, match="before it was populated"):
        pipeline._ar_reference_caches()
    step.interaction_sessions["camera"] = ABotCameraSession(chunk_actions=(("w",), (), ()))
    with torch.no_grad():
        pipeline.prepare_next_chunk(step)
        assert built == [(("w",), (), ()), (("w",),)], "the source frame carries the chunk's first-frame action"
        assert state.is_cross_attention_populated("main", "text")
        published = pipeline._ar_reference_caches()[0]

        dense = model.allocate_cache(
            batch_size=1,
            latent_height=4,
            latent_width=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
            ref_tokens=_REF_TOKENS,
        )
        model(
            step.extra["first_frame_latent"],
            torch.zeros(1, 1),
            step.prompt_embeds,
            cache=dense,
            start_frame=0,
            update_cache=True,
            **ref_kwargs,
        )
        assert torch.equal(published.key, dense.self_attention[0].key[:, :_REF_TOKENS])
        assert torch.equal(published.value, dense.self_attention[0].value[:, :_REF_TOKENS])

        assert step.extra["start_frame"] == 1
        for _ in range(step.chunk_num_steps):
            pipeline.step_scheduler(step, pipeline.denoise_step(None, states=[step]))
        output = pipeline.post_decode(step)

    latents = output.output["payload"]["latents"]
    assert latents.shape == (1, 4, 4, 4, 4)
    assert torch.equal(latents[:, :, :1], step.extra["first_frame_latent"])
    assert torch.equal(pipeline._ar_reference_caches()[0].key, published.key)
    state.close()
    assert not state.kv_cache.is_cross_attention_populated("s", "ref", "main")


def _iris_step(model, *, chunk_index: int, script=None) -> StepRequestState:
    generator = torch.Generator().manual_seed(1)
    inputs = _ABotRequestInputs(
        prompt="p",
        image=torch.zeros(3, 64, 64),
        reference_images=None,
        camera_action_script=script,
        height=64,
        width=64,
        num_frames=25,
        num_latent_frames=7,
        num_frame_per_block=3,
        output_type="latent",
        max_sequence_length=512,
        flow_shift=5.0,
        generator=generator,
    )
    return StepRequestState(
        request_id="s",
        sampling=OmniDiffusionSamplingParams(),
        prompt_embeds=torch.randn(1, 512, 16, generator=generator),
        chunk_index=chunk_index,
        total_chunks=2,
        chunk_num_steps=4,
        extra={
            "inputs": inputs,
            "dtype": torch.float32,
            "schedule": _build_shifted_flow_schedule(flow_shift=5.0),
            "iris_text": IrisText(global_prompt="p"),
        },
    )


def test_prompt_switch_rebuilds_only_the_text_cache_from_the_new_global_row() -> None:
    model = _relative_transformer()
    state = _relative_kv_state(model, text_tokens=512)
    pipeline = _bare_pipeline(
        transformer=model,
        device=torch.device("cpu"),
        vae_scale_factor_spatial=16,
        _ar_diffusion_kv_state=state,
        _module_offload=False,
    )
    pipeline._build_action_tensor = lambda *args: None
    generator = torch.Generator().manual_seed(0)
    reference = torch.randn(1, _REF_TOKENS, 1, 8, generator=generator)
    state.populate_cross_attention("main", "ref", [(reference, -reference)])
    new_global = torch.randn(1, 384, 16, generator=generator)
    encoded: list = []

    def encode_text(prompt, *, max_sequence_length, dtype):
        encoded.append((prompt, max_sequence_length))
        return new_global

    pipeline._encode_text = encode_text
    step = _iris_step(model, chunk_index=1)
    step.total_chunks = 3

    with torch.no_grad():
        pipeline.prepare_next_chunk(step)
        before = step.extra["ar_cross_attention"][0].key.clone()
        old_local = step.prompt_embeds[:, 384:].clone()
        step.interaction_sessions["prompt"] = ABotPromptSession(prompt="new")
        step.chunk_index = 2
        pipeline.prepare_next_chunk(step)
        after = step.extra["ar_cross_attention"][0].key
        attention = model.blocks[0].cross_attn
        new_embeds = torch.cat([new_global, old_local], dim=1)
        expected = attention.norm_k(attention.k(model.text_embedding(new_embeds)))

    assert encoded == [("new", 384)]
    assert not torch.equal(before, after)
    torch.testing.assert_close(step.prompt_embeds, new_embeds)
    torch.testing.assert_close(after, expected.unflatten(2, (attention.num_local_heads, attention.head_dim)))
    kept = pipeline._ar_reference_caches()[0]
    assert torch.equal(kept.key, reference) and torch.equal(kept.value, -reference)
    state.close()


def test_prompt_switch_keeps_the_scripted_actions() -> None:
    seen: list = []
    encoded: list = []
    pipeline = _stepwise_pipeline(seen)
    pipeline.transformer = _relative_transformer()
    pipeline._ar_reference_caches = lambda: []

    def encode_text(prompt, *, max_sequence_length, dtype):
        encoded.append((prompt, max_sequence_length))
        return torch.zeros(1, max_sequence_length, 16)

    pipeline._encode_text = encode_text
    step = _iris_step(pipeline.transformer, chunk_index=1, script=_SCRIPT)
    step.interaction_sessions["prompt"] = ABotPromptSession(prompt="dusk")

    pipeline.prepare_next_chunk(step)

    assert seen == [_SCRIPT[1]]
    assert encoded == [("dusk", 384)]
