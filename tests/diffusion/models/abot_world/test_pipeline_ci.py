# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small CPU tests for ABot-World tensor geometry and checkpoint mapping."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.distributed.autoencoders.streaming_decode import (
    StreamingDecodeState,
    SupportsStreamingDecode,
)
from vllm_omni.diffusion.distributed.autoencoders.wan_streaming_decode import (
    WanStreamingDecoder,
    WanStreamingDecodeState,
)
from vllm_omni.diffusion.models.abot_world.abot_world_transformer import (
    ABotSimpleAdapter,
    ABotWorldCausalTransformer3DModel,
)
from vllm_omni.diffusion.models.abot_world.actions import parse_abot_camera_action_script
from vllm_omni.diffusion.models.abot_world.interaction import ABotCameraSession
from vllm_omni.diffusion.models.abot_world.pipeline_abot_world import (
    ABotWorldCausalPipeline,
    _ABotRequestInputs,
    _wan_decode_cache_bytes,
)
from vllm_omni.diffusion.models.abot_world.taew2_2 import TAEW2Decoder, TAEW2DecodeState
from vllm_omni.diffusion.models.interface import SupportsInteractionApply
from vllm_omni.diffusion.offloader import sequential_backend
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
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


def test_realtime_vae_decode_keeps_state_across_chunks() -> None:
    class Decoder:
        dtype = torch.float32

        def new_decode_state(self, session_id):
            return StreamingDecodeState(session_id)

        def decode_chunk(self, latents, state):
            history = state.frames_decoded
            frames = 9 if not state.started else 12
            output = latents.new_full((*latents.shape[:2], frames, *latents.shape[3:]), history / 10)
            state.frames_decoded += latents.shape[2]
            return output

    vae = Decoder()
    pipeline = SimpleNamespace(vae=vae, _streaming_decoder=vae, _vae_backend="taew2_2")
    chunk = torch.zeros(1, 1, 3, 2, 2)

    first, cache = ABotWorldCausalPipeline._decode_realtime_chunk(pipeline, chunk, None)
    continued, _ = ABotWorldCausalPipeline._decode_realtime_chunk(pipeline, chunk, cache)
    restarted, _ = ABotWorldCausalPipeline._decode_realtime_chunk(pipeline, chunk, None)

    assert first.shape[2] == restarted.shape[2] == 9
    assert continued.shape[2] == 12
    assert continued[:, :, 0].eq(0.3).all()
    assert restarted[:, :, 0].eq(0).all()


def test_ar_diffusion_spec_reserves_persistent_vae_state(monkeypatch) -> None:
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.abot_world.pipeline_abot_world.get_tensor_model_parallel_world_size",
        lambda: 1,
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
            ),
            dtype=torch.bfloat16,
        ),
        vae=SimpleNamespace(dtype=torch.bfloat16),
        _vae_backend="taew2_2",
        vae_scale_factor_spatial=16,
        vae_scale_factor_temporal=4,
        _ar_height=512,
        _ar_width=832,
        _num_frame_per_block=3,
        _AR_BRANCH="main",
        _AR_TEXT_CACHE="text",
    )

    spec = ABotWorldCausalPipeline.ar_diffusion_kv_cache_spec(pipeline)

    vae_cache_bytes = TAEW2Decoder.persistent_state_bytes(32, 52, torch.bfloat16)
    assert vae_cache_bytes == 17_891_328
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


def test_decode_failure_releases_partial_session_cache() -> None:
    state = TAEW2DecodeState("failed", memory=[torch.ones(2)], frames_decoded=3)

    class Decoder:
        def decode_chunk(self, latent, cache):
            cache.memory[0] = torch.ones(4)
            raise RuntimeError("decode failed")

    pipeline = SimpleNamespace(
        _streaming_decoder=Decoder(),
        _vae_backend="taew2_2",
        vae=SimpleNamespace(dtype=torch.float32),
    )
    with pytest.raises(RuntimeError, match="decode failed"):
        ABotWorldCausalPipeline._decode_realtime_chunk(pipeline, torch.zeros(1, 48, 3, 2, 2), state)
    assert state.nbytes() == 0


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
    ("chunk_index", "fps", "expected"),
    [(0, None, (9, 9.0)), (1, None, (12, 12.0)), (1, 16, (12, 16.0))],
)
def test_peek_chunk_media_reports_the_opening_and_steady_chunk_lengths(chunk_index, fps, expected) -> None:
    pipeline = _bare_pipeline(_num_frame_per_block=3, vae_scale_factor_temporal=4)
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

    caches = pipeline._ar_text_caches(torch.zeros(1, 4, 16), invalidate=False)

    assert len(caches) == 1
    if module_offload:
        assert cache.moves_at_projection == [("text_encoder", "cpu"), ("transformer", "cuda")]
        assert moves[2:] == [("transformer", "cpu")]
    else:
        assert moves == []
