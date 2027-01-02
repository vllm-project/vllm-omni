# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for LingBot's final pixel policy; the gather itself is covered with the Wan decoder."""

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from vllm_omni.diffusion.distributed.autoencoders import wan_final_pixels
from vllm_omni.diffusion.distributed.autoencoders.wan_streaming_decode import WanStreamingDecoder

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(scope="module")
def pixel_modules():
    source = Path(__file__).resolve().parents[4] / "vllm_omni"
    package_name = "sp8_pixels_cpu"
    original_modules = set(sys.modules)
    with pytest.MonkeyPatch.context() as patch:
        package = ModuleType(package_name)
        package.__path__ = [str(source / "diffusion/models/lingbot_world")]
        patch.setitem(sys.modules, package_name, package)

        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            patch.setitem(sys.modules, name, module)
            spec.loader.exec_module(module)
            return module

        pixels = load(f"{package_name}.pixel_output", source / "diffusion/models/lingbot_world/pixel_output.py")
        try:
            yield pixels, WanStreamingDecoder
        finally:
            # Relative imports performed by the subject must not leak into other tests.
            for name in set(sys.modules) - original_modules:
                if name.startswith(package_name + "."):
                    sys.modules.pop(name, None)


def test_legacy_streaming_imports_resolve_to_codec_types():
    from vllm_omni.diffusion.distributed.autoencoders.streaming_decode import (
        StreamingDecodeState,
        SupportsStreamingDecode,
    )
    from vllm_omni.diffusion.distributed.autoencoders.wan_streaming_decode import WanStreamingDecodeState
    from vllm_omni.experimental.ar_diffusion import streaming_decode as legacy

    assert legacy.StreamingDecodeState is WanStreamingDecodeState
    state = legacy.StreamingDecodeState("legacy", [None, "Rep"], [1], 2, 3)
    assert isinstance(state, StreamingDecodeState)
    assert state.feat_map == [None, "Rep"] and state.conv_idx == [1]
    assert state.frames_decoded == 2 and state.chunks_decoded == 3
    assert state.nbytes() == 0
    assert legacy.SupportsStreamingDecode is SupportsStreamingDecode
    assert legacy.WanStreamingDecoder is WanStreamingDecoder


@dataclass
class DecoderConfig:
    patch_size: tuple[int, ...] | None = None


def test_policy_context_resets_after_failure(pixel_modules):
    pixels, _ = pixel_modules
    policy = pixels.PixelOutputPolicy("root_float", object(), 0, 8)
    with pytest.raises(RuntimeError, match="controlled"):
        with pixels.pixel_output_context(policy):
            assert pixels.current_pixel_output_policy() is policy
            raise RuntimeError("controlled")
    assert pixels.current_pixel_output_policy() is None
    with pytest.raises(ValueError):
        pixels.validate_mode("root")


@pytest.mark.parametrize("mode", ["root_float", "root_uint8_allgather", "root_uint8_p2p"])
def test_policy_is_the_gather_the_wan_decoder_reads(pixel_modules, mode):
    pixels, _ = pixel_modules
    assert pixels.validate_mode("native") == "native" and pixels.validate_mode(mode) == mode
    for rank in range(8):
        policy = pixels.PixelOutputPolicy(mode, object(), rank, 8)
        assert policy.produce_output is (rank == 0)
        assert policy.planar_uint8 is (mode != "root_float")
        with pixels.pixel_output_context(policy):
            assert wan_final_pixels.current_final_pixel_gather() is policy
    assert wan_final_pixels.current_final_pixel_gather() is None


@pytest.mark.parametrize(
    "mode, rank, world_size",
    [("native", 0, 8), ("root", 0, 8), ("root_float", 0, 2), ("root_float", 0, 16), ("root_float", 8, 8)],
)
def test_policy_requires_a_non_native_eight_rank_group(pixel_modules, mode, rank, world_size):
    pixels, _ = pixel_modules
    with pytest.raises(ValueError):
        pixels.PixelOutputPolicy(mode, object(), rank, world_size)


def test_planar_pixels_reach_the_host_as_interleaved_rgb(pixel_modules):
    pixels, _ = pixel_modules
    planar = torch.arange(3 * 2 * 4 * 5, dtype=torch.uint8).reshape(3, 2, 4, 5)
    frames = pixels.planar_pixels_to_host(planar)
    assert frames.dtype == np.uint8 and frames.shape == (2, 4, 5, 3) and frames.flags.c_contiguous
    np.testing.assert_array_equal(frames, planar.permute(1, 2, 3, 0).numpy())
    with pytest.raises(ValueError, match="invalid planar arena"):
        pixels.planar_pixels_to_host(planar.float())


def test_nonprimary_keeps_temporal_counters_and_cache(pixel_modules):
    _, decoder_class = pixel_modules

    class VAE:
        config = DecoderConfig()
        _cached_conv_counts = {"decoder": 1}

        def post_quant_conv(self, value):
            return value

        def decoder(self, value, *, feat_cache, feat_idx, first_chunk):
            feat_cache[0] = value.clone()
            feat_idx[0] += 1
            return value.new_empty(0)

    decoder = decoder_class(VAE())
    state = decoder.new_decode_state("s")
    for index in range(2):
        output = decoder.decode_chunk(torch.ones(1, 4, 3, 2, 2), state, produce_output=False)
        assert output.numel() == 0
        assert (state.frames_decoded, state.chunks_decoded) == (3 * (index + 1), index + 1)
        assert state.feat_map[0] is not None


def test_planar_temporal_concat_bypasses_float_clamp(pixel_modules):
    _, decoder_class = pixel_modules

    class VAE:
        config = DecoderConfig()
        _cached_conv_counts = {"decoder": 0}

        def post_quant_conv(self, value):
            return value

        def decoder(self, value, *, feat_cache, feat_idx, first_chunk):
            return torch.full((3, 1 if first_chunk else 4, 2, 2), 200, dtype=torch.uint8)

    decoder = decoder_class(VAE())
    state = decoder.new_decode_state("s")
    output = decoder.decode_chunk(torch.ones(1, 4, 3, 2, 2), state, output_format="planar_uint8")
    assert output.shape == (3, 9, 2, 2)
    assert torch.all(output == 200)
