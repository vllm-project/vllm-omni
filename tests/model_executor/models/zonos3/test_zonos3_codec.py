# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.model_executor.models.zonos3.zac_decoder import HOP, ZacDecoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def small_codec_config():
    stages = []
    for index in range(9):
        if index % 2:
            stages.append({"type": "PatchedPretransform", "direction": "up", "patch_size": 2})
        else:
            stages.append(
                {
                    "type": "MossProjectedTransformer",
                    "d_model": 8,
                    "input_dimension": 1024 if index == 0 else 4,
                    "output_dimension": 8,
                    "num_heads": 2,
                    "num_layers": 3,
                    "dim_feedforward": 12,
                    "layer_scale": 0.1,
                    "attention_dropout": 0.1,
                    "ffn_dropout": 0.1,
                    "context_frames": 120,
                    "frame_rate": 15 * 2 ** (index // 2),
                }
            )
    stages.append({"type": "PatchedPretransform", "direction": "up", "patch_size": 23})
    cfg = {
        "decoder_stages": stages,
        "internal_sample_rate": 44160,
        "internal_hop_length": 2944,
        "external_samples_per_frame": HOP,
        "frame_rate": 15,
        "codebook_dim": 4,
        "semantic_codebook_size": 16,
        "residual_codebook_size": 16,
        "residual_codebooks": 9,
        "dual_encoding": {"width": 8, "hidden": 16, "depth": 1},
    }
    head = {
        "type": "mr_istft",
        "depth": 1,
        "hidden": 16,
        "n_ffts": [736, 2208],
        "hop": 184,
        "fir_kernel": 7,
        "stage_layers": {str(i): [0, 2] for i in range(0, 9, 2)},
    }
    return cfg, head


def test_random_weights_match_zac_reference():
    reference = pytest.importorskip("zac.decoder", reason="Install Zyphra/ZAC-1 for decoder parity")
    cfg, head_cfg = small_codec_config()
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(11)
        official = reference.ISTFTCodec(cfg, head_cfg).eval()
        decoder = ZacDecoder(cfg, head_cfg).eval()
        generator = {}
        trainable = {}
        for name, value in official.state_dict().items():
            if name.startswith("stages."):
                parts = name.split(".")
                if parts[2] == "layers":
                    parts[3] = str(head_cfg["stage_layers"][parts[1]][int(parts[3])])
                generator["decoder." + ".".join(parts[1:])] = value
            elif name.startswith("head."):
                trainable[name] = value
            else:
                generator[name] = value
        decoder.load_release_weights(generator, {"trainable": trainable})
        codes = torch.randint(0, 16, (2, 10, 8))
        expected = official(codes)
        actual = decoder(codes)
        assert actual.shape == (2, 1, 8 * HOP)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
