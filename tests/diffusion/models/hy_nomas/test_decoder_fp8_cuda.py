# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json

import pytest
import torch
import vllm.envs as vllm_envs
from safetensors.torch import save_file
from vllm.config import LoadConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear.scaled_mm import Fp8BlockScaledMMLinearKernel

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.hy_nomas.pipeline_hy_nomas import build_decoder
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.fixture
def runtime_config(tmp_path):
    if not current_omni_platform.is_cuda() or not current_omni_platform.has_device_capability(89, device_id=0):
        pytest.skip("PixelUMM block-FP8 execution requires Ada Lovelace (SM 8.9) or newer CUDA hardware")

    options = OmniDiffusionConfig(model=str(tmp_path), dtype=torch.bfloat16, enforce_eager=True)
    config = create_diffusion_vllm_config(torch.device("cuda", 0), options)
    with (
        set_current_vllm_config(config),
        set_current_diffusion_config(options),
        set_forward_context(vllm_config=config, omni_diffusion_config=options),
    ):
        yield options


@pytest.mark.nvidia_only
@pytest.mark.parametrize(
    "load_device",
    [
        pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}, num_cards=1), id="l4-resident"),
        pytest.param("cpu", marks=hardware_marks(res={"cuda": "L4"}, num_cards=1), id="l4-cpu-offload"),
        pytest.param(
            "cuda",
            marks=hardware_marks(res={"cuda": ["H100", "H200", "B200"]}, num_cards=1),
            id="hopper-resident",
        ),
        pytest.param(
            "cpu",
            marks=hardware_marks(res={"cuda": ["H100", "H200", "B200"]}, num_cards=1),
            id="hopper-cpu-offload",
        ),
    ],
)
@torch.inference_mode()
def test_mixed_decoder_stacking_and_fp8_execution(
    tmp_path, runtime_config, single_rank_parallel, monkeypatch, load_device
):
    device = torch.device("cuda", 0)
    config = dict(hidden_size=512, intermediate_size=1024, num_layers=1, num_heads=4, num_kv_heads=1, head_dim=128)
    reference = build_decoder(config, device)
    rng = torch.Generator().manual_seed(6)
    source, manifest = {}, []

    def add(name, tensor):
        if name.endswith(("q_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight")):
            n, k = tensor.shape
            blocks = tensor.float().reshape(n // 128, 128, k // 128, 128)
            scale = blocks.abs().amax((1, 3)).clamp_min(1e-4) / 448
            weight = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn).reshape(n, k)
            prefix = name.removesuffix(".weight")
            source[prefix + ".fp8_weight"] = weight
            source[prefix + ".fp8_scale"] = scale
            manifest.append(name)
        else:
            source[name] = tensor

    for name, param in reference.named_parameters():
        tensor = (torch.randn(param.shape, generator=rng) * 0.035).bfloat16()
        param.copy_(tensor)
        if ".qkv_proj." in name:
            for part, chunk in zip(("q", "k", "v"), tensor.split((512, 128, 128))):
                add(name.replace(".qkv_proj.", f".{part}_proj."), chunk.clone())
        elif ".gate_up_proj." in name:
            for part, chunk in zip(("gate", "up"), tensor.chunk(2)):
                add(name.replace(".gate_up_proj.", f".{part}_proj."), chunk.clone())
        else:
            add(name, tensor)
    path = tmp_path / "fp8.safetensors"
    metadata = dict(
        format="pixelumm_fp8_bf16_single_v1",
        block_size="128",
        weight_dtype="float8_e4m3fn",
        scale_dtype="float32",
        quantized_layers="5",
        quantized_source_keys=json.dumps(manifest),
    )
    save_file(source, str(path), metadata=metadata)

    decoder = build_decoder(config, device, fp8_checkpoint=path)
    loaded = decoder.load_weights(source.items())
    assert loaded == set(dict(decoder.named_parameters()))
    layer = decoder.decoder.layers[0]
    q, k, v = reference.decoder.layers[0].attn.qkv_proj.weight.split((512, 128, 128))
    assert torch.equal(layer.attn.kv_proj.weight, torch.cat((k, v)))
    assert torch.equal(
        layer.mlp.gate_up_proj.weight_scale_inv.cpu(),
        torch.cat([source[f"decoder.layers.0.mlp.{part}_proj.fp8_scale"] for part in ("gate", "up")]),
    )
    quant_method = layer.attn.q_proj.quant_method
    assert isinstance(quant_method.fp8_linear, Fp8BlockScaledMMLinearKernel)
    assert not quant_method.use_marlin
    original_postprocess = quant_method.process_weights_after_loading

    def check_postprocess_device(module):
        assert module.weight.device == device
        original_postprocess(module)

    monkeypatch.setattr(quant_method, "process_weights_after_loading", check_postprocess_device)
    loader = DiffusersPipelineLoader(LoadConfig(), runtime_config)
    loader._process_weights_after_loading(decoder, device if load_device == "cuda" else torch.device("cpu"))
    assert layer.attn.q_proj.weight.device == device
    x = torch.randn((1, 128, 512), generator=rng).to(device, dtype=torch.bfloat16)
    actual_q, _ = layer.attn.q_proj(x)
    expected_q = torch.nn.functional.linear(x, q)
    for actual, expected in [(actual_q, expected_q), (layer.mlp(x), reference.decoder.layers[0].mlp(x))]:
        relative_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert actual.dtype == torch.bfloat16 and relative_l2 < 0.12

    if load_device == "cuda":
        marlin_options = OmniDiffusionConfig(
            model=str(tmp_path), dtype=torch.bfloat16, enforce_eager=True, linear_backend="marlin"
        )
        marlin_vllm_config = create_diffusion_vllm_config(device, marlin_options)
        with (
            set_current_vllm_config(marlin_vllm_config),
            set_current_diffusion_config(marlin_options),
            pytest.raises(ValueError, match="PixelUMM requires block-FP8 compute, got MarlinFP8ScaledMMLinearKernel"),
        ):
            build_decoder(config, device, fp8_checkpoint=path)

        per_quant_options = OmniDiffusionConfig(model=str(tmp_path), dtype=torch.bfloat16, enforce_eager=True)
        per_quant_vllm_config = create_diffusion_vllm_config(device, per_quant_options)
        per_quant_vllm_config.kernel_config.linear_backend_per_quant = {"fp8_block_w8a8": "marlin"}
        with (
            set_current_vllm_config(per_quant_vllm_config),
            set_current_diffusion_config(per_quant_options),
            pytest.raises(ValueError, match="PixelUMM requires block-FP8 compute, got MarlinFP8ScaledMMLinearKernel"),
        ):
            build_decoder(config, device, fp8_checkpoint=path)

        disabled_block_kernels = [
            "FlashInferFp8DeepGEMMDynamicBlockScaledKernel",
            "DeepGemmFp8BlockScaledMMKernel",
            "CutlassFp8BlockScaledMMKernel",
            "B12xFp8BlockScaledMMKernel",
            "TritonFp8BlockScaledMMKernel",
            "BlockWiseTorchFP8ScaledMMLinearKernel",
        ]
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("VLLM_DISABLED_KERNELS", ",".join(disabled_block_kernels))
            mp.setattr(vllm_envs, "VLLM_DISABLED_KERNELS", disabled_block_kernels, raising=False)
            with pytest.raises(ValueError, match="no supported block-FP8 kernel is available"):
                build_decoder(config, device, fp8_checkpoint=path)
