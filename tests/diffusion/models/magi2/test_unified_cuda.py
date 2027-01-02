# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare unified and native execution of a tiny MAGI-2 Preview DiT."""

import json
from dataclasses import replace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from vllm.config import VllmConfig
from vllm.utils.network_utils import get_file_store_init_method

from tests.diffusion.models.magi2.test_bf16_moe_wiring import _moe_inputs
from tests.diffusion.models.magi2.test_native_compile_distributed import _sampler_tensors
from tests.diffusion.models.magi2.test_native_packing import _tiny_model, _tiny_sampler
from tests.diffusion.models.magi2.test_pipeline_magi2 import _checkpoint_tree
from tests.diffusion.weight_management.fakes import make_startup_context
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.models.magi2 import audio_decoder
from vllm_omni.diffusion.models.magi2 import pipeline_magi2 as pipeline
from vllm_omni.diffusion.models.magi2.layers.cuda import mh_moe
from vllm_omni.diffusion.models.magi2.sampler_magi2 import CFGConfig
from vllm_omni.diffusion.weight_management.interfaces import LoadState, WeightBackend
from vllm_omni.diffusion.weight_management.policy import startup_policy
from vllm_omni.diffusion.weight_management.startup import (
    clear_process_weight_backend,
    run_unified_startup,
    set_process_weight_backend,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.diffusion,
    pytest.mark.core_model,
    pytest.mark.skipif(not current_omni_platform.is_cuda(), reason="requires CUDA"),
]


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_unified_split_w13_matches_packed_bf16_experts():
    inputs = _moe_inputs(257, 2, hidden_size=64, intermediate_size=128)
    x, probabilities, indices, gate, up, down = (value.cuda() for value in inputs)

    def forward(bank):
        return mh_moe._bf16_fused_moe_forward(x, probabilities, indices, bank, down, config=mh_moe._BF16_MOE_CONFIG)

    expected = forward(mh_moe._pack_bf16_w13(gate, up))
    actual = forward(torch.stack((gate.transpose(1, 2), up.transpose(1, 2))))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


class _TinyOobleck(nn.Module):
    """Keep the real decoder's weight normalization and checkpoint conversion."""

    def __init__(self, **kwargs):
        super().__init__()
        self.decoder = nn.Sequential()
        self.decoder.add_module("conv1", nn.utils.weight_norm(nn.Conv1d(2, 2, 1)))


def _write_checkpoint(root):
    _checkpoint_tree(root)
    source = _tiny_model(params_dtype=torch.bfloat16)
    weights = {key: tensor.clone().contiguous() for key, tensor in source.state_dict().items()}
    for key, tensor in weights.items():
        if key.endswith(".router.expert_bias"):
            tensor[..., 0] = 10
    checkpoint = root / "preview" / "model.safetensors"
    save_file(weights, checkpoint)
    checkpoint.with_suffix(".safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, checkpoint.name)})
    )
    save_file(
        {
            "pretransform.model.decoder.layers.0.weight_g": torch.ones(2, 1, 1),
            "pretransform.model.decoder.layers.0.weight_v": torch.eye(2).unsqueeze(-1),
            "pretransform.model.decoder.layers.0.bias": torch.ones(2),
            "model.model.transformer.unused": torch.empty(1),
        },
        root / "stable-audio-open-1.0" / "model.safetensors",
    )


def _sample(transformer):
    sampler = _tiny_sampler(transformer)
    inputs = sampler.prepare_model_input(
        **{key: value.cuda() for key, value in _sampler_tensors(5).items()},
        t=torch.tensor([600.0]),
        cfg_config=CFGConfig(),
    )
    return sampler.forward(inputs)


def _write_text_encoder(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3_5TextConfig, Qwen3_5TextModel

    tokenizer = Tokenizer(models.WordLevel({"<unk>": 0, "a": 1, "fox": 2}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<unk>").save_pretrained(path)
    config = Qwen3_5TextConfig(
        vocab_size=3,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": config.to_dict()}))
    model = Qwen3_5TextModel(config).bfloat16().eval()
    weights = {"model.language_model." + key: value for key, value in model.state_dict().items()}
    weights["model.visual.unused"] = torch.ones(1)
    save_file(weights, path / "model.safetensors")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")})
    )
    return pipeline.Magi2Qwen35TextEncoder(str(path)).cuda().encode("a fox")


def _write_turbo_decoder(path):
    from vllm_omni.diffusion.models.magi2.turbo_vae import _TurboDecoder3d

    config = dict(latent_channels=48, out_channels=3, patch_size=2, decoder_causal=False, use_unpatchify=True)
    blocks = dict(
        block_out_channels=(8,), layers_per_block=(0, 0), spatio_temporal_scaling=(False,), spatio_only=(True,)
    )
    model = _TurboDecoder3d(**config, **blocks).bfloat16().eval()
    config.update(first_chunk_size=1, step_size=1, temporal_compression_ratio=1, spatial_compression_ratio=2)
    config_path = path / "TurboV3-Wan22-TinyShallow_7_7.json"
    config_path.write_text(json.dumps({**config, **{"decoder_" + key: value for key, value in blocks.items()}}))
    weights = {"module.decoder." + key: value for key, value in model.state_dict().items()}
    weights["module.training_head"] = torch.ones(1)
    checkpoint = path / "checkpoint.ckpt"
    torch.save({"ema_state_dict": weights, "state_dict": {"module.decoder.old": torch.ones(1)}}, checkpoint)
    return pipeline.Magi2TurboVAEDecoder(config_path, checkpoint, device="cuda", dtype=torch.bfloat16)


def _compare(root, monkeypatch, owner, rank, dp, sp, offload):
    reference = _tiny_model(params_dtype=torch.bfloat16)
    monkeypatch.setattr(pipeline, "MAGI2_PREVIEW_CONFIG", reference.config)
    if offload == "module":
        expected_text = _write_text_encoder(root / "text_encoder")
        decoder = _write_turbo_decoder(root / "turbo_vae")
        video = torch.ones(1, 48, 1, 2, 2, device="cuda", dtype=torch.bfloat16)
        pixels = decoder.decode(video)[0].float().mul(0.5).add(0.5).clamp(0, 1)
        expected_video = pixels.permute(1, 2, 3, 0).mul(255).byte().cpu()
    else:
        for name in ("Magi2Qwen35TextEncoder", "Magi2TurboVAEDecoder"):
            monkeypatch.setattr(pipeline, name, nn.Identity)
    monkeypatch.setattr("vllm_omni.diffusion.models.lance.wan_vae.LanceWanVAE", nn.Identity)
    monkeypatch.setattr(audio_decoder, "AutoencoderOobleck", _TinyOobleck)
    monkeypatch.setattr(audio_decoder, "_load_oobleck_config", lambda _: ({"sampling_rate": 44100}, 2048))
    reference.load_weights(load_file(root / "preview" / "model.safetensors").items())
    reference.cuda().eval()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    components = {"audio_decoder": {"mode": "module"}}
    if offload == "module":
        components["transformer"] = {"mode": "module"}
        components["text_encoder"] = {"mode": "module"}
        components["video_decoder"] = {"mode": "module"}
    elif offload != "none":
        components["transformer"] = {"mode": "layer", "weight_transfer": offload}
    config = OmniDiffusionConfig(
        model=str(root),
        model_class_name="Magi2Pipeline",
        dtype=torch.bfloat16,
        enforce_eager=True,
        weight_backend="unified",
        diffusion_offload_policy={"components": components},
        parallel_config=DiffusionParallelConfig(data_parallel_size=dp, ulysses_degree=sp),
    )
    context = replace(
        make_startup_context(rank=rank, world_size=dp * sp),
        od_config=config,
        vllm_config=VllmConfig(),
        device=torch.device("cuda", rank),
        policy=startup_policy(config, log=False),
    )
    handle = run_unified_startup(context)
    try:
        assert handle.state is LoadState.COMMITTED
        assert handle.catalog.entries["transformer"].fully_resident is (offload == "none")
        assert ("audio_decoder" in handle.catalog.entries) == (rank % sp == 0)
        if offload == "module":
            assert not handle.catalog.entries["text_encoder"].fully_resident
            assert not handle.catalog.entries["video_decoder"].fully_resident
        with torch.no_grad():
            expected = _sample(reference)
        for _ in range(2):
            with handle.runtime.execution(), handle.runtime.grad_mode():
                with handle.model._conditioning_memory_window():
                    if offload == "module":
                        text = handle.model.encode_prompt("a fox")
                        torch.testing.assert_close(text, expected_text, atol=0, rtol=0)
                actual = _sample(handle.model.transformer)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                if offload == "module":
                    decoded = torch.from_numpy(handle.model._decode_video(video))
                    torch.testing.assert_close(decoded, expected_video, atol=0, rtol=0)
                if rank % sp == 0:
                    assert handle.catalog.entries["audio_decoder"].fully_resident is False
                    latent = torch.ones(1, 2, 16, device=context.device)
                    output = handle.model._run_component(handle.model.audio_decoder, lambda model: model.decode(latent))
                    torch.testing.assert_close(output, latent + 1)
        if sp > 1:

            def fail_encode(prompt):
                raise RuntimeError("conditioning failed")

            monkeypatch.setattr(handle.model.text_encoder.module, "encode", fail_encode, raising=False)
            with (
                handle.runtime.execution(),
                handle.runtime.grad_mode(),
                pytest.raises(RuntimeError, match="conditioning failed"),
            ):
                handle.model.encode_prompt("a fox")
    finally:
        handle.close()
    assert handle.state is LoadState.CLOSED


def _worker(rank, root, method, dp, sp, offload, bias):
    owner = object()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.accelerator.set_device_index(rank)
    torch.distributed.init_process_group("nccl", init_method=method, world_size=dp * sp, rank=rank)
    try:
        init_distributed_environment(
            world_size=dp * sp, rank=rank, local_rank=rank, distributed_init_method=method, backend="nccl"
        )
        initialize_model_parallel(data_parallel_size=dp, ulysses_degree=sp, backend="nccl")
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
            monkeypatch.setenv("MAGI2_ROUTER_BIAS_SOURCE", bias)
            _compare(root, monkeypatch, owner, rank, dp, sp, offload)
    finally:
        clear_process_weight_backend(owner=owner)
        destroy_model_parallel()
        destroy_distributed_environment()
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize(
    ("offload", "bias"), [("none", "ema"), ("module", "ema"), ("rank-local", "ema"), ("rank-local", "main")]
)
def test_unified_preview_matches_native_dit(tmp_path, offload, bias):
    _write_checkpoint(tmp_path)
    _worker(0, tmp_path, get_file_store_init_method(), 1, 1, offload, bias)


@hardware_test(res={"cuda": "H100"}, num_cards=4)
def test_unified_preview_dp2_sp2_allgather(tmp_path):
    if torch.accelerator.device_count() < 4:
        pytest.skip("requires four CUDA devices")
    _write_checkpoint(tmp_path)
    torch.multiprocessing.spawn(
        _worker, args=(tmp_path, get_file_store_init_method(), 2, 2, "allgather", "ema"), nprocs=4
    )
