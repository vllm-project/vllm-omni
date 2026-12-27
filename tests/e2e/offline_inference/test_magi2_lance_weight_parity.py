# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniRunner
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.full_model, pytest.mark.diffusion]

LANCE = os.environ.get("VLLM_OMNI_LANCE_MODEL", "")
MAGI2 = os.environ.get("VLLM_OMNI_MAGI2_MODEL", "")
IMAGE = Path(__file__).resolve().parents[2] / "assets" / "wan22_i2v" / "rabbit.png"


def _logical_weights(path):
    snapshot = json.loads(path.read_text())
    tensors = snapshot["tensors"]
    logical = snapshot.pop("logical", {})
    for name in logical:
        if name.endswith(".W_gate"):
            root = name.removesuffix(".W_gate")
            tensors.pop(root + ".W13")
            snapshot["storage_aliases"][root + ".W_up"] = name
    assert logical.keys().isdisjoint(tensors)
    tensors.update(logical)
    modules = snapshot["modules"]
    for name in list(tensors):
        if not name.endswith(".parametrizations.weight.original0"):
            continue
        root = name.removesuffix(".parametrizations.weight.original0")
        assert modules.pop(root + ".parametrizations") == "torch.nn.modules.container.ModuleDict"
        assert modules.pop(root + ".parametrizations.weight") == "torch.nn.utils.parametrize.ParametrizationList"
        assert modules.pop(root + ".parametrizations.weight.0") == "torch.nn.utils.parametrizations._WeightNorm"
        modules[root] = modules[root].replace("torch.nn.utils.parametrize.Parametrized", "torch.nn.modules.conv.")
        for index, suffix in enumerate(("weight_g", "weight_v")):
            target = f"{root}.{suffix}"
            assert target not in tensors
            tensors[target] = tensors.pop(f"{root}.parametrizations.weight.original{index}")
    for name, tensor in tensors.items():
        if name.startswith(("text_encoder.", "image_vae.", "audio_decoder.", "video_decoder.")):
            assert tensor.pop("device_class") == ("cpu" if path.name.startswith("legacy-") else "cuda")
    return snapshot


def _check_weights(directory, family, ranks):
    from tests.diffusion.weight_management.baseline.snapshot import compare_snapshots

    for rank in range(ranks):
        files = [directory / f"{backend}-{rank}.weights.json" for backend in ("legacy", "unified")]
        if family == "magi2":
            legacy, unified = map(_logical_weights, files)
        else:
            legacy, unified = (json.loads(path.read_text()) for path in files)
        differences = compare_snapshots(family, legacy, unified)
        assert not differences, differences[:5]
        print(f"{family} rank={rank} identical_tensors={len(legacy['tensors'])}")


def _check_video_tiles(directory, request, ranks, latents, reference):
    assert latents["audio"] == reference["audio"]
    chunks = reference["video"]
    assert len({chunk[-1] for chunk in chunks}) == len(chunks)
    assignments = []
    for rank in range(ranks):
        local = (
            latents if rank == 0 else json.loads((directory / f"unified-{request}-rank{rank}.latents.json").read_text())
        )
        assignments.append([chunks.index(chunk) for chunk in local["video"]])
    print(f"request={request} video_tiles_by_rank={assignments}")
    assert all(assignments)
    assert sorted(index for group in assignments for index in group) == list(range(len(chunks)))


def _generate(model, backend, prompt, sampling, directory, *, repeats=1, snapshot=True, **kwargs):
    start = time.perf_counter()
    with OmniRunner(
        model,
        weight_backend=backend,
        enforce_eager=True,
        log_stats=True,
        worker_extension_cls="tests.e2e.offline_inference.magi2_lance_probe.WeightParityProbe",
        stage_init_timeout=1800,
        init_timeout=2100,
        **kwargs,
    ) as runner:
        print(f"{backend} startup_seconds={time.perf_counter() - start:.2f}")

        def rpc(method, **options):
            (result,) = runner.omni.engine.collective_rpc(method, **options)
            assert result == [True], result

        rpc("record_weight_state", args=(str(directory), backend, "loaded", snapshot), timeout=1200)
        outputs = []
        for index in range(repeats):
            args = (str(directory), backend, index)
            rpc("observe_decoders", args=args, timeout=60)
            (output,) = runner.generate([prompt], [OmniDiffusionSamplingParams(seed=42, **sampling)])
            rpc("observe_decoders", args=args, kwargs={"finish": True}, timeout=60)
            latents = json.loads((directory / f"{backend}-{index}.latents.json").read_text())
            assert set(latents) == ({"wan"} if kwargs["model_class_name"] == "LancePipeline" else {"audio", "video"})
            if backend == "unified":
                reference = json.loads((directory / "legacy-0.latents.json").read_text())
                if kwargs.get("vae_patch_parallel_size", 1) > 1:
                    _check_video_tiles(directory, index, kwargs["num_gpus"], latents, reference)
                else:
                    assert latents == reference
            if index + 1 < repeats:
                (failure,) = runner.omni.engine.collective_rpc("fail_audio_decode", timeout=120)
                assert failure["supported"] is False and "to have 64 channels" in failure["error"], failure
            outputs.append(output)
        rpc("record_weight_state", args=(str(directory), backend, "generated", False), timeout=60)
        policy = kwargs.get("diffusion_offload_policy")
        for rank in range(kwargs["num_gpus"]):
            memory = json.loads((directory / f"{backend}-{rank}.generated.json").read_text())
            print(f"{backend} rank={rank} {memory}")
            if backend == "legacy":
                assert "weights" not in memory
                continue
            report = memory["weights"]
            slots = report["device_slot_bytes"]
            layer = bool(policy and policy["components"]["dit"]["mode"] == "layer")
            offloaded = bool(policy and (layer or len(memory["components"]) > 1))
            assert (sum(report["host_bytes"].values()) > 0) == offloaded
            allgather = layer and policy is not None and policy["components"]["dit"]["weight_transfer"] == "allgather"
            assert (slots["ring_rank_local"] > 0) == (layer and not allgather)
            assert (slots["ring_allgather"] > 0) == allgather
        return outputs


@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=1)
@pytest.mark.skipif(not LANCE, reason="Set VLLM_OMNI_LANCE_MODEL to the released Lance directory")
@pytest.mark.parametrize("video", [False, True], ids=["image_edit", "image_to_video"])
def test_lance_weight_parity(video, tmp_path):
    from examples.offline_inference.lance.end2end import _format_image2video_prompts, _format_img2img_prompts

    if video:
        model = str(Path(LANCE) / "Lance_3B_Video")
        (prompt,) = _format_image2video_prompts(["The rabbit hops forward."], IMAGE, 5, 256, 448)
    else:
        model = LANCE
        (prompt,) = _format_img2img_prompts(["Turn the scene into a watercolor painting."], IMAGE)
    options = dict(
        num_gpus=1,
        model_class_name="LancePipeline",
        max_num_batched_tokens=32768,
        max_num_seqs=1,
        trust_remote_code=True,
        enable_prefix_caching=False,
        async_chunk=False,
    )
    frames = []
    for backend in ("legacy", "unified"):
        (result,) = _generate(model, backend, prompt, {"num_inference_steps": 2}, tmp_path, **options)
        assert len(result.images) == (5 if video else 1)
        frames.append(np.stack([np.asarray(image) for image in result.images]))
    np.testing.assert_array_equal(*frames)
    _check_weights(tmp_path, "lance", 1)


@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=1)
@pytest.mark.skipif(not MAGI2, reason="Set VLLM_OMNI_MAGI2_MODEL to the released MAGI-2 Preview directory")
def test_magi2_w13():
    import torch
    from safetensors import safe_open

    from vllm_omni.diffusion.models.magi2.configuration_magi2 import MAGI2_PREVIEW_CONFIG
    from vllm_omni.diffusion.models.magi2.layers.cuda.mh_moe import _pack_bf16_w13
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2MultiHeadMoELayer
    from vllm_omni.diffusion.models.magi2.unified_build import prepare_dit_weights
    from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

    root = Path(MAGI2) / "preview"
    files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    for name in ("W_gate", "W_up", "gate", "router.expert_bias", "router.expert_bias_ema"):
        key = f"block.layers.10.mlp.moe_mlp.{name}"
        with safe_open(root / files[key], framework="pt", device="cpu") as source:
            weights[f"moe_mlp.{name}"] = source.get_tensor(key)

    set_process_weight_backend(WeightBackend.UNIFIED, owner=MAGI2_PREVIEW_CONFIG)
    try:
        with torch.device("meta"):
            layer = Magi2MultiHeadMoELayer(MAGI2_PREVIEW_CONFIG)
    finally:
        clear_process_weight_backend(owner=MAGI2_PREVIEW_CONFIG)
    moe = layer.moe_mlp.to_empty(device="cuda")
    gate, up = weights["moe_mlp.W_gate"], weights["moe_mlp.W_up"]
    reference = _pack_bf16_w13(gate, up)
    for use_ema, pairs in ((True, weights.items()), (False, reversed(weights.items()))):
        remaining, written = prepare_dit_weights(layer, pairs, use_ema=use_ema)
        assert written == {"moe_mlp.W13"}
        bias = "moe_mlp.router.expert_bias"
        assert dict(remaining)[bias] is weights[bias + "_ema" if use_ema else bias]
        assert moe._get_bf16_packed_w13() is moe.W13
        assert torch.equal(moe.W13.cpu().view(torch.uint8), reference.view(torch.uint8))
    with pytest.raises(ValueError, match="exactly one gate/up pair"):
        prepare_dit_weights(layer, [("moe_mlp.W_gate", gate)], use_ema=True)
    with pytest.raises(ValueError, match="duplicate"):
        prepare_dit_weights(layer, [*weights.items(), ("moe_mlp.W_up", up)], use_ema=True)
    with pytest.raises(ValueError, match="invalid MAGI-2 gate/up shapes"):
        prepare_dit_weights(layer, (weights | {"moe_mlp.W_gate": weights["moe_mlp.gate"]}).items(), use_ema=True)


@hardware_test(res={"cuda": ["H200", "B200"]}, num_cards=4)
@pytest.mark.skipif(not MAGI2, reason="Set VLLM_OMNI_MAGI2_MODEL to the released MAGI-2 Preview directory")
@pytest.mark.parametrize("mode", ["resident", "module", "layer", "allgather", "vae_parallel"])
def test_magi2_weight_parity(mode, tmp_path):
    prompt = {"prompt": "The rabbit hops forward.", "multi_modal_data": {"image": Image.open(IMAGE).convert("RGB")}}
    sampling = dict(
        height=256, width=448, num_frames=125, fps=12.5, num_inference_steps=1, extra_args={"resolution": "272p"}
    )
    options = dict(
        model_class_name="Magi2Pipeline",
        num_gpus=4,
        ulysses_degree=2 if mode == "allgather" else 4,
        tensor_parallel_size=2 if mode == "allgather" else 1,
        text_encoder_tp_size={"resident": 4, "allgather": 2}.get(mode, 1),
        additional_config={"magi2_deterministic": True},
        snapshot=mode == "resident",
    )
    legacy: dict[str, bool] = {}
    unified: dict[str, object] = {}
    if mode in ("layer", "allgather"):
        legacy.update(enable_distributed_layerwise_offload=True, dlo_use_allgather=False)
    if mode == "vae_parallel":
        unified["vae_patch_parallel_size"] = 4
    if mode != "resident":
        unified["diffusion_offload_policy"] = {
            "components": {
                "dit": {
                    "mode": "module" if mode in ("module", "vae_parallel") else "layer",
                    "weight_transfer": "allgather" if mode == "allgather" else "rank-local",
                },
                "text_encoder": {"mode": "module"},
                "vae": {"mode": "module"},
            }
        }
    (reference,) = _generate(MAGI2, "legacy", prompt, sampling, tmp_path, **options, **legacy)
    assert np.asarray(reference.images[0]).shape == (125, 256, 448, 3)
    audio = np.asarray(reference.multimodal_output["audio"])
    assert audio.ndim == 2 and audio.shape[1] == 2 and audio.size and np.isfinite(audio).all()
    for output in _generate(
        MAGI2, "unified", prompt, sampling, tmp_path, repeats=1 if mode == "resident" else 2, **options, **unified
    ):
        assert output.multimodal_output["audio_sample_rate"] == 44100
        np.testing.assert_array_equal(output.images[0], reference.images[0])
        np.testing.assert_array_equal(output.multimodal_output["audio"], audio)
    if mode == "resident":
        _check_weights(tmp_path, "magi2", 4)
