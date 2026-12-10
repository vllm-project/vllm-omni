# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import argparse
import hashlib
from importlib.metadata import requires, version
from pathlib import Path

BACKENDS = ("FLASH_ATTN", "TORCH_SDPA")


def run(args: argparse.Namespace) -> None:
    import torch
    from packaging.requirements import Requirement
    from packaging.version import Version
    from vllm.platforms import current_platform

    import vllm_omni
    from vllm_omni.diffusion.data import DiffusionParallelConfig
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.platforms import current_omni_platform

    origin = Path(vllm_omni.__file__).resolve()
    assert origin.is_relative_to(args.installed.resolve()), origin
    omni_version = Version(version("vllm-omni"))
    assert (omni_version.local or "").split(".")[-1] == "sail", omni_version
    requirements = {req.name: req for req in map(Requirement, requires("vllm-omni") or [])}
    assert str(requirements["onnxruntime"].specifier) == ">=1.23.2"
    assert requirements["diffusers"].specifier.contains(version("diffusers"))
    assert current_platform.is_ppu() and current_omni_platform.is_ppu()
    assert type(current_omni_platform).__name__ == "PPUOmniPlatform"
    assert torch.accelerator.device_count() == args.ring_degree
    default_backend = current_omni_platform.get_diffusion_attn_backend_cls(None, 32)
    assert default_backend.endswith(".FlashAttentionBackend"), default_backend
    print(f"Omni {omni_version} selected PPUOmniPlatform with default {default_backend}")

    config = {}
    if args.backend:
        config["diffusion_attention_config"] = {"default": {"backend": args.backend}}
    engine = Omni(model=args.model, parallel_config=DiffusionParallelConfig(ring_degree=args.ring_degree), **config)
    try:
        params = OmniDiffusionSamplingParams(seed=142, width=256, height=256, num_inference_steps=8, true_cfg_scale=1.0)
        prompt = "A red ceramic teapot beside a small green plant on a wooden table, soft morning light."
        outputs = engine.generate({"prompt": prompt}, sampling_params_list=[params])
        images = [image for output in outputs for image in output.images]
        assert len(images) == 1 and images[0].size == (256, 256)
        image_path = Path(f"ring{args.ring_degree}-{args.backend or 'default'}.png")
        images[0].save(image_path)
        print(f"{image_path} sha256={hashlib.sha256(image_path.read_bytes()).hexdigest()}")
    finally:
        engine.close()


def compare() -> None:
    import numpy as np
    from PIL import Image

    expected = {
        "FLASH_ATTN": "ring_flash_attn_func attn_type=AttnType.FA3",
        "TORCH_SDPA": "ring_pytorch_attn_func attn_type=None",
    }
    outputs = {}
    for backend, function in expected.items():
        log = Path(f"{backend}.log").read_text()
        for rank in (0, 1):
            marker = f"PPU_SMOKE_RING rank={rank} group_size=2 function={function}"
            assert marker in log, f"{backend} was not observed on rank {rank}"
        with Image.open(f"ring2-{backend}.png") as image:
            outputs[backend] = np.asarray(image.convert("RGB"), dtype=np.int16)
    difference = np.abs(outputs["FLASH_ATTN"] - outputs["TORCH_SDPA"])
    maximum = difference.max()
    # The reference 810E run differed by one RGB level. Allow one extra level for inference variation.
    assert maximum <= 2, f"Largest RGB channel difference is {maximum}/255 (expected at most 2/255)"
    print(f"PPU_SMOKE_RESULT rgb_max={maximum} rgb_mean={difference.mean():.6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    subcommands = parser.add_subparsers(dest="command", required=True)
    run_parser = subcommands.add_parser("run")
    run_parser.add_argument("model")
    run_parser.add_argument("installed", type=Path)
    run_parser.add_argument("ring_degree", type=int, choices=(1, 2))
    run_parser.add_argument("--backend", choices=BACKENDS)
    subcommands.add_parser("compare")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        compare()


if __name__ == "__main__":
    main()
