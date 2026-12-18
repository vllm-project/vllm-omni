# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run the pinned P-Image-OSS Modular Diffusers pipeline in the reference interpreter."""

import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import diffusers
import torch
from diffusers import ComponentsManager, ModularPipeline
from diffusers.modular_pipelines import PImageOSSModularPipeline

DIFFUSERS_COMMIT = "40992e4044186e292c46c3e4a4c9350d51e1b99e"


def diffusers_commit() -> str | None:
    """The source commit of the imported Diffusers, from pip's direct_url.json."""
    for path in Path(diffusers.__file__).resolve().parents[1].glob("diffusers-*.dist-info/direct_url.json"):
        return json.loads(path.read_text()).get("vcs_info", {}).get("commit_id")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    output = args.request.parent
    model = Path(request["model"]).resolve()
    commit = diffusers_commit()
    print(f"Diffusers {version('diffusers')} @ {commit} ({diffusers.__file__}), torch {torch.__version__}", flush=True)
    assert commit == DIFFUSERS_COMMIT, f"expected Diffusers {DIFFUSERS_COMMIT}, got {commit}"
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"], check=False)

    index = json.loads((model / "modular_model_index.json").read_text())
    # vLLM-Omni renders the prompt as written; the upsampler is not part of this comparison.
    index = {name: spec for name, spec in index.items() if not name.startswith("prompt_upsampler")}
    for name, spec in index.items():
        if name.startswith("_") or not isinstance(spec, list) or len(spec) != 3 or not isinstance(spec[2], dict):
            continue
        source = spec[2]
        if "subfolder" in source:
            assert (model / source["subfolder"]).is_dir(), name
            source["pretrained_model_name_or_path"] = str(model)
    manager = ComponentsManager()
    manager.enable_auto_cpu_offload(device="cuda:0")
    # Resolve every component from the shared snapshot and keep the Hub cache immutable.
    with TemporaryDirectory() as directory:
        (Path(directory) / "modular_model_index.json").write_text(json.dumps(index))
        blocks = ModularPipeline.from_pretrained(directory).blocks
        blocks.sub_blocks.pop("prompt_upsampler")
        pipe = blocks.init_pipeline(directory, components_manager=manager)
        assert isinstance(pipe, PImageOSSModularPipeline), type(pipe)
        assert "prompt_upsampler" not in pipe.blocks.sub_blocks
        print(f"snapshot {model}, blocks {list(pipe.blocks.sub_blocks)}", flush=True)
        if args.preflight:
            return
        pipe.load_components(dtype=torch.bfloat16, local_files_only=True)
        case = request["case"]
        width, height = map(int, case["size"].split("x"))
        # The same CPU generator as the native request's generator_device="cpu".
        generator = torch.Generator(device="cpu").manual_seed(case["seed"])
        image = pipe(prompt=case["prompt"], height=height, width=width, generator=generator, output="images")[0]
        assert image.size == (width, height)
        rgb = image.convert("RGB")
        assert any(low != high for low, high in rgb.getextrema())
        rgb.save(output / "diffusers-t2i.png")


if __name__ == "__main__":
    main()
