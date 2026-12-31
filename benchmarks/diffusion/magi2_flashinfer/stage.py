# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage a private worker tree for the release container or the current checkout."""

import argparse
import hashlib
import importlib.util
import shutil
from pathlib import Path

PIN = "09d7b8cda95d53a1cdbcbba37bad7186979c3125"


def check_pin():
    root = Path(importlib.util.find_spec("flashinfer").origin).parent / "fused_moe/multi_head_latent_moe"
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != "2070690455759ce5d77a7a455088bf7a316170b529b9c5363ad82c9398b6363a":
        raise RuntimeError(f"Mount the FlashInfer multi_head_latent_moe package from {PIN}")


def replace_once(path, before, after):
    text = path.read_text()
    if text.count(before) != 1:
        raise ValueError(f"Unexpected vLLM-Omni source in {path}: {before}")
    path.write_text(text.replace(before, after))


def stage(output, source, adapter):
    dst = output / "vllm_omni"
    shutil.copytree(source, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    magi = dst / "diffusion/models/magi2"
    cuda = magi / "layers/cuda"
    legacy = (magi / "modeling_magi2_base.py").is_file()
    if legacy:
        model = magi / "modeling_magi2_base.py"
        if (
            hashlib.sha256(model.read_bytes()).hexdigest()
            != "553ccd7affab4bd83587bc6331e9b0200ead64ed39c0df239b089e9138a173fc"
        ):
            raise RuntimeError("Expected the magi-2 release container (b2c3ad414)")
        replace_once(
            model, "_local_experts(self, x: torch.Tensor)", "_local_experts(self, x: torch.Tensor, video_rows=None)"
        )
        replace_once(
            model, "return self.flashinfer(x)", "return self.flashinfer(x, video_rows=video_rows, route=self._route)"
        )
        replace_once(
            model,
            "x: torch.Tensor, split_sizes: list[int] | None = None)",
            "x: torch.Tensor, split_sizes: list[int] | None = None, *, video_rows=None)",
        )
        if model.read_text().count("self._local_experts(heads)") != 2:
            raise ValueError("Unknown EP implementation")
        model.write_text(
            model.read_text().replace("self._local_experts(heads)", "self._local_experts(heads, video_rows)")
        )
        replace_once(
            model,
            "self.moe_mlp(self.split_linear(x), ctx.split_sizes)",
            "self.moe_mlp(self.split_linear(x), ctx.split_sizes, video_rows=ctx.video_rows)",
        )
        replace_once(
            cuda / "base_rows_sm103.py", "bank._local_experts(heads)", "bank._local_experts(heads, ctx.video_rows)"
        )
        shutil.copyfile(adapter / "flashinfer_moe.py", cuda / "base_flashinfer.py")
        shutil.copyfile(adapter / "protected_nvfp4.py", cuda / "protected_nvfp4.py")
        pipeline = magi / "pipeline_magi2_base.py"
        cls = "Magi2BasePipeline"
    else:
        if "MAGI2_NVFP4_PROTECT_NONVIDEO" not in (cuda / "flashinfer_moe.py").read_text():
            raise ValueError("Use this checkout for the current MAGI-2 pipeline")
        pipeline = magi / "pipeline.py"
        cls = "Magi2VideoPipeline"
    with pipeline.open("a") as f:
        f.write(f"\nimport magi2_nvfp4_metrics\nmagi2_nvfp4_metrics.install({cls}, legacy={legacy})\n")
    return cls


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("output", type=Path)
    args.add_argument("adapter", type=Path)
    args.add_argument("--source", type=Path)
    opts = args.parse_args()
    check_pin()
    src = opts.source or Path(importlib.util.find_spec("vllm_omni").origin).parent
    print(stage(opts.output, src, opts.adapter))
