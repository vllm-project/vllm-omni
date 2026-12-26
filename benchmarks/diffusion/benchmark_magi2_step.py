# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Time one MAGI-2 Preview denoise step with random weights in the released per-layer shapes.

Run it on each checkout with the same arguments to compare them. ``--save-output`` on one checkout and
``--compare`` on the other report the relative L2 between their step outputs for the same weights and inputs.
``--attention native`` and ``--moe native`` replace one platform layer with the native reference, so the
platform layers' latency can be attributed one at a time on the same checkout.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from vllm_omni.diffusion.models.magi2 import attention as magi_attention
from vllm_omni.diffusion.models.magi2 import modeling_magi2
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2MoEConfig, Magi2PreviewConfig
from vllm_omni.diffusion.models.magi2.layers import MultiModalityRMSNorm
from vllm_omni.diffusion.models.magi2.layers.native import varlen_attention_with_sink as native_attention
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import Magi2MultiHeadMoE as NativeMoE
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer
from vllm_omni.diffusion.models.magi2.preview_data_proxy import Magi2DataProxy, Magi2PreviewDataProxyConfig
from vllm_omni.diffusion.models.magi2.sampler_magi2 import CFGConfig, Magi2PreviewSampler

SHAPES = {"272p_10s": (32, 250), "272p_2.5s": (8, 63)}
TEXT_TOKENS = 256


def build_model(layers: int, seed: int, device: torch.device) -> Magi2PreviewTransformer:
    config = Magi2PreviewConfig(
        num_layers=layers,
        multimodal_layers=(0,),
        moe=Magi2MoEConfig(layers=tuple(range(1, layers))),
        params_dtype=torch.bfloat16,
    )
    with torch.device(device):
        model = Magi2PreviewTransformer(config)
    generator = torch.Generator(device=device).manual_seed(seed)
    for parameter in model.parameters():
        noise = torch.randn(parameter.shape, generator=generator, device=device, dtype=torch.float32)
        parameter.copy_(noise.to(parameter.dtype) * 0.02)
    for module in model.modules():
        if isinstance(module, MultiModalityRMSNorm):
            module.weight.zero_()
        elif isinstance(module, NativeMoE):
            module.router.expert_bias.zero_()
            module.router.expert_bias_ema.zero_()
            module.prepare_bf16_weights()
    return model.eval()


def compile_model(model: Magi2PreviewTransformer, mode: str, cache_dir: Path) -> None:
    if mode == "torch":
        model.compile_regions(fullgraph=True, dynamic=True, options={"emulate_precision_casts": True})
    elif mode in ("magi-piecewise", "magi-full"):
        from vllm_omni.diffusion.models.magi2.magi_compile_integration import (
            Magi2CompilerSettings,
            maybe_compile_magi2_transformer,
        )

        settings = Magi2CompilerSettings(
            backend="magi",
            cudagraph_mode="FULL" if mode == "magi-full" else "PIECEWISE",
            cache_root_dir=str(cache_dir),
        )
        if not maybe_compile_magi2_transformer(
            model, settings=settings, dynamic=True, options={"emulate_precision_casts": True}
        ):
            raise RuntimeError(f"MagiCompiler did not compile the transformer for {mode}")


def step_inputs(frames: int, audio_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    shapes = {
        "latent": (1, 48, frames, 16, 28),
        "audio_latent": (1, audio_len, 64),
        "txt_feat": (1, TEXT_TOKENS, 5120),
        "null_txt_feat": (1, TEXT_TOKENS, 5120),
    }
    return {
        name: torch.randn(shape, generator=generator).to(device=device, dtype=torch.bfloat16)
        for name, shape in shapes.items()
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=10, help="Transformer layers: 1 multimodal, the rest MoE")
    parser.add_argument("--shape", choices=sorted(SHAPES), nargs="+", default=list(SHAPES))
    parser.add_argument("--mode", choices=["eager", "torch", "magi-piecewise", "magi-full"], default="torch")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=131)
    parser.add_argument("--cache-dir", type=Path, default=Path("magi2_step_cache"))
    parser.add_argument("--save-output", type=Path, help="Save the untimed step output of each shape here")
    parser.add_argument("--compare", type=Path, help="Directory of another checkout's --save-output")
    parser.add_argument("--json", type=Path, help="Write the result record here as well")
    parser.add_argument("--attention", choices=["platform", "native"], default="platform")
    parser.add_argument("--moe", choices=["platform", "native"], default="platform")
    args = parser.parse_args()

    if args.attention == "native":
        magi_attention.varlen_attention_with_sink = native_attention
    if args.moe == "native":
        modeling_magi2.Magi2MultiHeadMoE = NativeMoE
    device = torch.device(torch.accelerator.current_accelerator().type, 0)
    model = build_model(args.layers, args.seed, device)
    compile_model(model, args.mode, args.cache_dir)
    sampler = Magi2PreviewSampler(model, Magi2DataProxy(Magi2PreviewDataProxyConfig()))
    record = {
        "mode": args.mode,
        "layers": args.layers,
        "seed": args.seed,
        "torch": torch.__version__,
        "device": torch.accelerator.current_accelerator().type,
        "attention": magi_attention.varlen_attention_with_sink.__module__,
        "moe": modeling_magi2.Magi2MultiHeadMoE.__module__,
        "shapes": {},
    }
    for shape in args.shape:
        frames, audio_len = SHAPES[shape]
        step = sampler.prepare_model_input(
            **step_inputs(frames, audio_len, device), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        )
        torch.accelerator.synchronize()
        torch.accelerator.reset_peak_memory_stats(device)
        start = time.perf_counter()
        output = sampler.forward(step)
        torch.accelerator.synchronize()
        first_step_ms = (time.perf_counter() - start) * 1000
        for _ in range(args.warmup - 1):
            sampler.forward(step)
        times = []
        for _ in range(args.steps):
            begin, end = torch.Event(enable_timing=True), torch.Event(enable_timing=True)
            begin.record()
            sampler.forward(step)
            end.record()
            end.synchronize()
            times.append(begin.elapsed_time(end))
        result = {
            "first_step_ms": first_step_ms,
            "times_ms": times,
            "median_ms": statistics.median(times),
            "stdev_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
            "peak_allocated_bytes": torch.accelerator.max_memory_allocated(device),
        }
        output = [tensor.float().cpu() for tensor in output]
        if args.save_output:
            args.save_output.mkdir(parents=True, exist_ok=True)
            torch.save(output, args.save_output / f"{shape}.pt")
        if args.compare:
            reference = torch.load(args.compare / f"{shape}.pt", weights_only=True)
            result["relative_l2_vs_compare"] = [
                ((mine - ref).norm() / ref.norm()).item() for mine, ref in zip(output, reference, strict=True)
            ]
        record["shapes"][shape] = result
    text = json.dumps(record)
    print(text)
    if args.json:
        args.json.write_text(text)


if __name__ == "__main__":
    main()
