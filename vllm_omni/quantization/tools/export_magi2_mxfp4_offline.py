#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Export a serialized (offline) MXFP4 W4A8 checkpoint for sand-ai/MAGI-2-preview.

Runs the validated online quantization once — the exact serving code path
(``Magi2PreviewTransformer.load_weights`` with its streaming per-module
quantization) — then serializes the post-quant parameters:

  quantized modules : uint8 ``(E*N, K/2)`` FP4 pairs + ``(E*N, K/32)`` E8M0
                      groups (grouped linears); ``(E, N, K/2)`` / ``(E, N,
                      K/32)`` (MoE experts). Byte-identical to what
                      ``npu_w4a8_pack_weight`` produces, which is exactly what
                      the serialized loading path expects.
  everything else   : copied through unchanged (fp32 router, BF16 dense
                      tensors, norms, embeddings).

The 114B-parameter checkpoint does not fit a single 86G card in BF16, so the
export runs one pass per MoE-head (EP) shard with a faked ep group — the same
contiguous row slicing serving applies — and concatenates the shard rows back
into the full released layout. Dense tensors are identical in every pass and
are taken from the first one.

The output tree keeps the released component layout (``preview/`` is written
fresh; ``text_encoder``/``vae``/``turbo_vae``/``stable-audio-open-1.0``/
``refiner`` are symlinked to the source tree) and injects
``quantization_config`` into ``preview/config.json``, so ``vllm serve``
auto-detects the serialized checkpoint with no CLI quant config (the CLI
preset ``--diffusion-quantization-config '{"quant_method":"w4a8_mxfp4",
"is_checkpoint_mxfp4_serialized":true}'`` is accepted too).

Usage (in the dev container, ONE free NPU card with >= ~65G free HBM):
  python vllm_omni/quantization/tools/export_magi2_mxfp4_offline.py \\
      --model  /mnt/sdb1/magi2/MAGI-2-preview \\
      --output /mnt/sdb1/magi2/MAGI-2-preview-w4a8mxfp4-offline
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

SYMLINKED_COMPONENTS = (
    "text_encoder",
    "vae",
    "turbo_vae",
    "stable-audio-open-1.0",
    "refiner",
    "README.md",
)
COPIED_FILES = ("transformer/config.json",)

# Injected into preview/config.json so serving auto-detects offline mode.
OFFLINE_QUANT_CONFIG = {
    "quant_method": "w4a8_mxfp4",
    "is_checkpoint_mxfp4_serialized": True,
    "act_quant": "fp8",
}

# Contiguous row-concatenated (head,expert) tensors across EP shards.
_EP_CONCAT_SUFFIXES = (
    ".moe_mlp.gate",
    ".moe_mlp.router.expert_bias",
    ".moe_mlp.router.expert_bias_ema",
)


def _iter_shard_tensors(model_root: Path, weight_map: dict[str, str]):
    """Yield (name, tensor) reading the source preview shards once per pass."""
    from safetensors.torch import load_file

    by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(key)
    for shard in sorted(by_shard):
        tensors = load_file(str(model_root / "preview" / shard))
        for key in sorted(by_shard[shard]):
            yield key, tensors.pop(key)
        del tensors


def _export_ep_shard(
    model_root: Path, weight_map: dict[str, str], ep_rank: int, ep_world: int, device: str
) -> dict[str, torch.Tensor]:
    """Quantize one EP shard through the real serving load path; return its state."""
    from vllm_omni.diffusion.models.magi2.configuration_magi2 import MAGI2_PREVIEW_CONFIG
    from vllm_omni.diffusion.models.magi2.layers.native import mh_moe as mh_moe_native
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer
    from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4Config

    fake_ep_group = Magi2ParallelGroup(None, ep_world, ep_rank)
    real_get_ep_group = mh_moe_native.get_magi2_ep_group
    mh_moe_native.get_magi2_ep_group = lambda: fake_ep_group
    try:
        with torch.device(device):
            model = Magi2PreviewTransformer(MAGI2_PREVIEW_CONFIG, quant_config=DiffusionMXFP4Config(act_quant="fp8"))
        model.load_weights(_iter_shard_tensors(model_root, weight_map))
        # Copy out to host BEFORE releasing the model: keeping NPU tensors
        # alive across passes was the cross-pass leak that OOM'd the first
        # export attempt (each shard's state stayed resident while the next
        # model constructed on top of it).
        state = {name: tensor.detach().cpu() for name, tensor in model.state_dict(keep_vars=True).items()}
        del model
        # nn.Module graphs contain reference cycles; without an explicit
        # collection each pass's NPU tensors linger and the next model lands
        # on top of them (observed ~4G/pass drift -> OOM by pass 5).
        import gc

        gc.collect()
        torch.npu.empty_cache()
        return state
    finally:
        mh_moe_native.get_magi2_ep_group = real_get_ep_group


def _checkpoint_form(name: str, tensor: torch.Tensor) -> tuple[str, torch.Tensor]:
    """Relayout one post-quant tensor into its serialized checkpoint shape."""
    if tensor.dtype is torch.uint8:
        if name.endswith("_scale") or name.endswith(".weight_scale"):
            # (E, N, K/64, 2) -> (E, N, K/32) [MoE kept 3-D; grouped flattened].
            flat = tensor.reshape(*tensor.shape[:-2], -1)
            if ".moe_mlp." not in name:
                flat = flat.reshape(-1, flat.shape[-1])
            return name, flat.contiguous()
        if name.endswith((".moe_mlp.W_gate", ".moe_mlp.W_up", ".moe_mlp.W_down")):
            return name, tensor.contiguous()  # already (E, N, K/2)
        # Grouped linear packed weight: (E, N, K/2) -> (E*N, K/2).
        return name, tensor.reshape(-1, tensor.shape[-1]).contiguous()
    return name, tensor.contiguous()


def _merge_shards(shards: list[dict[str, torch.Tensor]], full_rows: int) -> dict[str, torch.Tensor]:
    """Concatenate EP row slices; dense tensors are identical across shards.

    ``full_rows`` = num_heads * num_experts of the released checkpoint: when
    the export sharding pads the head axis (e.g. 12 heads over 8 shards → 16),
    the trailing padding rows produced by the padded shards are dropped.
    """
    merged: dict[str, torch.Tensor] = {}
    for name in shards[0]:
        parts = [shard[name] for shard in shards]
        if any(
            name.endswith(suffix)
            or name.endswith((".moe_mlp.W_gate", ".moe_mlp.W_up", ".moe_mlp.W_down"))
            or name.endswith((".moe_mlp.W_gate_scale", ".moe_mlp.W_up_scale", ".moe_mlp.W_down_scale"))
            for suffix in _EP_CONCAT_SUFFIXES
        ):
            concatenated = torch.cat(parts, dim=0)
            if concatenated.shape[0] > full_rows:
                concatenated = concatenated[:full_rows]
            merged[name] = concatenated.contiguous()
        else:
            merged[name] = parts[0]
    return merged


def _save_sharded(tensors: dict[str, torch.Tensor], out_preview: Path, max_shard_bytes: int) -> None:
    from safetensors.torch import save_file

    weight_map: dict[str, str] = {}
    current: dict[str, torch.Tensor] = {}
    current_bytes = 0
    shard_index = 0

    def flush() -> None:
        nonlocal current, current_bytes, shard_index
        if not current:
            return
        shard_index += 1
        fname = f"model-{shard_index:05d}-of-XXXXX.safetensors"
        save_file({k: v for k, v in current.items()}, str(out_preview / fname))
        for key in current:
            weight_map[key] = fname
        current, current_bytes = {}, 0

    for name, tensor in tensors.items():
        nbytes = tensor.numel() * tensor.element_size()
        if current and current_bytes + nbytes > max_shard_bytes:
            flush()
        current[name] = tensor
        current_bytes += nbytes
    flush()

    # Rename placeholders to the final "of-NNNNN" form.
    total = shard_index
    for index in range(1, total + 1):
        placeholder = f"model-{index:05d}-of-XXXXX.safetensors"
        final = f"model-{index:05d}-of-{total:05d}.safetensors"
        (out_preview / placeholder).rename(out_preview / final)
    for key, shard in list(weight_map.items()):
        weight_map[key] = shard.replace("XXXXX", f"{total:05d}")

    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    (out_preview / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=1)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="source MAGI-2-preview tree (BF16 preview/)")
    parser.add_argument("--output", required=True, help="output tree to create")
    parser.add_argument(
        "--ep-world", type=int, default=4, help="EP shards per pass (default 4, matching the serving topology)"
    )
    parser.add_argument("--device", default="npu:0", help="export device")
    parser.add_argument("--max-shard-bytes", type=int, default=5 << 30, help="output shard size cap (default 5G)")
    args = parser.parse_args()

    model_root = Path(args.model)
    output_root = Path(args.output)
    preview_src = model_root / "preview"
    index_path = preview_src / "model.safetensors.index.json"
    if not index_path.is_file():
        print(f"missing {index_path}", file=sys.stderr)
        return 2

    import torch_npu  # noqa: F401  (fails fast outside an NPU environment)

    weight_map = json.loads(index_path.read_text())["weight_map"]
    from vllm_omni.diffusion.models.magi2.configuration_magi2 import MAGI2_PREVIEW_CONFIG

    full_rows = MAGI2_PREVIEW_CONFIG.moe.num_heads * MAGI2_PREVIEW_CONFIG.moe.num_experts
    print(f"[export] source keys: {len(weight_map)}; EP shards: {args.ep_world}; device: {args.device}")

    shards = []
    for ep_rank in range(args.ep_world):
        started = time.time()
        state = _export_ep_shard(preview_src.parent, weight_map, ep_rank, args.ep_world, args.device)
        elapsed = time.time() - started
        print(f"[export] EP shard {ep_rank + 1}/{args.ep_world} quantized in {elapsed:.0f}s ({len(state)} tensors)")
        shards.append(state)

    merged = _merge_shards(shards, full_rows)
    del shards
    checkpoint = dict(_checkpoint_form(name, tensor) for name, tensor in merged.items())
    del merged

    out_preview = output_root / "preview"
    out_preview.mkdir(parents=True, exist_ok=True)
    _save_sharded(checkpoint, out_preview, args.max_shard_bytes)

    # preview/config.json: keep any existing fields, inject the offline marker.
    config: dict = {}
    src_config = preview_src / "config.json"
    if src_config.is_file():
        config = json.loads(src_config.read_text())
    config["quantization_config"] = dict(OFFLINE_QUANT_CONFIG)
    (out_preview / "config.json").write_text(json.dumps(config, indent=1))

    for relpath in COPIED_FILES:
        src = model_root / relpath
        if src.is_file():
            (output_root / relpath).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, output_root / relpath)
    for name in SYMLINKED_COMPONENTS:
        src = model_root / name
        dst = output_root / name
        if src.exists() and not dst.exists():
            # Relative target: the tree is bind-mounted at a different path
            # inside serving containers (e.g. /model), where absolute host
            # symlinks would not resolve.
            dst.symlink_to(os.path.relpath(src.resolve(), start=output_root))

    total_bytes = sum(t.numel() * t.element_size() for t in checkpoint.values())
    packed = sum(t.numel() for t in checkpoint.values() if t.dtype is torch.uint8)
    gigabytes = total_bytes / 2**30
    print(f"[export] wrote {len(checkpoint)} tensors ({gigabytes:.1f}G, {packed} packed elements) to {out_preview}")
    print("[export] serve with: vllm serve <tree> --omni --model-class-name Magi2Pipeline ...")
    print("[export] offline checkpoints are auto-detected via preview/config.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
