#!/usr/bin/env python3
"""Attach a pruned-base Turbo AdaLN LoRA to a curve-AdaLN H3 model.

The LoRA targets ``transformer_blocks.N.adaln_proj.linear`` with
A ``[rank, 2688]`` / B ``[96768, rank]``. The curve base consumes 8-dim rows,
so the LoRA delta is computed from a separate ``silu_t_emb_grid [G, 2688]``
and added to the FP32 projection output by ``MiniMaxH3AdalnProj``.

This module is a helper; call it after the model weights are loaded:

    from apply_curve_lora import apply_curve_adaln_lora
    apply_curve_adaln_lora(model, lora_path, egrid_path, strength=1.0)
"""

from __future__ import annotations

import argparse

import torch
from safetensors import safe_open

PREFIX = "transformer_blocks."
SUFFIX = ".adaln_proj.linear"


def _locate_adaln(base: str):
    """Map an AdaLN key base to ('block', N) or ('final', None).

    Accepts diffusers (`transformer_blocks.N` / `norm_out.linear`) and native
    (`blocks.N` / `final_layer...`, with an optional `diffusion_model.` prefix).
    """
    if base.startswith("diffusion_model."):
        base = base[len("diffusion_model."):]
    if base.startswith("transformer_blocks."):
        rest = base[len("transformer_blocks."):]
        return "block", int(rest.split(".", 1)[0])
    if base.startswith("blocks."):
        rest = base[len("blocks."):]
        return "block", int(rest.split(".", 1)[0])
    if base.startswith("norm_out.linear") or base.startswith("final_layer."):
        return "final", None
    return None, None


def apply_curve_adaln_lora(
    model,
    lora_path: str,
    egrid_path: str | None = None,
    strength: float = 1.0,
) -> int:
    """Attach AdaLN LoRA(s) to a curve model.

    Supports two checkpoint formats:
    - 2688-dim (Turbo-Fusion): needs ``egrid_path``; A[B,2688].
    - curve-native (Dasiwa/10ErosMax curveproj1025): A[B,8], optional `diff_b`.
    """
    egrid = None
    if egrid_path is not None:
        with safe_open(egrid_path, framework="pt", device="cpu") as f:
            egrid = f.get_tensor("silu_t_emb_grid").float()

    applied = 0
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for key in sorted(keys):
            a_suffix = None
            for candidate in (".lora_A.default.weight", ".lora_A.weight"):
                if key.endswith(candidate):
                    a_suffix = candidate
                    break
            if a_suffix is None:
                continue
            base = key[: -len(a_suffix)]
            if not base.endswith(".adaln_proj.linear") and not base.startswith("norm_out.linear"):
                continue
            kind, block = _locate_adaln(base)
            if kind is None:
                continue
            b_key = base + (".lora_B.default.weight" if a_suffix == ".lora_A.default.weight" else ".lora_B.weight")
            a = f.get_tensor(key).float()
            b = f.get_tensor(b_key).float()
            alpha_key = base + ".alpha"
            if alpha_key in keys:
                alpha = float(f.get_tensor(alpha_key).reshape(-1)[0])
            else:
                alpha = float(a.shape[0])
            rank = int(a.shape[0])
            module = model.final_layer.adaln_proj if kind == "final" else model.blocks[block].adaln_proj
            expected_out = module.linear.out_features
            if b.shape != (expected_out, rank):
                raise ValueError(f"{base}: unexpected B shape {tuple(b.shape)} vs out={expected_out}")
            if a.shape[1] == 8:
                diff_b_key = base + ".diff_b"
                diff_b = f.get_tensor(diff_b_key).float() if diff_b_key in keys else None
                module.set_curve_lora_native(a, b, diff_b, strength * alpha / rank)
            elif a.shape[1] == 2688:
                if egrid is None:
                    raise ValueError(f"{base}: 2688-dim AdaLN LoRA needs an egrid")
                module.set_curve_lora(a, b, egrid, strength * alpha / rank)
            else:
                raise ValueError(f"{base}: unexpected A shape {tuple(a.shape)}")
            applied += 1
    if applied == 0:
        raise ValueError(f"no curve AdaLN LoRA pairs found in {lora_path}")
    return applied

def _self_test() -> int:
    """Shape-only test with dummy modules; does not need a full model."""
    class DummyAdaln:
        def __init__(self):
            self.calls = []

        def set_curve_lora(self, a, b, egrid, scale):
            self.calls.append((tuple(a.shape), tuple(b.shape), tuple(egrid.shape), scale))

    class DummyBlock:
        def __init__(self):
            self.adaln_proj = DummyAdaln()

    class DummyModel:
        def __init__(self):
            self.blocks = [DummyBlock() for _ in range(50)]

    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--egrid", required=True)
    args = ap.parse_args()
    model = DummyModel()
    n = apply_curve_adaln_lora(model, args.lora, args.egrid)
    print("applied", n, "first", model.blocks[0].adaln_proj.calls[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
