# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary #12358 block-0 self-attention probe (diagnostic only, no kernel or generation change).

``python -m tests.e2e.accuracy.lingbot_world.attention_probe --scene-dir <case dir> --device npu``

Reads the ``op_probe`` capture ``<case dir>/trace_sp1/ops`` (BF16 ``q_rope``/``k_rope``/``attn`` ``[.., T, H, D]``
and ``qkv`` ``[.., T, 3*H*D]``, V = last third) and writes a fresh ``<case dir>/attention`` (``--out`` overrides):
``<name>.<dtype>.npy`` (BF16 as raw ``uint16`` bits) plus ``metadata.json`` with shape, dtype and SHA-256 of each.

* ``fused_attn`` ``[T,H,D]`` / ``fused_selected`` ``[H,N,D]``: the backend's fused attention on the captured
  Q/K/V (NPU ``npu_fusion_attention`` TND; CUDA the pinned ``ar_diffusion_paged_attention`` with one T-token
  block; CPU a chunked reference), run twice (must repeat bit-exactly) and compared with the captured ``attn``.
* ``fused_zero_q`` (Q=0, real V), ``fused_ones_v`` (real Q, V=1), ``fused_zero_q_ones_v``: ``[H,N,D]``.
* ``fused_prob`` ``[H,N,T]`` FP32: effective probabilities read through ceil(T/D) one-hot V calls.
* ``common_{qk,logits,p}`` ``[H,N,T]`` FP32: CPU FP64 QK, QK/sqrt(D) and softmax, rounded once. A second
  backend passes ``--common <attention dir>`` to load them (hashes and Q/K/V operand hashes are verified).
* ``{fp32,bf16}_{qk,scale,softmax,pv}``: each explicit stage (``torch.bmm``/``* scale``/``torch.softmax``)
  alone from exact or common inputs; ``{fp32,bf16}_chain_{scale,softmax,pv}``: the stages chained per dtype.

N = 96 evenly spaced queries. Only the CPU device accepts a shape other than T=4680, H=40, D=128
(``--toy`` writes a small synthetic capture first).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

FULL = (4680, 40, 128)  # T, H, D of the first chunk/step, all keys visible
TOY = (200, 3, 16)
QUERIES = 96
COMMON = ("common_qk", "common_logits", "common_p")
PAGED = "vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention"  # home of ar_diffusion_paged_attention
BF16 = torch.bfloat16


def _host(tensor: torch.Tensor) -> np.ndarray:
    """CPU array of ``tensor``; BF16 as its raw ``uint16`` bits (the ``op_probe`` convention)."""
    tensor = tensor.detach().to("cpu").contiguous()
    return tensor.view(torch.int16).numpy().view(np.uint16) if tensor.dtype == BF16 else tensor.numpy()


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).data).hexdigest()


def _save(out: Path, table: dict[str, Any], name: str, tensor: torch.Tensor, shape: tuple[int, ...]) -> None:
    """Write ``<name>.<dtype>.npy`` and its manifest entry; fail on a wrong shape or a non-finite value."""
    if tuple(tensor.shape) != tuple(shape):
        raise RuntimeError(f"attention_probe: {name} is {tuple(tensor.shape)}, expected {tuple(shape)}")
    array = _host(tensor)
    finite = not ((array & 0x7F80) == 0x7F80).any() if tensor.dtype == BF16 else bool(np.isfinite(array).all())
    if not finite or name in table:
        raise RuntimeError(f"attention_probe: {name} is non-finite or written twice")
    dtype = str(tensor.dtype).removeprefix("torch.")
    np.save(out / f"{name}.{dtype}.npy", array, allow_pickle=False)
    table[name] = {"file": f"{name}.{dtype}.npy", "dtype": dtype, "shape": list(array.shape), "sha256": _sha(array)}


def _load(ops: Path, tensors: dict[str, Any], tag: str, tail: tuple[int, ...], size: int) -> torch.Tensor:
    """Captured BF16 tensor ``tag`` from an ``op_probe`` manifest; fail unless it ends in ``tail`` with ``size``."""
    entry = tensors[tag]
    array = np.load(ops / entry["file"], allow_pickle=False)
    if entry["dtype"] != "bfloat16" or array.dtype != np.uint16:
        raise RuntimeError(f"attention_probe: {tag} is {entry['dtype']}/{array.dtype}, expected BF16 uint16 bits")
    if tuple(array.shape[-len(tail) :]) != tail or array.size != size:
        raise RuntimeError(f"attention_probe: {tag} is {array.shape}, expected {size} elements ending in {tail}")
    return torch.from_numpy(array.view(np.int16)).view(BF16)


def _precision(kind: str) -> dict[str, Any]:
    """FP32 matmul at full precision: TF32 off (backend-neutral API) and, where exposed, Ascend HF32 off."""
    torch.set_float32_matmul_precision("highest")
    state: dict[str, Any] = {"float32_matmul_precision": torch.get_float32_matmul_precision()}
    if kind == "npu":
        import torch_npu

        board = torch_npu.npu.get_device_name(0)
        if board != "Ascend910B3":
            raise RuntimeError(f"attention_probe: expected Ascend910B3, got {board}")
        state["board"] = board
        for name in ("matmul", "conv"):
            backend = getattr(torch_npu.npu, name, None)
            if backend is None or not hasattr(backend, "allow_hf32"):
                state[f"npu_{name}_allow_hf32"] = "unsupported"
                continue
            backend.allow_hf32 = False
            state[f"npu_{name}_allow_hf32"] = bool(backend.allow_hf32)
    return state


def fused(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    """The backend's fused non-causal attention over ``[T, H, D]`` Q/K/V, every key visible; a black box."""
    tokens, heads, _ = query.shape
    if query.device.type == "npu":  # the call of the pinned NPU branch, minus its identity block gather
        import torch_npu

        return torch_npu.npu_fusion_attention(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            head_num=heads,
            input_layout="TND",
            actual_seq_qlen=[tokens],
            actual_seq_kvlen=[tokens],
            scale=float(scale),
            keep_prob=1.0,
        )[0]
    if query.device.type == "cuda":  # one block of T tokens, table [[0]], lengths [T]

        def meta(values: list[Any]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int32, device=query.device)

        return importlib.import_module(PAGED).ar_diffusion_paged_attention(
            query,
            key.unsqueeze(0),
            value.unsqueeze(0),
            block_table=meta([[0]]),
            query_start_loc=meta([0, tokens]),
            seq_lens=meta([tokens]),
            max_query_len=tokens,
            max_seq_len=tokens,
            softmax_scale=float(scale),
            causal=False,
        )
    # CPU fallback: the pinned reference arithmetic (FP32 logits and softmax, P cast to V's dtype), chunked.
    keys, values, outputs = key.float().permute(1, 2, 0), value.transpose(0, 1), []
    for start in range(0, tokens, 256):
        logits = torch.bmm(query[start : start + 256].float().transpose(0, 1), keys) * float(scale)
        outputs.append(torch.bmm(torch.softmax(logits, dim=-1).to(value.dtype), values).transpose(0, 1))
    return torch.cat(outputs)


def stages(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    common: dict[str, torch.Tensor],
    scale: float,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Explicit stages in ``dtype`` from FP32 ``[H,N,D]`` Q, ``[H,D,T]`` K, ``[H,T,D]`` V and the common inputs.

    ``qk``/``scale``/``softmax``/``pv`` each start from exact or common operands (rounded to ``dtype``);
    ``chain_*`` feeds each stage the previous one's own output.
    """
    q, k, v = query.to(dtype), keys.to(dtype), values.to(dtype)
    qk = torch.bmm(q, k)
    logits = qk * scale
    probability = torch.softmax(logits, dim=-1)
    return {
        "qk": qk,
        "scale": common["common_qk"].to(dtype) * scale,
        "softmax": torch.softmax(common["common_logits"].to(dtype), dim=-1),
        "pv": torch.bmm(common["common_p"].to(dtype), v),
        "chain_scale": logits,
        "chain_softmax": probability,
        "chain_pv": torch.bmm(probability, v),
    }


def write_toy(scene_dir: Path, shape: tuple[int, int, int] = TOY, seed: int = 0) -> None:
    """Small synthetic ``trace_sp1/ops`` capture in the ``op_probe`` schema, for CPU tests."""
    tokens, heads, dim = shape
    ops = scene_dir / "trace_sp1" / "ops"
    ops.mkdir(parents=True)
    generator = torch.Generator().manual_seed(seed)
    query, key = (torch.randn(1, *shape, generator=generator).to(BF16) for _ in range(2))
    qkv = torch.randn(1, tokens, 3 * heads * dim, generator=generator).to(BF16)
    value = qkv[0, :, 2 * heads * dim :].reshape(shape)
    attn = fused(query[0], key[0], value, dim**-0.5).unsqueeze(0)
    tensors: dict[str, Any] = {}
    for tag, tensor in (("qkv", qkv), ("q_rope", query), ("k_rope", key), ("attn", attn)):
        _save(ops, tensors, tag, tensor, tuple(tensor.shape))
    (ops / "manifest.json").write_text(json.dumps({"mode": "toy", "tensors": tensors}, indent=2) + "\n")


def run(scene_dir: Path, device: str, common: Path | None = None, out: Path | None = None) -> dict[str, Any]:
    """Probe the capture under ``scene_dir`` on ``device``; returns the metadata written to ``metadata.json``."""
    torch.set_num_threads(4)
    kind = device.split(":")[0]
    precision = _precision(kind)
    ops = scene_dir / "trace_sp1" / "ops"
    tensors = json.loads((ops / "manifest.json").read_text())["tensors"]
    shape = tuple(int(size) for size in tensors["q_rope"]["shape"][-3:])
    if len(shape) != 3 or (shape != FULL and kind != "cpu"):
        raise RuntimeError(f"attention_probe: q_rope is [T,H,D]={shape}, expected {FULL}")
    tokens, heads, dim = shape
    size, scale, count = tokens * heads * dim, dim**-0.5, min(QUERIES, tokens)
    tags = ("q_rope", "k_rope", "attn")
    query, key, captured = (_load(ops, tensors, tag, shape, size).reshape(shape) for tag in tags)
    qkv = _load(ops, tensors, "qkv", (3 * heads * dim,), 3 * size).reshape(tokens, 3 * heads * dim)
    value = qkv[:, 2 * heads * dim :].reshape(shape).contiguous()
    operands = {name: _sha(_host(tensor)) for name, tensor in (("q", query), ("k", key), ("v", value))}
    index = torch.arange(count) * tokens // count
    out = out or scene_dir / "attention"
    out.mkdir(parents=True)  # fresh output only: a stale directory fails here
    arrays: dict[str, Any] = {}
    selected, wide = (heads, count, dim), (heads, count, tokens)
    target = torch.device(device)
    info: dict[str, Any] = {"device": kind, "shape": list(shape), "query_index": index.tolist(), "scale": scale}
    info.update(torch=torch.__version__, precision=precision, operands=operands, captured_attn=_sha(_host(captured)))

    with torch.no_grad(), torch.autocast(kind, enabled=False):
        # --- fused black box: captured operands twice, then uniform / ones / one-hot V probes.
        q_dev, k_dev, v_dev, index_dev = (tensor.to(target) for tensor in (query, key, value, index))

        def pick(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.index_select(0, index_dev).transpose(0, 1).to("cpu")

        native = fused(q_dev, k_dev, v_dev, scale)
        repeat = fused(q_dev, k_dev, v_dev, scale).to("cpu")
        if native.dtype != BF16 or not np.array_equal(_host(native), _host(repeat)):
            raise RuntimeError(f"attention_probe: fused attention is {native.dtype} or did not repeat bit-exactly")
        _save(out, arrays, "fused_attn", native, shape)
        _save(out, arrays, "fused_selected", pick(native), selected)
        mismatch = int((_host(native) != _host(captured)).sum())
        info["fused"] = {
            "repeat_equal": True,
            "captured_equal": mismatch == 0,
            "captured_mismatched_elements": mismatch,
            "captured_max_abs_diff": float((native.to("cpu").float() - captured.float()).abs().max()),
        }
        del native, repeat
        zero_q, ones_v = torch.zeros_like(q_dev), torch.ones_like(v_dev)
        for name, q_probe, v_probe in (
            ("fused_zero_q", zero_q, v_dev),
            ("fused_ones_v", q_dev, ones_v),
            ("fused_zero_q_ones_v", zero_q, ones_v),
        ):
            _save(out, arrays, name, pick(fused(q_probe, k_dev, v_probe, scale)), selected)
        del zero_q, ones_v
        # Key lo+i is the one-hot e_i in every head, so output column i of a call is P[., ., lo+i].
        probability = torch.empty(wide)
        basis = torch.zeros(shape, dtype=BF16)
        for low in range(0, tokens, dim):
            width = min(dim, tokens - low)
            basis.zero_()
            basis[torch.arange(low, low + width), :, torch.arange(width)] = 1
            probability[:, :, low : low + width] = pick(fused(q_dev, k_dev, basis.to(target), scale)).float()[
                :, :, :width
            ]
        _save(out, arrays, "fused_prob", probability, wide)
        sums = probability.double().sum(dim=-1)
        info["fused"].update(basis_calls=math.ceil(tokens / dim), basis_last_columns=width)
        info["fused"].update(prob_row_sum_min=float(sums.min()), prob_row_sum_max=float(sums.max()))
        del q_dev, k_dev, v_dev, basis, probability

        # --- common stage inputs: CPU FP64 reference rounded once to FP32, or the other backend's copy.
        q_sel = query.index_select(0, index).transpose(0, 1).float()  # [H, N, D], exact upcast
        keys = key.permute(1, 2, 0).float().contiguous()  # [H, D, T]
        values = value.transpose(0, 1).float().contiguous()  # [H, T, D]
        reference: dict[str, torch.Tensor] = {}
        common_table: dict[str, Any] = {}
        if common is None:
            qk = torch.bmm(q_sel.double(), keys.double())
            logits = qk / math.sqrt(dim)
            reference = dict(zip(COMMON, (qk.float(), logits.float(), torch.softmax(logits, dim=-1).float())))
            for name, tensor in reference.items():
                _save(out, common_table, name, tensor, wide)
            del qk, logits
        else:
            source = json.loads((common / "metadata.json").read_text())
            same = source["operands"] == operands and source["shape"] == info["shape"]
            if not same or source["query_index"] != info["query_index"]:
                raise RuntimeError("attention_probe: --common was made from other Q/K/V operands, shape or queries")
            common_table = source["common"]
            for name in COMMON:
                entry = common_table[name]
                array = np.load(common / entry["file"], allow_pickle=False)
                if array.dtype != np.float32 or array.shape != wide or _sha(array) != entry["sha256"]:
                    raise RuntimeError(f"attention_probe: --common {name} does not match its manifest or {wide}")
                reference[name] = torch.from_numpy(array)
        info.update(common_source="computed" if common is None else "loaded", common=common_table)

        # --- explicit stages on the device, FP32 then BF16.
        q_sel, keys, values = (tensor.to(target) for tensor in (q_sel, keys, values))
        reference = {name: tensor.to(target) for name, tensor in reference.items()}
        for label, dtype in (("fp32", torch.float32), ("bf16", BF16)):
            for stage, tensor in stages(q_sel, keys, values, reference, scale, dtype).items():
                if tensor.dtype != dtype:
                    raise RuntimeError(f"attention_probe: {label}_{stage} came back as {tensor.dtype}")
                _save(out, arrays, f"{label}_{stage}", tensor, selected if stage.endswith("pv") else wide)

    info["arrays"] = arrays
    (out / "metadata.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"attention probe: {len(arrays)} arrays on {kind}, fused {info['fused']}", flush=True)
    return info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene-dir", type=Path, required=True, help="case directory holding trace_sp1/ops")
    parser.add_argument("--device", default="npu", help="npu, cuda or cpu (optionally with an index)")
    parser.add_argument("--common", type=Path, help="attention directory that holds the common stage inputs")
    parser.add_argument("--out", type=Path, help="output directory (default <scene-dir>/attention); must not exist")
    parser.add_argument("--toy", action="store_true", help="CPU only: write a small synthetic capture first")
    args = parser.parse_args(argv)
    if args.toy:
        if args.device != "cpu":
            parser.error("--toy needs --device cpu")
        write_toy(args.scene_dir)
    run(args.scene_dir, args.device, args.common, args.out)


if __name__ == "__main__":
    main()
