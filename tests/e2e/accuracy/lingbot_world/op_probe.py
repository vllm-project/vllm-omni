# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary #12358 operator probe: full block-0 activations of the first measured step.

``install_ops(source)`` patches ``lingbot_world/transformer.py`` *in an isolated
checkout only* and copies this file to the checkout root. Call it after
``install_trace.install`` and ``head_probe.install_head``, with or without
``sp1_stage.install_staging``: no anchor touches the block loop those rewrite.

Every edit is an exactly-once replacement. The taps assign
``x = op_probe.boundary(tag, x)``: ``boundary`` returns its argument untouched and
saves it only inside the window ``begin()`` opens at ``_forward`` entry -- the first
forward with ``lingbot_trace._TRACE.active`` at chunk 0 / step 0 on the writer rank --
and ``end()`` closes when the first block returns. Later sessions capture nothing.

THIS COPY ALSO CHANGES NUMERICS (mode ``fp32_residual_rope_attention``, the only mode): the
FP32 residual below, FP32 paged self-attention after the KV gather, and FP32 RoPE on Ascend (every block, every
forward, leased or not; CUDA, CPU and every other device run their original code):

* ``_rotary_embedding`` builds the Ascend tables as FP32 instead of the model dtype
  (BF16), through the existing path: FP64 CPU tables, ``.float()``, device cast, cache;
* ``_LingBotRotaryEmbedding.forward`` no longer calls the fused ``npu_rotary_mul``
  there: with autocast disabled, BF16 Q/K are promoted to FP32 and rotated against the
  FP32 tables by ``RotaryEmbeddingWan.forward_native`` (adjacent-pair real arithmetic,
  ``x1*cos - x2*sin, x1*sin + x2*cos``); the FP32 result is rounded once back to BF16.

``rope_in``/``rope_out`` fail the run unless Q/K arrive BF16 on ``npu``, both tables
are FP32 and the rotation is FP32; ``end()`` requires FP32 ``rope_cos``/``rope_sin``,
BF16 ``q_rope``/``k_rope`` and exactly two FP32 rotations in block 0 on Ascend.

The five residual ``isolation`` edits make the eager Ascend path (``device.type == "npu"``, no leased
post-attention) of *every* block, in *every* forward, carry its running residual in
FP32 instead of rounding it to BF16 after each of the four branch additions:

* after self-attention: the BF16/FP32 residual plus the FP32 gated branch is kept FP32;
* camera: ``(1 + scale)`` is still formed (rounded) in BF16, then promoted; the
  product and the shift addition are FP32;
* ``norm3`` (affine, BF16 weights) receives a BF16 *copy* of the residual and its
  output, the whole cross-attention branch, stays BF16; the branch is added in FP32;
* FFN internals are unchanged; ``ffn * gate`` and the addition were already FP32, and
  the result is no longer rounded.

So block 0 receives the BF16 patch embedding, blocks 1..39 and the affine-free head
norm receive FP32. ``norm1``/``norm2`` already ran on an FP32 copy
(``preserve_residual_dtype`` stays true on Ascend) and now read the FP32 residual
itself. The leased path and every non-Ascend device execute their original statements.
``isolate``/``fp32``/``bf16`` fail the run if a residual is not FP32 or the ``norm3``
input is not a BF16 cast of an FP32 residual; ``end()`` additionally requires the
block-0 residual tags to be FP32 and ``norm3`` BF16 on Ascend. An SP1 capture made
with this copy is therefore *not* the product's SP1 numerics.

Output: ``<LB_TRACE>/ops/<tag>.<dtype>.npy`` (BF16 as raw ``uint16`` bits, every
other dtype as-is, no pickle) plus ``manifest.json`` (``mode`` and the tensors in
capture order). A repeated tag, a stale ``ops`` directory, or a missing required tag
fails the run.

Notes for a local playback that monkeypatches ``boundary``: ``rope_cos``/``rope_sin``
are backend-specific tables (FP32 on Ascend in this mode -- BF16 there before it --
and FP64 on CUDA) and belong to the RoPE operator, so compare but do not force them;
``q_rope``/``k_rope`` stay BF16 on Ascend; the residual tags
(``attn_res``, ``cam_res``, ``cross_res``, ``block0``) are FP32 on Ascend in this mode
(they were BF16 there before it) and FP32 on CUDA; ``norm3`` is BF16 on Ascend;
``norm1``/``norm2`` are FP32 ``[B, frames, tokens, D]``; ``text_proj`` and the
cross K/V come from the cache when the text was projected outside this forward.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    import torch

MODULE = "op_probe.py"
MARKER = "# --- temporary #12358 operator probe (op_probe), do not commit ---"
TRACE_MARKER = "# --- temporary #12225 diagnostic (lingbot_trace), do not commit ---"
TRANSFORMER = ("vllm_omni", "diffusion", "models", "lingbot_world", "transformer.py")
OPTIONAL = frozenset({"text_proj"})  # absent when the request's text K/V is already cached
MODE = "fp32_residual_rope_attention"
# Block-0 dtypes this mode must produce on Ascend; checked by end().
ISOLATED = {
    **dict.fromkeys(("attn_res", "cam_res", "cross_res", "block0", "rope_cos", "rope_sin"), "float32"),
    **dict.fromkeys(("norm3", "q_rope", "k_rope"), "bfloat16"),
}
ROPE_ROTATIONS = 2  # block 0 rotates Q and K once each
REQUIRED_COUNT = 37  # the tag contract of this probe; no RoPE edit may add or drop a boundary


def _keep(anchor: str) -> tuple[str, str]:
    """After ``anchor``, keep the residual FP32 in isolation instead of rounding it to ``residual_dtype``."""
    indent = anchor[: len(anchor) - len(anchor.lstrip())]
    return (
        f"{anchor}{indent}if preserve_residual_dtype:\n",
        f"{anchor}{indent}if op_fp32:\n"
        f"{indent}    hidden_states = op_probe.fp32(hidden_states)\n"
        f"{indent}elif preserve_residual_dtype:\n",
    )


def _tap(anchor: str, *taps: str, before: bool = False) -> tuple[str, str]:
    """Add ``var = op_probe.boundary("tag", var)`` per ``tag=var`` after/before ``anchor``, at its indentation."""
    line = anchor.split("\n")[0 if before else -1]
    indent = line[: len(line) - len(line.lstrip())]
    lines = [f'{indent}{var} = op_probe.boundary("{tag}", {var})' for tag, var in (tap.split("=") for tap in taps)]
    return anchor, "\n".join([*lines, anchor] if before else [anchor, *lines])


_ENTRY = "        if not isinstance(update_cache, bool):"
_MOD = (
    "        normalized = (normalized * (1 + scale_{0}) + shift_{0})"
    ".flatten(1, 2).to(self.self_attn.norm_q.weight.dtype)"
)
_NORM = "        normalized = self.norm{0}(norm_input).float().unflatten(1, (num_frames, tokens_per_frame))"
_SELF_O = "        return self.o(output.flatten(2, 3))\n"
_CROSS = "        output = self.attn(query, key, value)"
_CROSS_O = "        return self.o(output.flatten(2, 3)), cache"
_CAM = "        return self.cam_scale_layer(camera_features), self.cam_shift_layer(camera_features)"
_NORM3 = "                cross_normalized = self.norm3(hidden_states)"
_RETURN = "        return hidden_states, cast(LingBotAttentionCache, cross_cache)"
_RESIDUAL = "        residual_dtype = hidden_states.dtype"
_ATTN_SUM = "                hidden_states = hidden_grid.flatten(1, 2)\n"
_FFN_SUM = "        hidden_states = (hidden_grid + ffn_output * gate_ffn).flatten(1, 2)\n"
_CAM_SUM = (
    "                hidden_states = (1 + camera_scale) * hidden_states + camera_shift\n"
    "                if preserve_residual_dtype:\n"
    "                    hidden_states = hidden_states.to(residual_dtype)\n"
)
_TABLE = '        table_dtype = torch.float64 if device.type in ("cpu", "cuda") else dtype\n'
_ROTATE = (
    '        if value.device.type not in ("cpu", "cuda"):\n            return self.wan_rotary(value, cosine, sine)\n'
)

# (old, new) replacements for transformer.py; each ``old`` must occur exactly once when applied.
EDITS: tuple[tuple[str, str], ...] = (
    # --- FP32 RoPE (changes numerics), Ascend only; cpu/cuda and every other device keep their statements.
    # Tables: FP32 instead of the model dtype, via the existing FP64 CPU construction, cast and cache.
    (_TABLE, f'{_TABLE}        if device.type == "npu":\n            table_dtype = torch.float32\n'),
    # Rotation: FP32 adjacent-pair real arithmetic (forward_native) instead of the fused kernel, autocast off;
    # rope_in promotes BF16 Q/K and checks the FP32 tables, rope_out checks FP32 and rounds back to BF16.
    (
        _ROTATE,
        '        if value.device.type == "npu":\n'
        '            with torch.autocast("npu", enabled=False):\n'
        "                rotated = self.wan_rotary.forward_native(*op_probe.rope_in(value, cosine, sine))\n"
        "                return op_probe.rope_out(rotated, value)\n"
        f"{_ROTATE}",
    ),
    # --- isolation (changes numerics): FP32 running residual on the eager Ascend path, see the module docstring.
    # op_fp32 is false on the leased path and off Ascend, where every branch below runs the original statements.
    (_RESIDUAL, f"{_RESIDUAL}\n        op_fp32 = op_probe.isolate(hidden_states, leased=use_leased_attention)"),
    # Self-attention sum: residual + FP32 gated branch is already FP32; do not round it.
    _keep(_ATTN_SUM),
    # Camera: (1 + scale) rounded in BF16 as before, then promoted; product and shift addition in FP32.
    (
        _CAM_SUM,
        "                if op_fp32:\n"
        "                    hidden_states = (1 + camera_scale).float() * hidden_states + camera_shift.float()\n"
        "                    hidden_states = op_probe.fp32(hidden_states)\n"
        "                else:\n"
        "                    hidden_states = (1 + camera_scale) * hidden_states + camera_shift\n"
        "                    if preserve_residual_dtype:\n"
        "                        hidden_states = hidden_states.to(residual_dtype)\n",
    ),
    # FFN sum: internals untouched, ffn * gate and the addition are FP32; do not round the block output.
    _keep(_FFN_SUM),
    # (The norm3 input cast is the last _NORM3 edit below; the BF16 cross branch then adds into FP32 by promotion.)
    # --- taps (read-only).
    # _forward: open the window, then the raw inputs a playback injects.
    (_ENTRY, f"        op_probe.begin()\n{_ENTRY}"),
    _tap(
        "        patch_height, patch_width = self.config.patch_size[1:]",
        "model_input=hidden_states",
        "timestep=timestep",
        "text=encoder_hidden_states",
        "camera=camera_hidden_states",
    ),
    _tap(
        "            camera_hidden_states = self.patch_embedding_wancamctrl(camera_hidden_states)",
        "cam_patch=camera_hidden_states",
    ),
    _tap(
        "                F.silu(self.c2ws_hidden_states_layer1(camera_hidden_states))\n            )",
        "cam_embed=camera_hidden_states",
    ),
    _tap(
        "        hidden_states = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)",
        "patch=hidden_states",
    ),
    _tap("            else None\n        )", "text_proj=projected_text"),
    # _timestep_embeddings: FP32 sinusoid, embedding MLP, six-way projection.
    _tap(
        "        frequency_embedding = _sinusoidal_embedding(self.config.freq_dim, timestep.reshape(-1)).float()",
        "t_sin=frequency_embedding",
    ),
    _tap(
        "            timestep_embedding = timestep_embedding.unflatten(0, (batch_size, frames))",
        "t_emb=timestep_embedding",
    ),
    _tap(
        "            timestep_projection = timestep_projection.unflatten(2, (6, self.dim))",
        "t_proj=timestep_projection",
    ),
    # LingBotSelfAttention: QKV, Q/K RMS, RoPE tables and rotation, attention, out linear.
    _tap("        qkv, _ = self.qkv(hidden_states.to(dtype=self.norm_q.weight.dtype))", "qkv=qkv"),
    _tap("        query = self.norm_q(query)", "q_rms=query"),
    _tap("        key = self.norm_k(key)", "k_rms=key"),
    _tap("            cos, sin = rotary_emb", "rope_cos=cos", "rope_sin=sin"),
    _tap("            query = self.rotary_embedding(query, cos, sin)", "q_rope=query"),
    _tap("            key = self.rotary_embedding(key, cos, sin)", "k_rope=key"),
    _tap(_SELF_O, "attn=output", before=True),
    (_SELF_O, '        return op_probe.boundary("attn_o", self.o(output.flatten(2, 3)))\n'),
    # LingBotCrossAttention: Q/K/V exactly as self.attn sees them, its output, out linear.
    _tap(_CROSS, "cross_q=query", "cross_k=key", "cross_v=value", before=True),
    _tap(_CROSS, "cross_attn=output"),
    (_CROSS_O, '        return op_probe.boundary("cross_o", self.o(output.flatten(2, 3))), cache'),
    # LingBotAttentionBlock.camera_modulation: injector + residual, scale, shift.
    _tap("        camera_features = camera_features + camera_hidden_states", "cam_feat=camera_features"),
    (
        _CAM,
        '        scale = op_probe.boundary("cam_scale", self.cam_scale_layer(camera_features))\n'
        '        return scale, op_probe.boundary("cam_shift", self.cam_shift_layer(camera_features))',
    ),
    # LingBotAttentionBlock.forward, eager (non-leased) path; the window closes after the FFN residual.
    _tap(_NORM.format(1), "norm1=normalized"),
    _tap(_MOD.format("msa"), "mod1=normalized"),
    _tap("                if camera_scale is None:", "attn_res=hidden_states", before=True),
    _tap(_NORM3, "cam_res=hidden_states", before=True),
    _tap(_NORM3, "norm3=cross_normalized"),
    # Isolation: affine norm3 gets a BF16 copy matching its weights; its output and the cross branch stay BF16.
    (
        _NORM3,
        "                norm3_input = op_probe.bf16(hidden_states, self.norm3.weight) if op_fp32 else hidden_states\n"
        "                cross_normalized = self.norm3(norm3_input)",
    ),
    _tap("            hidden_states = hidden_states + attention_output", "cross_res=hidden_states"),
    _tap(_NORM.format(2), "norm2=normalized"),
    _tap(_MOD.format("ffn"), "mod2=normalized"),
    _tap("        ffn_output = self.ffn(normalized).unflatten(1, (num_frames, tokens_per_frame))", "ffn=ffn_output"),
    _tap(_RETURN, "block0=hidden_states", before=True),
    (_RETURN, f"        op_probe.end()\n{_RETURN}"),
)
TAGS = tuple(part.split('"')[0] for _, new in EDITS for part in new.split('boundary("')[1:])
REQUIRED = frozenset(TAGS) - OPTIONAL


def _alias(depth: int) -> str:
    """Module-local ``op_probe`` alias appended to the patched file; resolved at call time."""
    return f'''
{MARKER}
try:
    import op_probe  # noqa: E402
except ImportError:  # pragma: no cover - checkout root not on sys.path
    import importlib.util as _op_importlib  # noqa: E402
    import sys as _op_sys  # noqa: E402
    from pathlib import Path as _OpPath  # noqa: E402

    _op_spec = _op_importlib.spec_from_file_location(
        "op_probe", _OpPath(__file__).resolve().parents[{depth}] / "{MODULE}"
    )
    assert _op_spec is not None and _op_spec.loader is not None
    op_probe = _op_importlib.module_from_spec(_op_spec)
    _op_sys.modules["op_probe"] = op_probe
    _op_spec.loader.exec_module(op_probe)
'''


def _install_attention(source: Path) -> None:
    """Keep the pinned gather and its actual lengths. Replace just the singleton NPU self-attention call."""
    path = source / "vllm_omni/experimental/ar_diffusion/kv_cache/paged_attention.py"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "a4e84e595d38c0ee406ac8cf1d2b772bb4dda5e3cdcfdf9d8e845a9cd99d6b36"
    ):
        raise RuntimeError(f"unexpected paged attention source: {path}")
    text = path.read_text()
    start = text.index("        out = torch_npu.npu_fusion_attention(")
    stop = text.index("        if batched:", start)
    call = """        from op_probe import explicit_attention

        if causal or actual_seq_q != [len(query_flat)] or actual_seq_kv != [len(packed_k)]:
            raise RuntimeError("expected one noncausal sequence over the visible KV window")
        matmul = torch_npu.npu.matmul
        previous_hf32 = matmul.allow_hf32
        try:
            if previous_hf32:
                matmul.allow_hf32 = False
            if matmul.allow_hf32:
                raise RuntimeError("expected full precision matmul")
            out = explicit_attention(query_flat, packed_k, packed_v, float(softmax_scale))
        finally:
            if previous_hf32:
                matmul.allow_hf32 = previous_hf32
"""
    path.write_text(text[:start] + call + text[stop:])


def explicit_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """FP32 chain from attention_probe, tiled only over queries. Return BF16 at the normal output boundary."""
    import torch

    if k.shape != v.shape or q.shape[1:] != k.shape[1:] or any(x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise RuntimeError("expected BF16 [tokens, heads, width] self-attention inputs")
    with torch.autocast(q.device.type, enabled=False):
        keys = k.float().permute(1, 2, 0).contiguous()
        values = v.float().transpose(0, 1).contiguous()
        outputs = []
        for tile in q.split(128):
            scores = torch.bmm(tile.float().transpose(0, 1).contiguous(), keys)
            weights = torch.softmax(scores.mul_(scale), dim=-1)
            del scores
            result = torch.bmm(weights, values)
            del weights
            if result.dtype != torch.float32:
                raise RuntimeError("unexpected self-attention dtype")
            outputs.append(result.transpose(0, 1).bfloat16())
    if _State.on:
        _State.attention += 1
    return torch.cat(outputs)


def install_ops(source: Path) -> None:
    """Patch the isolated, already traced checkout at ``source`` in place."""
    source = source.resolve()
    path = source.joinpath(*TRANSFORMER)
    text = path.read_text()
    if MARKER in text:
        raise RuntimeError(f"{path} already carries the operator probe; start from a clean checkout")
    if TRACE_MARKER not in text:
        raise RuntimeError(f"{path} is not instrumented; run install_trace.install() before install_ops()")
    if len(set(TAGS)) != len(TAGS):
        raise RuntimeError(f"operator probe tags are not unique: {TAGS}")
    if len(REQUIRED) != REQUIRED_COUNT or not REQUIRED.issuperset(ISOLATED):
        raise RuntimeError(f"operator probe has {len(REQUIRED)} required tags, expected {REQUIRED_COUNT}")
    for old, new in EDITS:
        count = text.count(old)
        if count != 1:
            raise RuntimeError(f"{path}: anchor occurs {count} times, expected exactly 1:\n{old}")
        text = text.replace(old, new)
    _install_attention(source)
    shutil.copyfile(Path(__file__).resolve(), source / MODULE)
    path.write_text(text + _alias(len(path.parent.relative_to(source).parts)))
    print(
        f"operator probe installed in {path} ({len(TAGS)} boundaries, {len(REQUIRED)} required; mode "
        f"{MODE}: NUMERICS CHANGED on npu, FP32 residual, RoPE and self-attention) and copied {MODULE} to {source}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# runtime (imported by the patched transformer through the alias above)
# ---------------------------------------------------------------------------


class _State:
    on = False  # inside the single capture window
    done = False  # the window has closed once in this process
    out: Path | None = None
    seen: ClassVar[dict[str, dict[str, Any]]] = {}
    blocks = 0  # isolated blocks entered since the current forward began
    attention = 0
    rope = 0  # FP32 Ascend rotations completed inside the capture window


def rope_in(
    value: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 operands of the Ascend rotation: BF16 Q/K promoted, the FP32 tables as built."""
    dtypes = [str(tensor.dtype).removeprefix("torch.") for tensor in (value, cosine, sine)]
    if value.device.type != "npu" or dtypes != ["bfloat16", "float32", "float32"]:
        raise RuntimeError(
            f"op_probe: FP32 RoPE needs BF16 Q/K on npu with FP32 cos/sin, got {dtypes} on {value.device.type}"
        )
    return value.float(), cosine, sine


def rope_out(rotated: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Round the FP32 rotation back to the BF16 Q/K dtype; fail unless it is FP32 and shaped like its input."""
    if str(rotated.dtype) != "torch.float32" or rotated.shape != value.shape:
        raise RuntimeError(f"op_probe: RoPE rotation is {rotated.dtype} {tuple(rotated.shape)}, not FP32 Q/K-shaped")
    _State.rope += _State.on
    return rotated.to(value.dtype)


def isolate(x: torch.Tensor, *, leased: bool) -> bool:
    """Whether this block keeps its residual FP32: the eager Ascend path only.

    Only the first block of a forward may receive a non-FP32 residual (the patch
    embedding); anything else means the residual was rounded between blocks.
    """
    if leased or x.device.type != "npu":
        return False
    if _State.blocks and str(x.dtype) != "torch.float32":
        raise RuntimeError(f"op_probe: block {_State.blocks} of this forward received a {x.dtype} residual")
    _State.blocks += 1
    return True


def fp32(x: torch.Tensor) -> torch.Tensor:
    """Return the isolated residual itself; fail unless it is FP32."""
    if str(x.dtype) != "torch.float32":
        raise RuntimeError(f"op_probe: isolated residual is {x.dtype}, not FP32")
    return x


def bf16(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """BF16 copy of the FP32 residual for affine ``norm3``; the residual itself stays FP32."""
    if str(x.dtype) != "torch.float32" or str(weight.dtype) != "torch.bfloat16":
        raise RuntimeError(f"op_probe: norm3 needs an FP32 residual and BF16 weights, got {x.dtype}/{weight.dtype}")
    return x.to(weight.dtype)


def begin() -> None:
    """Open the window on the first traced chunk-0 / step-0 forward of this process."""
    _State.blocks = 0  # every forward: the next isolated block is this forward's first
    import lingbot_trace

    trace = lingbot_trace._TRACE
    _State.on = bool(trace.active and trace.chunk == 0 and trace.step == 0 and trace.writer and not _State.done)
    if _State.on:
        _State.out = trace.out / "ops"
        assert _State.out is not None
        _State.out.mkdir(parents=True)  # a stale capture from an earlier process fails here
        _State.seen = {}
        _State.rope = 0
        _State.attention = 0


def boundary(tag: str, x: torch.Tensor | None) -> torch.Tensor | None:
    """Save ``x`` under ``tag`` while the window is open; always return ``x`` itself."""
    if not _State.on or x is None:
        return x
    import numpy as np
    import torch as th

    if tag in _State.seen or _State.out is None:
        raise RuntimeError(f"op_probe: boundary {tag!r} fired twice in one window")
    host = x.detach().to("cpu").contiguous()
    array = host.view(th.int16).numpy().view(np.uint16) if host.dtype == th.bfloat16 else host.numpy()
    dtype = str(x.dtype).removeprefix("torch.")
    name = f"{tag}.{dtype}.npy"
    np.save(_State.out / name, array, allow_pickle=False)
    _State.seen[tag] = {"file": name, "dtype": dtype, "shape": list(x.shape), "device": x.device.type}
    return x


def end() -> None:
    """Close the window after block 0 and write the manifest; fail on a missing required tag."""
    if not _State.on:
        return
    _State.on, _State.done = False, True
    missing = sorted(REQUIRED.difference(_State.seen))
    assert _State.out is not None
    wrong = sorted(
        tag
        for tag, dtype in ISOLATED.items()
        if tag in _State.seen and _State.seen[tag]["device"] == "npu" and _State.seen[tag]["dtype"] != dtype
    )
    rotations = _State.rope
    manifest = {
        "mode": MODE,
        "missing": missing,
        "wrong_dtype": wrong,
        "fp32_self_attention_calls": _State.attention,
        "rope_fp32_rotations": rotations,
        "tensors": _State.seen,
    }
    (_State.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if missing:
        raise RuntimeError(f"op_probe: block 0 finished without boundaries {missing}")
    if _State.seen["q_rope"]["device"] == "npu" and _State.attention != 1:
        raise RuntimeError(f"expected one FP32 self-attention call in block 0, got {_State.attention}")
    if _State.seen["q_rope"]["device"] == "npu" and rotations != ROPE_ROTATIONS:
        raise RuntimeError(f"op_probe: block 0 ran {rotations} FP32 rotations on npu, expected {ROPE_ROTATIONS}")
    if wrong:
        raise RuntimeError(f"op_probe: {MODE} did not take effect in block 0; wrong dtypes for {wrong}")
