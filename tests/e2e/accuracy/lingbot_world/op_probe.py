# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary #12358 operator probe: full block-0 activations of the first measured step.

``install_ops(source)`` patches ``lingbot_world/transformer.py`` *in an isolated
checkout only* and copies this file to the checkout root. Call it after
``install_trace.install`` and ``head_probe.install_head``, with or without
``sp1_stage.install_staging``: no anchor touches the block loop those rewrite.

Every edit is an exactly-once replacement that assigns ``x = op_probe.boundary(tag, x)``.
``boundary`` returns its argument untouched and saves it only inside the window
``begin()`` opens at ``_forward`` entry -- the first forward with
``lingbot_trace._TRACE.active`` at chunk 0 / step 0 on the writer rank -- and
``end()`` closes when the first block returns. Later sessions capture nothing.

Output: ``<LB_TRACE>/ops/<tag>.<dtype>.npy`` (BF16 as raw ``uint16`` bits, every
other dtype as-is, no pickle) plus ``manifest.json`` in capture order. A repeated
tag, a stale ``ops`` directory, or a missing required tag fails the run.

Notes for a local playback that monkeypatches ``boundary``: ``rope_cos``/``rope_sin``
are backend-specific tables (BF16 on Ascend, FP64 on CUDA) and belong to the
RoPE operator, so compare but do not force them; the residual tags
(``attn_res``, ``cam_res``, ``cross_res``, ``block0``) are BF16 on Ascend and FP32 on
CUDA; ``norm1``/``norm2`` are FP32 ``[B, frames, tokens, D]``; ``text_proj`` and the
cross K/V come from the cache when the text was projected outside this forward.
"""

from __future__ import annotations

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

# (old, new) replacements for transformer.py; each ``old`` must occur exactly once when applied.
EDITS: tuple[tuple[str, str], ...] = (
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
    for old, new in EDITS:
        count = text.count(old)
        if count != 1:
            raise RuntimeError(f"{path}: anchor occurs {count} times, expected exactly 1:\n{old}")
        text = text.replace(old, new)
    shutil.copyfile(Path(__file__).resolve(), source / MODULE)
    path.write_text(text + _alias(len(path.parent.relative_to(source).parts)))
    print(f"operator probe installed in {path} ({len(TAGS)} boundaries) and copied {MODULE} to {source}", flush=True)


# ---------------------------------------------------------------------------
# runtime (imported by the patched transformer through the alias above)
# ---------------------------------------------------------------------------


class _State:
    on = False  # inside the single capture window
    done = False  # the window has closed once in this process
    out: Path | None = None
    seen: ClassVar[dict[str, dict[str, Any]]] = {}


def begin() -> None:
    """Open the window on the first traced chunk-0 / step-0 forward of this process."""
    import lingbot_trace

    trace = lingbot_trace._TRACE
    _State.on = bool(trace.active and trace.chunk == 0 and trace.step == 0 and trace.writer and not _State.done)
    if _State.on:
        _State.out = trace.out / "ops"
        assert _State.out is not None
        _State.out.mkdir(parents=True)  # a stale capture from an earlier process fails here
        _State.seen = {}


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
    manifest = {"missing": missing, "tensors": _State.seen}
    (_State.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if missing:
        raise RuntimeError(f"op_probe: block 0 finished without boundaries {missing}")
