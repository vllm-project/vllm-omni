# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary #12358 head probe: exact-byte digests around ``_LingBotHead``.

``install_head(root, gather_first=..., pad=...)`` patches
``lingbot_world/transformer.py`` *in an isolated checkout only* and appends the
recording helper to the ``lingbot_trace.py`` copy ``install_trace.install``
already placed at that checkout's root. Call it after ``install_trace.install``
and after the optional ``sp1_stage.install_staging``: all anchors here are
untouched by those patches, but the ``lingbot_trace`` module alias and the trace
state they install are what this probe records through.

Each edit is an exactly-once replacement that fails closed. The ``head`` edit
lands in every stage; ``gather_first`` and ``pad`` are mutually exclusive stage
options layered on top of it, and the stages that take neither keep the
product's own phase 4 and head.

``head`` (every stage)
    Digest the four tensors of one head evaluation -- the full ``hidden_states``
    entering the head, ``timestep_embedding``, ``normalized`` immediately before
    ``_linear_fp32``, and the projected output just after it.

``gather_first`` (the ``gather`` stage only)
    Replace phase 4 so the existing ``self.sp_output_gather`` runs *before* the
    head, on every forward including the clean-x0 KV commits and the warmups.
    The gathered hidden states are shape-checked, the SP1 form of the head then
    runs on all ranks (``tokens_per_frame=None``, ``token_offset=0``), there is
    no second gather, and the original projected-shape check is left in place.

``pad`` (the ``pad`` stage only, exported as the ``pad_offset`` arm)
    Leave phase 4, its stock head call and its stock gather exactly as the
    product has them, and change only what the head does between the local
    normalization and ``_linear_fp32``: a zeroed ``[1, 4680, 5120]`` FP32 buffer
    is allocated, this rank's own ``[1, 1170, 5120]`` shard is written into it at
    the shard's *normalized row offset* -- ``token_offset``, the local shard
    start phase 4 already passes into the head, i.e. ``ulysses_rank * 1170`` --
    the full projection runs over all 4680 rows with the same weight and bias,
    and the rank's own 1170 rows are sliced back out at that same offset and made
    contiguous. Every other row of the buffer stays zero, so the rank's tokens
    keep their global row position inside the GEMM instead of being moved to the
    front. This is unconditional, so every call takes it: the warmups and the
    clean-x0 KV commits included. The probe keeps hashing the original local
    ``normalized`` and the sliced output, so its rows stay directly comparable
    with the other stages', and the offset and the geometry of every step are
    asserted.

No collective and no private data is added: the probe writes hashes plus the AR
chunk and denoise step of the measured probe it belongs to.

Usage: ``python head_probe.py /path/to/isolated/checkout [--gather-first | --pad]``

Verified against vllm-omni #12116 (7177262ad).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARKER = "# --- temporary #12358 head probe (head_probe), do not commit ---"
# install_trace.MARKER and the module it copies to the checkout root. This probe
# records through that module's trace state, so its presence is checked.
TRACE_MARKER = "# --- temporary #12225 diagnostic (lingbot_trace), do not commit ---"
TRACE_MODULE = "lingbot_trace.py"
TRACE_SENTINEL = "_TRACE = _Trace()"

TRANSFORMER = ("vllm_omni", "diffusion", "models", "lingbot_world", "transformer.py")

# One SP4 rank's token shard, the global token count of one forward, and the
# model width -- the geometry the pad edit asserts on every call.
SHARD_TOKENS = 1170
GLOBAL_TOKENS = 4680
HIDDEN_DIM = 5120

# --- _LingBotHead.forward tail: the four tensors of one head evaluation. ----
_HEAD_OLD = """            normalized = normalized * (1 + scale) + shift
        return _linear_fp32(self.head, normalized)"""

_HEAD_NEW = """            normalized = normalized * (1 + scale) + shift
        projected = _linear_fp32(self.head, normalized)
        lingbot_trace.head_probe(hidden_states, timestep_embedding, normalized, projected, self.head)
        return projected"""

# --- pad stage only: widen the head's own GEMM, keep the stock gather. ------
# Replaces the same tail as ``_HEAD_NEW``, so exactly one of the two is applied.
_PAD_NEW = f"""            normalized = normalized * (1 + scale) + shift
        # #12358 pad_offset arm: this rank's own [1, {SHARD_TOKENS}, {HIDDEN_DIM}] FP32 token shard
        # is written into a zeroed [1, {GLOBAL_TOKENS}, {HIDDEN_DIM}] buffer at the shard's own
        # normalized row offset -- ``token_offset``, the local shard start phase 4
        # already passes in -- one projection runs over all {GLOBAL_TOKENS} rows with the same
        # weight and bias, and the rank's own {SHARD_TOKENS} rows are sliced back out at that
        # same offset and made contiguous. Every other row stays zero, so the
        # rank's tokens keep their global row position inside the GEMM. Phase 4
        # and its gather are the product's own. Unconditional, so every call
        # takes this path: the warmups and the clean-x0 KV commits included.
        if normalized.shape != (1, {SHARD_TOKENS}, {HIDDEN_DIM}) or normalized.dtype != torch.float32:
            raise RuntimeError(
                "LingBot #12358 pad_offset arm needs a [1, {SHARD_TOKENS}, {HIDDEN_DIM}] FP32 normalized shard, got "
                f"{{tuple(normalized.shape)}} {{normalized.dtype}}."
            )
        if (
            not isinstance(token_offset, int)
            or token_offset % {SHARD_TOKENS} != 0
            or not 0 <= token_offset <= {GLOBAL_TOKENS - SHARD_TOKENS}
        ):
            raise RuntimeError(
                "LingBot #12358 pad_offset arm needs a shard-aligned local token offset in "
                f"[0, {GLOBAL_TOKENS - SHARD_TOKENS}] that is a multiple of {SHARD_TOKENS}, got {{token_offset!r}}."
            )
        padded = normalized.new_zeros((1, {GLOBAL_TOKENS}, {HIDDEN_DIM}))
        padded[:, token_offset : token_offset + {SHARD_TOKENS}] = normalized
        if padded.shape != (1, {GLOBAL_TOKENS}, {HIDDEN_DIM}) or padded.dtype != normalized.dtype:
            raise RuntimeError(
                "LingBot #12358 pad_offset arm built "
                f"{{tuple(padded.shape)}} {{padded.dtype}}, expected [1, {GLOBAL_TOKENS}, {HIDDEN_DIM}] FP32."
            )
        projected = _linear_fp32(self.head, padded)[:, token_offset : token_offset + {SHARD_TOKENS}].contiguous()
        if projected.shape[:2] != (1, {SHARD_TOKENS}) or not projected.is_contiguous():
            raise RuntimeError(
                "LingBot #12358 pad_offset arm sliced "
                f"{{tuple(projected.shape)}} at offset {{token_offset}}, expected the rank's own "
                "{SHARD_TOKENS} rows contiguously."
            )
        # The original local ``normalized`` and the sliced output, so these rows
        # stay comparable with the stages that do not pad.
        lingbot_trace.head_probe(hidden_states, timestep_embedding, normalized, projected, self.head)
        return projected"""

# --- _forward phase 4, gather stage only: gather before the head. ----------
_GATHER_OLD = """        # Phase 4: project local tokens before gathering the much narrower flow values.
        hidden_states = self.head(
            hidden_states,
            timestep_embedding,
            tokens_per_frame=tokens_per_frame if sp_size > 1 else None,
            token_offset=get_sp_group().ulysses_rank * (global_tokens // sp_size) if sp_size > 1 else 0,
        )
        hidden_states = self.sp_output_gather(hidden_states)
        projected_dim = self.config.out_channels * math.prod(self.config.patch_size)"""

_GATHER_NEW = """        # Phase 4 (#12358 gather probe): gather the full hidden states through the
        # existing SP output hook *before* the head -- on every forward, the clean
        # x0 KV commits and the warmups included -- then run the SP1 form of the
        # head on all ranks. No second gather follows it.
        hidden_states = self.sp_output_gather(hidden_states)
        if hidden_states.shape != (batch_size, global_tokens, hidden_dim):
            raise RuntimeError(
                "LingBot #12358 gather probe did not gather the full hidden token sequence: "
                f"expected {(batch_size, global_tokens, hidden_dim)}, got {tuple(hidden_states.shape)}."
            )
        hidden_states = self.head(
            hidden_states,
            timestep_embedding,
            tokens_per_frame=None,
            token_offset=0,
        )
        projected_dim = self.config.out_channels * math.prod(self.config.patch_size)"""

# Appended to the checkout root's ``lingbot_trace.py`` copy. Uses only that
# module's existing state: ``_TRACE.active`` (open only inside one measured
# begin()/finish() window), ``.rank``, ``.chunk``, ``.step`` and ``._path``.
_TRACE_HELPER = f'''

{MARKER}
# One SP4 rank's token shard, and the number of shards in a global sequence.
HEAD_SHARD_TOKENS = TOKEN_LIMIT
HEAD_SHARDS = 4


def _head_shards(x: torch.Tensor) -> list[torch.Tensor]:
    """One shard for a local [1, 1170, D] tensor, four dim-1 chunks for a global one."""
    if x.ndim != 3 or int(x.shape[0]) != 1:
        raise RuntimeError(f"lingbot_trace: head probe needs [1, tokens, dim], got {{tuple(x.shape)}}")
    tokens = int(x.shape[1])
    if tokens == HEAD_SHARD_TOKENS:
        return [x]
    if tokens == HEAD_SHARD_TOKENS * HEAD_SHARDS:
        return list(x.chunk(HEAD_SHARDS, dim=1))
    raise RuntimeError(
        f"lingbot_trace: head probe saw {{tokens}} tokens, expected "
        f"{{HEAD_SHARD_TOKENS}} or {{HEAD_SHARD_TOKENS * HEAD_SHARDS}}"
    )


def _head_digest(x: torch.Tensor) -> str:
    """SHA256 over the tensor's exact raw bytes -- no dtype or layout normalization."""
    raw = x.detach().contiguous().to("cpu").contiguous().view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def head_probe(
    hidden_states: torch.Tensor,
    timestep_embedding: torch.Tensor,
    normalized: torch.Tensor,
    output: torch.Tensor,
    linear: torch.nn.Linear,
) -> None:
    """Append this rank's exact-byte head record for one measured probe.

    Inert outside a begin()/finish() window, so the clean-x0 KV commits and the
    warmups record nothing and each rank writes exactly one row per measured
    probe. Per-shard digests make the SP4 shards and the shard-wise chunks of a
    global sequence directly comparable; the timestep embedding is one digest.
    """
    if not _TRACE.active:
        return
    row = {{
        "chunk": _TRACE.chunk,
        "step": _TRACE.step,
        "hidden": [_head_digest(shard) for shard in _head_shards(hidden_states)],
        "time": [_head_digest(timestep_embedding)],
        "normalized": [_head_digest(shard) for shard in _head_shards(normalized)],
        "output": [_head_digest(shard) for shard in _head_shards(output)],
    }}
    if _TRACE.chunk == _TRACE.step == 0:
        tensors = (hidden_states, timestep_embedding, normalized, output, linear.weight, linear.bias)
        row["metadata"] = [
            [list(t.shape), str(t.dtype), list(t.stride())] for t in tensors
        ]
        row["parameters"] = [_head_digest(linear.weight), _head_digest(linear.bias)]
    with _TRACE._path(f"head{{_TRACE.rank}}.jsonl").open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\\n")
'''


def _resolve(root: Path, relative: tuple[str, ...]) -> Path:
    """Locate one target file in the checkout, falling back to a unique glob."""
    preferred = root.joinpath(*relative)
    if preferred.is_file():
        return preferred
    found = sorted(root.glob("**/" + "/".join(relative[-3:])))
    if len(found) != 1:
        raise RuntimeError(f"expected exactly one {'/'.join(relative)} under {root}, found {found}")
    return found[0]


def _replace_once(path: Path, text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{path}: anchor occurs {count} times, expected exactly 1:\n{old}")
    return text.replace(old, new)


def install_head(root: Path, *, gather_first: bool = False, pad: bool = False) -> None:
    """Patch the isolated checkout at ``root`` in place.

    ``gather_first`` additionally rewrites phase 4 to gather before the head; it
    belongs to the ``gather`` stage alone. ``pad`` instead leaves phase 4 and its
    gather untouched and widens the head's own GEMM to the global token count
    with this rank's shard held at its normalized row offset; it belongs to the
    ``pad`` stage alone. The two change the same arrangement in
    two different ways, so they are mutually exclusive, and the ``sp4`` and
    ``sp1`` stages must take neither -- they keep the product's own phase 4 and
    head for the comparison to mean anything.
    """
    if gather_first and pad:
        raise ValueError("gather_first and pad are mutually exclusive; each belongs to a single stage")
    root = root.resolve()
    trace_module = root / TRACE_MODULE
    if not trace_module.is_file():
        raise RuntimeError(f"{TRACE_MODULE} is missing from {root}; run install_trace.install() first")
    trace_text = trace_module.read_text()
    if MARKER in trace_text:
        raise RuntimeError(f"{trace_module} already carries the head probe; start from a clean checkout")
    if TRACE_SENTINEL not in trace_text:
        raise RuntimeError(f"{trace_module} is not the expected lingbot_trace module ({TRACE_SENTINEL!r} missing)")

    path = _resolve(root, TRANSFORMER)
    text = path.read_text()
    if MARKER in text:
        raise RuntimeError(f"{path} already carries the head probe; start from a clean checkout")
    if TRACE_MARKER not in text:
        raise RuntimeError(f"{path} is not instrumented; run install_trace.install() before install_head()")
    text = _replace_once(path, text, _HEAD_OLD, _PAD_NEW if pad else _HEAD_NEW)
    if gather_first:
        text = _replace_once(path, text, _GATHER_OLD, _GATHER_NEW)
    # The transformer already imports ``lingbot_trace`` through install_trace's
    # appended alias, so only a provenance marker is added here.
    text = f"{text}\n{MARKER}\n"

    trace_module.write_text(trace_text + _TRACE_HELPER)
    path.write_text(text)
    print(
        f"head probe installed in {path} (gather_first={gather_first}, pad={pad}) and appended to {trace_module}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install the temporary #12358 head probe.")
    parser.add_argument("root", type=Path, help="checkout root of the isolated copy")
    arrangement = parser.add_mutually_exclusive_group()
    arrangement.add_argument("--gather-first", action="store_true", help="also gather before the head (gather stage)")
    arrangement.add_argument(
        "--pad",
        action="store_true",
        help="pad the head's GEMM to 4680 tokens with the shard at its own row offset (pad stage)",
    )
    args = parser.parse_args(argv)
    install_head(args.root, gather_first=args.gather_first, pad=args.pad)
    return 0


if __name__ == "__main__":
    sys.exit(main())
