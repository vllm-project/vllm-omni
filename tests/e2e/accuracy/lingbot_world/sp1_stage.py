# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary #12358 SP1 CPU backing for dense, immutable DiT matrices.

Keep the registered parameter and its device unchanged. Outside the block
loop its storage is empty, so the sequential offload hook cannot pull all
weights back onto the device. Standalone text K/V projections stay resident.
Install only in a disposable, already traced checkout of 7177262ad.
"""

from __future__ import annotations

import argparse
import gc
import shutil
from dataclasses import dataclass
from pathlib import Path

MODULE = "sp1_stage.py"
MARKER = "# --- temporary #12358 staging (sp1_stage), do not commit ---"
# install_trace.MARKER. Its patch rewrites the transformer loop this file
# anchors on, so the install order is checked, not assumed.
TRACE_MARKER = "# --- temporary #12225 diagnostic (lingbot_trace), do not commit ---"

RUNNER = ("vllm_omni", "experimental", "ar_diffusion", "runner.py")
TRANSFORMER = ("vllm_omni", "diffusion", "models", "lingbot_world", "transformer.py")

# ---------------------------------------------------------------------------
# install time
# ---------------------------------------------------------------------------


def _alias(depth: int) -> str:
    """Module-local ``sp1_stage`` alias appended to a patched file.

    Resolved at call time, so appending it below the call sites is fine. The
    fallback imports the copy at the checkout root by path when the root is not
    on ``sys.path``; ``depth`` is the module's directory depth below the root.
    """
    return f'''

{MARKER}
try:
    import sp1_stage  # noqa: E402
except ImportError:  # pragma: no cover - checkout root not on sys.path
    import importlib.util as _sp1_importlib  # noqa: E402
    import sys as _sp1_sys  # noqa: E402
    from pathlib import Path as _Sp1Path  # noqa: E402

    _sp1_spec = _sp1_importlib.spec_from_file_location(
        "sp1_stage", _Sp1Path(__file__).resolve().parents[{depth}] / "{MODULE}"
    )
    assert _sp1_spec is not None and _sp1_spec.loader is not None
    sp1_stage = _sp1_importlib.module_from_spec(_sp1_spec)
    _sp1_sys.modules["sp1_stage"] = sp1_stage
    _sp1_spec.loader.exec_module(sp1_stage)
'''


# One (old, new) replacement per file; each ``old`` must occur exactly once.
#
# runner.py: the whole load_model tail, so the insertion point is pinned
# between ``super().load_model`` and ``_preallocate_kv_cache`` by the anchor
# itself rather than by a bare statement that occurs elsewhere.
_RUNNER_OLD = """        super().load_model(
            memory_pool_context_fn=memory_pool_context_fn,
            load_format=load_format,
            custom_pipeline_name=custom_pipeline_name,
            initialize_lora=initialize_lora,
            memory_pools=memory_pools,
        )
        if self.pipeline is None:
            return
        self._preallocate_kv_cache()"""

_RUNNER_NEW = """        super().load_model(
            memory_pool_context_fn=memory_pool_context_fn,
            load_format=load_format,
            custom_pipeline_name=custom_pipeline_name,
            initialize_lora=initialize_lora,
            memory_pools=memory_pools,
        )
        if self.pipeline is None:
            return
        sp1_stage.offload(self.pipeline)
        self._preallocate_kv_cache()"""

# transformer.py: the post-install_trace loop body, verbatim. The whole body is
# the anchor so the rewritten indentation is written out rather than computed.
_TRANSFORMER_OLD = """        for index, block in enumerate(self.blocks):
            camera_modulation = None
            if camera_modulation_cache is not None:
                camera_modulation = camera_modulation_cache.entries.get(index)
                if camera_modulation is None:
                    camera_modulation = (
                        _compact_sp2_camera(block, camera_hidden_states)
                        if compact_camera
                        else block.camera_modulation(camera_hidden_states)
                    )
                    camera_modulation_cache.entries[index] = camera_modulation
            lingbot_trace_before = hidden_states
            hidden_states, cross_cache = block(
                hidden_states,
                projected_text if cache.cross_attention[index] is None else None,
                timestep_projection,
                camera_hidden_states,
                camera_modulation=camera_modulation,
                **({"worldkv_layer": (cache.worldkv, index)} if cache.worldkv is not None else {}),
                self_cache=cache.self_attention[index] if cache.worldkv is None else None,
                cross_cache=cache.cross_attention[index],
                current_start=current_start,
                sink_tokens=sink_tokens,
                update_cache=update_cache,
                rotary_emb=rotary_emb,
            )
            lingbot_trace.layer(index, lingbot_trace_before, hidden_states)
            cache.cross_attention[index] = cross_cache"""

_TRANSFORMER_NEW = """        for index, block in enumerate(self.blocks):
            # Staged before the camera modulation: cam_injector/cam_scale/
            # cam_shift are offloaded too, and released only after this block's
            # cross cache is stored.
            sp1_stage.stage(index, block)
            try:
                camera_modulation = None
                if camera_modulation_cache is not None:
                    camera_modulation = camera_modulation_cache.entries.get(index)
                    if camera_modulation is None:
                        camera_modulation = (
                            _compact_sp2_camera(block, camera_hidden_states)
                            if compact_camera
                            else block.camera_modulation(camera_hidden_states)
                        )
                        camera_modulation_cache.entries[index] = camera_modulation
                lingbot_trace_before = hidden_states
                hidden_states, cross_cache = block(
                    hidden_states,
                    projected_text if cache.cross_attention[index] is None else None,
                    timestep_projection,
                    camera_hidden_states,
                    camera_modulation=camera_modulation,
                    **({"worldkv_layer": (cache.worldkv, index)} if cache.worldkv is not None else {}),
                    self_cache=cache.self_attention[index] if cache.worldkv is None else None,
                    cross_cache=cache.cross_attention[index],
                    current_start=current_start,
                    sink_tokens=sink_tokens,
                    update_cache=update_cache,
                    rotary_emb=rotary_emb,
                )
                lingbot_trace.layer(index, lingbot_trace_before, hidden_states)
                cache.cross_attention[index] = cross_cache
            finally:
                sp1_stage.unstage(index, block)"""

EDITS: dict[tuple[str, ...], tuple[str, str]] = {
    RUNNER: (_RUNNER_OLD, _RUNNER_NEW),
    TRANSFORMER: (_TRANSFORMER_OLD, _TRANSFORMER_NEW),
}


def _resolve(root: Path, relative: tuple[str, ...]) -> Path:
    """Locate one target file in the checkout, falling back to a unique glob."""
    preferred = root.joinpath(*relative)
    if preferred.is_file():
        return preferred
    found = sorted(root.glob("**/" + "/".join(relative[-3:])))
    if len(found) != 1:
        raise RuntimeError(f"expected exactly one {'/'.join(relative)} under {root}, found {found}")
    return found[0]


def install_staging(source: Path) -> None:
    """Patch the isolated SP1 checkout at ``source`` in place.

    Call *after* ``install_trace.install(source)`` and only for the SP1 arm:
    the transformer anchor is install_trace's output, and the SP4 arm must keep
    its weights resident for the matched-noise comparison.
    """
    source = source.resolve()
    module = Path(__file__).resolve()
    patched: dict[Path, str] = {}
    for relative, (old, new) in EDITS.items():
        path = _resolve(source, relative)
        text = path.read_text()
        if MARKER in text:
            raise RuntimeError(f"{path} is already staged; start from a clean checkout")
        count = text.count(old)
        if count != 1:
            raise RuntimeError(f"{path}: anchor occurs {count} times, expected exactly 1:\n{old}")
        if relative == TRANSFORMER and TRACE_MARKER not in text:
            raise RuntimeError(f"{path} is not instrumented; run install_trace.install() before install_staging()")
        depth = len(path.parent.relative_to(source).parts)
        patched[path] = text.replace(old, new) + _alias(depth)
    shutil.copyfile(module, source / MODULE)
    for path, text in patched.items():
        path.write_text(text)
    print(f"staged {len(patched)} files under {source} and copied {MODULE} to {source}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install the temporary #12358 SP1 CPU weight staging.")
    parser.add_argument("source", type=Path, help="checkout root of the isolated SP1 copy")
    args = parser.parse_args(argv)
    install_staging(args.source)
    return 0


# ---------------------------------------------------------------------------
# runtime
# ---------------------------------------------------------------------------

# Weight matrices parked in host memory, by submodule path inside one block.
# ``weight`` only: biases are small and stay resident.
OFFLOAD_PATHS: tuple[str, ...] = (
    "self_attn.qkv",
    "self_attn.o",
    "cross_attn.q",
    "cross_attn.o",
    "ffn.0",
    "ffn.2",
    "cam_injector_layer1",
    "cam_injector_layer2",
    "cam_scale_layer",
    "cam_shift_layer",
)
# Kept on device: the standalone prompt projection walks these outside the
# transformer loop, where no block is staged.
RESIDENT_PATHS: tuple[str, ...] = ("cross_attn.k", "cross_attn.v")
PARAM_NAME = "weight"
EXPECTED_BLOCKS = 40


@dataclass
class _Staged:
    param: object
    cpu: object
    empty: object
    stride: tuple
    npu_format: int | None
    verified: bool = False


def _format(tensor):
    if tensor.device.type == "npu":
        import torch_npu

        return torch_npu.get_npu_format(tensor)
    return None


def offload(pipeline):
    import torch

    blocks = pipeline.transformer.blocks
    if len(blocks) != EXPECTED_BLOCKS or blocks[0].self_attn.ulysses_world_size != 1:
        raise RuntimeError("Expected 40 SP1 blocks")
    if getattr(pipeline, "_sp2_fast_path", False):
        raise RuntimeError("Staging requires the eager path")
    device = next(blocks[0].parameters()).device
    moved = 0
    for block in blocks:
        if hasattr(block, "_sp1_staged"):
            raise RuntimeError("Already staged")
        records = []
        for path in OFFLOAD_PATHS:
            p = block.get_submodule(path)._parameters[PARAM_NAME]
            if p.device != device or p.ndim != 2 or p.grad is not None or p.dtype != torch.bfloat16:
                raise RuntimeError(f"Unexpected dense parameter {path}: {p.device} {p.dtype} {p.shape}")
            cpu = p.detach().to("cpu", copy=True)
            empty = torch.empty(0, device=device, dtype=p.dtype)
            records.append(_Staged(p, cpu, empty, p.stride(), _format(p)))
            moved += cpu.numel() * cpu.element_size()
            p.data = empty
        block.__dict__["_sp1_staged"] = records
    gc.collect()
    if device.type == "npu":
        torch.npu.synchronize()
        torch.npu.empty_cache()
        print(f"[sp1_stage] released {moved} weight bytes; free/total {torch.npu.mem_get_info(device)}", flush=True)


def stage(index, block):
    import torch

    try:
        for item in block._sp1_staged:
            t = item.cpu.to(item.empty.device, copy=True)
            if item.npu_format is not None and _format(t) != item.npu_format:
                import torch_npu

                t = torch_npu.npu_format_cast(t, item.npu_format)
            item.param.data = t
            if not item.verified:
                if (
                    t.stride() != item.stride
                    or _format(t) != item.npu_format
                    or not torch.equal(
                        t.detach().cpu().contiguous().view(torch.int16), item.cpu.contiguous().view(torch.int16)
                    )
                ):
                    raise RuntimeError(f"Block {index} weight roundtrip mismatch")
                item.verified = True
        if index == EXPECTED_BLOCKS - 1 and not getattr(block, "_sp1_checked", False):
            print("[sp1_stage] verified all first weight roundtrips", flush=True)
            block._sp1_checked = True
    except BaseException:
        unstage(index, block)
        raise


def unstage(index, block):
    for item in block._sp1_staged:
        item.param.data = item.empty


if __name__ == "__main__":
    raise SystemExit(main())
