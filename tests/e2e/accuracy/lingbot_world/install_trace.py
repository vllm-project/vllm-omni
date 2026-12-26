# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Install the temporary #12225 diagnostic into an isolated checkout.

``install(root)`` copies ``lingbot_trace.py`` (taken from this script's own
directory) to ``root`` and patches ``lingbot_world/{pipeline,dmd_block,transformer}.py``
*in that checkout only*. Every edit is a replacement that must match exactly
once, plus one appended module-local import alias per file, so the patch fails
loudly instead of silently landing in the wrong place.

Usage: ``python install_trace.py /path/to/isolated/checkout``

Verified against vllm-omni #12550 (6c22f5b74); the ``pipeline.py`` anchors are
checked against that revision, the other two files' anchors are unchanged from
the previous pin.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

MODULE = "lingbot_trace.py"
MARKER = "# --- temporary #12225 diagnostic (lingbot_trace), do not commit ---"
TARGETS = ("pipeline.py", "dmd_block.py", "transformer.py")


def _alias(depth: int) -> str:
    """Module-local ``lingbot_trace`` alias appended to a patched file.

    Resolved at call time, so appending it below the call sites is fine. The
    fallback imports the copy at the checkout root by path when the root is not
    on ``sys.path``; ``depth`` is the module's directory depth below the root.
    """
    return f'''

{MARKER}
try:
    import lingbot_trace  # noqa: E402
except ImportError:  # pragma: no cover - checkout root not on sys.path
    import importlib.util as _lb_importlib  # noqa: E402
    import sys as _lb_sys  # noqa: E402
    from pathlib import Path as _LbPath  # noqa: E402

    _lb_spec = _lb_importlib.spec_from_file_location(
        "lingbot_trace", _LbPath(__file__).resolve().parents[{depth}] / "{MODULE}"
    )
    assert _lb_spec is not None and _lb_spec.loader is not None
    lingbot_trace = _lb_importlib.module_from_spec(_lb_spec)
    _lb_sys.modules["lingbot_trace"] = lingbot_trace
    _lb_spec.loader.exec_module(lingbot_trace)
'''


# (old, new) replacements per file; each ``old`` must occur exactly once.
EDITS: dict[str, tuple[tuple[str, str], ...]] = {
    "pipeline.py": (
        # Request mode's own draw, which this pin is unconditional on: the
        # pinned source draws it straight into ``initial_noise``.
        (
            """        initial_noise = randn_tensor(
            noise_shape,
            generator=inputs.generator,
            device=self.device,
            dtype=torch.float32,
        )""",
            """        initial_noise = lingbot_trace.initial(
            randn_tensor(
                noise_shape,
                generator=inputs.generator,
                device=self.device,
                dtype=torch.float32,
            )
        )""",
        ),
        (
            """            "initial_noise": randn_tensor(
                noise_shape,
                generator=inputs.generator,
                device=self.device,
                dtype=torch.float32,
            ),""",
            """            "initial_noise": lingbot_trace.initial(
                randn_tensor(
                    noise_shape,
                    generator=inputs.generator,
                    device=self.device,
                    dtype=torch.float32,
                )
            ),""",
        ),
    ),
    "dmd_block.py": (
        # One trace window per DMD probe, keyed by AR chunk and denoise step.
        (
            """        set_forward_context_denoise_step_idx(step_index)
        timestep = torch.full((1,), timestep_value, device=self.device, dtype=torch.int64)""",
            """        set_forward_context_denoise_step_idx(step_index)
        lingbot_trace.begin(
            start_frame // 3,
            step_index,
            timestep_value,
            current_latents,
            condition,
            camera,
            prompt_embeds,
        )
        timestep = torch.full((1,), timestep_value, device=self.device, dtype=torch.int64)""",
        ),
        # Close the window on x0, before the final-step test; the re-noise draw
        # below is therefore recorded after this step's finish().
        (
            """        if next_sigma is None:
            return x0
        noise = randn_tensor(current_latents.shape, generator=generator, device=self.device, dtype=torch.float32)""",
            """        lingbot_trace.finish(flow_prediction, x0)
        if next_sigma is None:
            return x0
        noise = lingbot_trace.renoise(
            randn_tensor(current_latents.shape, generator=generator, device=self.device, dtype=torch.float32)
        )""",
        ),
    ),
    "transformer.py": (
        (
            """            hidden_states, cross_cache = block(
                hidden_states,""",
            """            lingbot_trace_before = hidden_states
            hidden_states, cross_cache = block(
                hidden_states,""",
        ),
        (
            """            cache.cross_attention[index] = cross_cache""",
            """            lingbot_trace.layer(index, lingbot_trace_before, hidden_states)
            cache.cross_attention[index] = cross_cache""",
        ),
    ),
}


def _locate(root: Path) -> Path:
    """The checkout's ``lingbot_world`` package directory."""
    preferred = root / "vllm_omni" / "diffusion" / "models" / "lingbot_world"
    if (preferred / "pipeline.py").is_file():
        return preferred
    found = sorted({p.parent for p in root.glob("**/lingbot_world/pipeline.py")})
    if len(found) != 1:
        raise RuntimeError(f"expected exactly one lingbot_world package under {root}, found {found}")
    return found[0]


def install(root: Path) -> None:
    """Patch the isolated checkout at ``root`` in place."""
    root = root.resolve()
    source = Path(__file__).resolve().parent / MODULE
    if not source.is_file():
        raise RuntimeError(f"{MODULE} must sit next to this script (looked at {source})")
    package = _locate(root)
    depth = len(package.relative_to(root).parts)
    patched: dict[Path, str] = {}
    for name in TARGETS:
        path = package / name
        text = path.read_text()
        if MARKER in text:
            raise RuntimeError(f"{path} is already instrumented; start from a clean checkout")
        for old, new in EDITS[name]:
            count = text.count(old)
            if count != 1:
                raise RuntimeError(f"{path}: anchor occurs {count} times, expected exactly 1:\n{old}")
            text = text.replace(old, new)
        patched[path] = text + _alias(depth)
    shutil.copyfile(source, root / MODULE)
    for path, text in patched.items():
        path.write_text(text)
    print(f"instrumented {len(patched)} files under {package} and copied {MODULE} to {root}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install the temporary #12225 noise/activation trace.")
    parser.add_argument("root", type=Path, help="checkout root of the isolated copy")
    args = parser.parse_args(argv)
    install(args.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
