# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Post-grad pass manager for diffusion ``torch.compile``.

Diffusion models are compiled with plain ``torch.compile`` (full or regional),
not vLLM's ``VllmBackend``, so vLLM's ``PostGradPassManager`` never runs. This
manager plugs the omni fusion passes into Inductor through the
``post_grad_custom_post_pass`` option of the compile call.
"""

from __future__ import annotations

from typing import Any

from torch import fx
from vllm.compilation.passes.inductor_pass import InductorPass
from vllm.config import VllmConfig
from vllm.logger import init_logger

from vllm_omni.diffusion.compilation.fusion_registry import FusedOpSpec, FusionKey, get_platform_fused_ops

logger = init_logger(__name__)

SUPPORTED_FUSION_PASSES = ("act_quant",)
INDUCTOR_POST_GRAD_OPTION = "post_grad_custom_post_pass"


class OmniPostGradPassManager(InductorPass):
    """Runs the enabled omni fusion passes on the post-grad FX graph."""

    def __init__(self, passes: list[InductorPass]) -> None:
        self.passes = passes

    def __call__(self, graph: fx.Graph) -> None:
        for graph_pass in self.passes:
            graph_pass(graph)
        graph.eliminate_dead_code()

    def uuid(self) -> str:
        # Inductor's FX graph cache keys on this, so it covers the pass
        # sources, the enabled passes and every platform kernel contract.
        return InductorPass.hash_dict(
            {
                "manager": InductorPass.hash_source(type(self)),
                "passes": [graph_pass.uuid() for graph_pass in self.passes],
            }
        )


def _validate_pass_names(passes: list[str]) -> list[str]:
    unknown = sorted(set(passes) - set(SUPPORTED_FUSION_PASSES))
    if unknown:
        raise ValueError(f"Unknown diffusion fusion pass(es) {unknown}; supported: {list(SUPPORTED_FUSION_PASSES)}")
    return list(dict.fromkeys(passes))


def _build_passes(
    vllm_config: VllmConfig, names: list[str], fused_ops: dict[FusionKey, FusedOpSpec]
) -> list[InductorPass]:
    passes: list[InductorPass] = []
    if "act_quant" in names:
        from vllm_omni.diffusion.compilation.passes.act_quant_fusion import ActQuantFusionPass

        act_quant = ActQuantFusionPass(vllm_config, fused_ops)
        if act_quant.has_patterns:
            passes.append(act_quant)
    return passes


_PASS_MANAGER_CACHE: dict[tuple[Any, ...], OmniPostGradPassManager | None] = {}


def build_diffusion_pass_manager(
    vllm_config: VllmConfig,
    fusion_passes: list[str] | None,
    *,
    enforce_eager: bool,
    platform: Any,
) -> OmniPostGradPassManager | None:
    """Build (or reuse) the pass manager, or return ``None`` when nothing would run."""
    if not fusion_passes or enforce_eager:
        return None
    names = _validate_pass_names(fusion_passes)
    if not platform.supports_torch_inductor():
        logger.info("Diffusion fusion passes %s skipped: platform has no Inductor support.", names)
        return None
    fused_ops = get_platform_fused_ops(platform)
    if not fused_ops:
        logger.info("Diffusion fusion passes %s skipped: platform registers no fused ops.", names)
        return None

    # Patterns are registered once per manager; reuse it across compiles.
    cache_key = (tuple(names), tuple(sorted((str(k), s.identity()) for k, s in fused_ops.items())))
    if cache_key not in _PASS_MANAGER_CACHE:
        passes = _build_passes(vllm_config, names, fused_ops)
        manager = OmniPostGradPassManager(passes) if passes else None
        if manager is not None:
            logger.info("Diffusion fusion passes enabled: %s with fused ops %s", names, [str(k) for k in fused_ops])
        _PASS_MANAGER_CACHE[cache_key] = manager
    return _PASS_MANAGER_CACHE[cache_key]


_active_pass_manager: OmniPostGradPassManager | None = None


def set_active_pass_manager(manager: OmniPostGradPassManager | None) -> None:
    """Install the pass manager that diffusion compile calls in this process pick up."""
    global _active_pass_manager
    _active_pass_manager = manager


def get_active_pass_manager() -> OmniPostGradPassManager | None:
    return _active_pass_manager


def with_fusion_passes(compile_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return ``torch.compile`` kwargs with the active pass manager added to Inductor options.

    Leaves the kwargs untouched when no pass manager is active, the backend is
    not Inductor, or the caller already set a post-grad custom pass.
    """
    manager = _active_pass_manager
    if manager is None or compile_kwargs.get("backend", "inductor") != "inductor":
        return compile_kwargs
    options = dict(compile_kwargs.get("options") or {})
    if INDUCTOR_POST_GRAD_OPTION in options:
        logger.warning("Diffusion fusion passes skipped: compile call already sets %s.", INDUCTOR_POST_GRAD_OPTION)
        return compile_kwargs
    options[INDUCTOR_POST_GRAD_OPTION] = manager
    return {**compile_kwargs, "options": options}
