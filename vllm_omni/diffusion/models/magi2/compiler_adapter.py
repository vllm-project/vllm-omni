# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared compiler adapter entry points for both MAGI-2 pipelines.

The adapter keeps stage configuration and pipeline lifecycle separate from the
Preview-only MagiCompiler implementation.  It is intentionally small so the
released and Preview transformers can share the same runner hook without
sharing model-specific graph assumptions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.compile import DiffusionCompilerBackend

_CompiledCallable = TypeVar("_CompiledCallable")
logger = init_logger(__name__)


class Magi2CompilerAdapter(DiffusionCompilerBackend, Protocol):
    """Lifecycle adapter implemented by a MAGI-2 pipeline."""

    def setup(self) -> None:
        """Resolve configuration and install the requested compile path."""
        ...

    def invalidate_graphs(self, scope: object | None = None) -> None:
        """Invalidate captures owned by this pipeline."""
        ...


@dataclass(frozen=True)
class Magi2PipelineCompilerState:
    """Observable compile state shared by released and Preview pipelines."""

    pipeline_name: str
    backend: str
    offload_enabled: bool
    compiled: bool
    mode: str


class EagerMagi2CompilerAdapter:
    """Adapter for the released pipeline's default eager lifecycle.

    The released model can opt into a future backend without changing the
    pipeline runner contract.  Until that backend is selected, setup is a
    deliberate no-op and graph invalidation is harmless.
    """

    def __init__(self, *, pipeline_name: str, od_config: object | None = None) -> None:
        self.od_config = od_config
        self.state = Magi2PipelineCompilerState(
            pipeline_name=pipeline_name,
            backend="torch",
            offload_enabled=False,
            compiled=False,
            mode="eager",
        )

    def setup(self) -> None:
        from vllm_omni.diffusion.compile import parse_diffusion_compile_config, resolve_diffusion_additional_config

        config = parse_diffusion_compile_config(resolve_diffusion_additional_config(self.od_config))
        compilation = config.compilation
        offload = config.offload
        backend = "torch" if compilation is None or compilation.backend is None else compilation.backend
        offload_enabled = bool(offload is not None and offload.enabled is True)
        if backend not in {"torch", "none"} or offload_enabled:
            raise ValueError(
                "Magi2VideoPipeline currently supports the shared eager compiler adapter only. "
                f"Resolved backend={backend!r}, offload.enabled={offload_enabled!r}."
            )
        self.state = Magi2PipelineCompilerState(
            pipeline_name=self.state.pipeline_name,
            backend=backend,
            offload_enabled=False,
            compiled=False,
            mode="eager",
        )
        return None

    def compile_module(self, module: nn.Module, *, name: str, config: Any) -> nn.Module:
        return module

    def compile_callable(
        self,
        fn: Callable[..., _CompiledCallable],
        *,
        name: str,
        config: Any,
    ) -> Callable[..., _CompiledCallable]:
        return fn

    def invalidate_graphs(self, scope: object | None = None) -> None:
        return None


class PreviewMagi2CompilerAdapter:
    """Adapter around the existing Preview MagiCompiler integration."""

    def __init__(self, pipeline: Any, *, od_config: object | None = None) -> None:
        self.pipeline = pipeline
        self.od_config = od_config
        self.settings = None
        self.state = Magi2PipelineCompilerState(
            pipeline_name=type(pipeline).__name__,
            backend="torch",
            offload_enabled=False,
            compiled=False,
            mode="eager",
        )

    def setup(self) -> None:
        from .magi_compile_integration import (
            maybe_compile_magi2_transformer,
            resolve_magi2_compiler_settings,
        )

        settings = resolve_magi2_compiler_settings(self.od_config)
        self.settings = settings
        self.state = Magi2PipelineCompilerState(
            pipeline_name=type(self.pipeline).__name__,
            backend=settings.backend,
            offload_enabled=settings.cpu_offload,
            compiled=False,
            mode="eager",
        )
        granularity = getattr(self.od_config, "diffusion_compile_granularity", "regional")
        if granularity != "regional":
            logger.warning(
                "MAGI-2 compiles the transformer regions itself. diffusion_compile_granularity=%r is ignored.",
                granularity,
            )
        if maybe_compile_magi2_transformer(
            self.pipeline.transformer,
            settings=settings,
            od_config=self.od_config,
            target_device=getattr(self.pipeline, "device_str", None),
            dynamic=getattr(self.od_config, "diffusion_compile_dynamic", True),
            options={"emulate_precision_casts": True},
        ):
            self.state = Magi2PipelineCompilerState(
                pipeline_name=type(self.pipeline).__name__,
                backend=settings.backend,
                offload_enabled=settings.cpu_offload,
                compiled=settings.backend not in {"torch", "none"} or settings.cpu_offload,
                mode="magi" if settings.backend == "magi" else "eager",
            )
            return

        self.pipeline.transformer.compile_regions(
            fullgraph=True,
            dynamic=getattr(self.od_config, "diffusion_compile_dynamic", True),
            options={"emulate_precision_casts": True},
        )
        self.state = Magi2PipelineCompilerState(
            pipeline_name=type(self.pipeline).__name__,
            backend="torch",
            offload_enabled=False,
            compiled=True,
            mode="regional",
        )

    def compile_module(self, module: nn.Module, *, name: str, config: Any) -> nn.Module:
        if module is self.pipeline.transformer and not self.state.compiled:
            self.setup()
        return module

    def compile_callable(
        self,
        fn: Callable[..., _CompiledCallable],
        *,
        name: str,
        config: Any,
    ) -> Callable[..., _CompiledCallable]:
        return fn

    def invalidate_graphs(self, scope: object | None = None) -> None:
        from .magi_compile_integration import invalidate_magi2_graphs

        invalidate_magi2_graphs(self.pipeline.transformer)


def make_magi2_compiler_adapter(pipeline: Any, *, od_config: object | None = None) -> Magi2CompilerAdapter:
    """Create the pipeline-specific adapter without importing optional compiler code."""

    if type(pipeline).__name__ == "Magi2Pipeline":
        return PreviewMagi2CompilerAdapter(pipeline, od_config=od_config)
    return EagerMagi2CompilerAdapter(pipeline_name=type(pipeline).__name__, od_config=od_config)
