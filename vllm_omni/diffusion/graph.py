# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device-graph replay of diffusion denoise steps.

A denoise loop calls the transformer once per step with the same tensor shapes;
only tensor contents change. Recording one step as a device graph and replaying
it for the following steps removes the per-kernel launch path, which pays when
a step is launch-bound (many small kernels per unit of device work) and its
shapes repeat across steps and requests.

Capture and replay are done by the platform's graphed-forward class
(``current_omni_platform.get_graphed_forward_cls()``: ``GraphedForward`` on
CUDA, ``XPUGraphedForward`` on XPU). It keys graphs by input shapes and
non-tensor values, keeps a small LRU, and falls back to eager on any capture
failure, agreed across the DiT ranks. This module decides whether a pipeline may
use one at all (:func:`build_denoise_graph_runner`) and lets state owned outside
the pipeline drop the graphs that froze it (:func:`invalidate_denoise_graphs`).

Safety contract for the step function: a replay re-runs the recorded kernels on
the captured buffers, so everything the step reads from outside its arguments
(module attributes, forward context) must keep the same storage while a graph is
resident, and must not change per step. The refusals below cover the
configurations that break the latter.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from inspect import getattr_static
from itertools import count
from types import BuiltinMethodType, FunctionType, MethodType
from typing import Any, Literal, NamedTuple, TypedDict, cast

import torch
import torch.nn as nn
from torch.utils.weak import WeakIdKeyDictionary
from vllm.logger import init_logger

from vllm_omni.diffusion.cuda_graph import GraphedForward
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

# A new shape (image size, prompt length) costs one capture; two resident
# graphs cover CFG-free and CFG requests without holding many graph pools.
DENOISE_GRAPH_MAX_ENTRIES = 2

# Every live runner in this process, so state owned outside the pipeline (LoRA
# adapters) can drop the graphs that froze it.
_RUNNERS: weakref.WeakSet[GraphedForward] = weakref.WeakSet()


class _StepForward(nn.Module):
    """Adapts a step function to the keyword-only module forward the graph class wraps."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        super().__init__()
        self._fn = fn
        self.revision = 0

    def forward(self, **kwargs: Any) -> Any:
        return self._fn(**kwargs)

    def rebind(self, runner: GraphedForward, fn: MethodType) -> None:
        """Replace only this adapter's saved method after full retirement."""
        if runner.module is not self or type(self._fn) is not MethodType or fn.__self__ is not self._fn.__self__:
            raise ValueError("Expected a method on the original pipeline")
        runner.arm_fresh_capture()
        self._fn = fn
        self.revision += 1


class DenoiseGraphRevision(NamedTuple):
    """Worker-local identity of a retained step and its graph resource generation."""

    owner_id: int
    pool_epoch: int
    binding: int


_OWNER_IDS = WeakIdKeyDictionary()
_OWNER_SEQUENCE = count(1)


class GraphOwnerState(TypedDict):
    """One live wrapper with an opaque ID local to this worker process."""

    owner_id: int
    path: str
    kind: str
    enabled: bool
    num_graphs: int


class DiffusionGraphState(TypedDict):
    """Rank-local inventory, not a replay witness or permission to release graphs."""

    rank: int
    coverage: Literal["declared", "unknown", "incomplete"]
    owners: list[GraphOwnerState]
    idle: list[str]
    unresolved: list[str]
    has_release_hook: bool


def inspect_diffusion_graph_state(pipeline: nn.Module, *, rank: int) -> DiffusionGraphState:
    """Inspect live graph slots without calling hooks or retaining graph objects.

    Only the concrete pipeline can declare its complete set of owner paths.
    Resolve declarations before scanning so a child registered under two names
    keeps its declared path even if named_modules() yields the other name.
    """
    paths = vars(type(pipeline)).get("diffusion_graph_owner_paths")
    if paths is not None and (not isinstance(paths, tuple) or not all(isinstance(p, str) and p for p in paths)):
        raise TypeError("diffusion_graph_owner_paths must be a tuple of non-empty paths")
    modules = {id(module): (prefix, module) for prefix, module in pipeline.named_modules()}
    declared = set(paths or ())
    idle: list[str] = []
    unresolved: list[str] = []
    slots: dict[int, tuple[str, GraphedForward]] = {}
    for path in sorted(declared):
        *parents, attr = path.split(".")
        parent: nn.Module | None = pipeline
        for name in parents:
            if parent is None:
                break
            parent = parent._modules.get(name)
        if parent is None or attr not in vars(parent):
            unresolved.append(path)
            continue
        value = vars(parent)[attr]
        if value is None:
            idle.append(path)
        elif issubclass(type(value), GraphedForward):
            slots.setdefault(id(value), (path, value))
        else:
            unresolved.append(path)

    for prefix, module in modules.values():
        for attr, value in vars(module).items():
            if issubclass(type(value), GraphedForward):
                slots.setdefault(id(value), (f"{prefix}.{attr}" if prefix else attr, value))

    owners: list[GraphOwnerState] = []
    for path, runner in slots.values():
        module = runner.module
        target = cast(_StepForward, module)._fn if issubclass(type(module), _StepForward) else module
        if type(target) is not FunctionType:
            bound = target.__self__ if type(target) in (MethodType, BuiltinMethodType) else target
            if id(bound) not in modules:
                unresolved.append(path)
                continue
        if paths is not None and path not in declared:
            unresolved.append(path)
        owners.append(
            GraphOwnerState(
                owner_id=_OWNER_IDS.setdefault(runner, next(_OWNER_SEQUENCE)),
                path=path,
                kind=runner.graph_kind,
                enabled=runner.enabled,
                num_graphs=runner.num_graphs,
            )
        )
    release = getattr_static(pipeline, "release_captured_graphs", None)
    if issubclass(type(release), (staticmethod, classmethod)):
        release = release.__func__
    return DiffusionGraphState(
        rank=rank,
        coverage="incomplete" if unresolved else "unknown" if paths is None else "declared",
        owners=owners,
        idle=idle,
        unresolved=sorted(unresolved),
        has_release_hook=callable(release),
    )


def _denoise_binding(pipeline: nn.Module) -> tuple[GraphedForward, _StepForward, DenoiseGraphRevision]:
    state = inspect_diffusion_graph_state(pipeline, rank=0)
    if state["coverage"] != "declared" or state["idle"] or len(state["owners"]) != 1:
        raise ValueError("Expected one declared, live denoise graph owner")
    (owner,) = state["owners"]
    if owner["path"] != "_denoise_graph_runner":
        raise ValueError("Unsupported denoise graph slot")
    runner: GraphedForward = vars(pipeline)[owner["path"]]
    step = runner.module
    if runner not in _RUNNERS or runner.group is not None or type(step) is not _StepForward:
        raise ValueError("Expected a single-rank builder-owned denoise graph")
    if type(step._fn) is not MethodType or step._fn.__self__ is not pipeline:
        raise ValueError("Expected a local pipeline method")
    if not runner.enabled or current_omni_platform.is_graph_capturing():
        raise RuntimeError("Cannot rebind a disabled runner or during graph capture")
    return runner, step, DenoiseGraphRevision(owner["owner_id"], runner.pool_epoch, step.revision)


def denoise_graph_revision(pipeline: nn.Module) -> DenoiseGraphRevision:
    """Read the current generation for a single-rank, standard denoise step."""
    return _denoise_binding(pipeline)[2]


def rebind_denoise_graph(
    pipeline: nn.Module,
    *,
    expected: DenoiseGraphRevision,
    replacement: MethodType,
    synchronize: Callable[[], None],
) -> DenoiseGraphRevision:
    """Rebind under the coordinator's exclusive, drained worker gate. This does not run a request."""
    runner, step, revision = _denoise_binding(pipeline)
    if revision != expected:
        raise RuntimeError("Stale denoise graph revision")
    if type(replacement) is not MethodType or replacement.__self__ is not pipeline:
        raise ValueError("Expected a replacement method on the same pipeline")
    previous = step._fn
    if replacement.__func__ is cast(MethodType, previous).__func__:
        return revision
    synchronize()
    active, adapter, current = _denoise_binding(pipeline)
    if active is not runner or adapter is not step or current != revision or step._fn is not previous:
        raise RuntimeError("Denoise graph changed during synchronization")
    runner.release_captured_graphs()
    step.rebind(runner, replacement)
    return DenoiseGraphRevision(revision.owner_id, runner.pool_epoch, step.revision)


def invalidate_denoise_graphs(reason: str) -> None:
    """Drop every captured denoise graph in this process; later steps recapture.

    For state a graph froze that lives outside the step arguments and outside
    the pipeline, such as which LoRA adapter is active: its Python branches ran
    once at capture time, so a replay keeps the capture-time adapter.
    """
    for runner in list(_RUNNERS):
        if runner.num_graphs:
            logger.debug("%s: dropping %d captured denoise graph(s) (%s)", runner.name, runner.num_graphs, reason)
            runner.clear()


def release_pipeline_denoise_graphs(pipeline: object) -> None:
    """Release only the denoise graphs owned by this quiescent pipeline."""
    runner = getattr(pipeline, "_denoise_graph_runner", None)
    if isinstance(runner, GraphedForward):
        runner.release_captured_graphs()


def release_denoise_graphs_after_denoise(od_config: Any, runner: GraphedForward | None) -> None:
    """Free ``runner``'s graph pools before decode if ``diffusion_graph_release_after_denoise`` is set.

    Resident graphs keep their memory pools through VAE decode, which can tip a
    request that fits eager into OOM. Dropping them returns that memory, and the
    next request recaptures.
    """
    if runner is None or not runner.num_graphs:
        return
    if not od_config.diffusion_graph_release_after_denoise:
        return
    logger.debug("%s: releasing %d captured denoise graph(s) before decode", runner.name, runner.num_graphs)
    runner.clear()
    current_omni_platform.empty_cache()


@contextmanager
def _cache_emptied_first() -> Iterator[None]:
    """Capture context with ``diffusion_graph_release_after_denoise``.

    The previous request's decode left its blocks cached in the default pool,
    which a new graph's private pool cannot reuse; returning them first keeps
    the recapture from stacking on top of them.
    """
    if not current_omni_platform.is_graph_capturing():
        current_omni_platform.empty_cache()
    yield


def _step_dependent_attention(od_config: Any) -> str | None:
    """Why attention would change from one denoise step to the next, if it would.

    Attention layers read the step index or timestep off the forward context, not
    off the step's arguments, so a replay would keep the capture step's choice.
    """
    from vllm_omni.diffusion.data import AttentionSpec

    kv_cache_dtype = od_config.diffusion_kv_cache_dtype
    skip_steps = od_config.diffusion_kv_cache_skip_step_indices
    if kv_cache_dtype not in (None, "auto", "float") and skip_steps:
        return "diffusion_kv_cache_skip_steps makes KV quantization depend on the step index"
    # Checked even with an empty default: requests can bring their own ranges.
    if od_config.diffusion_attention_schedule is not None:
        return "diffusion_attention_schedule selects the attention profile by step index"
    attention_config = od_config.diffusion_attention_config
    if attention_config is not None:
        specs = [attention_config.default, *attention_config.per_role.values()]
        for spec in specs:
            if not isinstance(spec, AttentionSpec):
                continue
            quant = spec.quant
            if quant is not None and quant.precision is not None and skip_steps:
                return "diffusion_kv_cache_skip_steps makes quant.precision depend on the step index"
            skip_softmax = spec.skip_softmax
            if skip_softmax is not None and skip_softmax.disabled_until_timestep > 0:
                return "TRTLLM_ATTN skip_softmax.disabled_until_timestep makes attention depend on the timestep"
    return None


def _refusal(od_config: Any) -> str | None:
    # Lazy: the offloader package imports diffusion.data, which imports the LoRA
    # manager, which imports this module.
    from vllm_omni.diffusion.offloader.config import offload_enabled

    if od_config.enforce_eager:
        return "enforce_eager=True"
    kv_mode = DiffusionKVCacheMode(od_config.diffusion_kv_mode or DiffusionKVCacheMode.DENSE_LEGACY)
    if kv_mode is not DiffusionKVCacheMode.DENSE_LEGACY:
        # The attention layers take the paged KV adapter (block tables, slot
        # mapping) from the forward context, not from the step's arguments, so
        # a replay would keep reading the capture-time request's KV layout.
        return f"diffusion_kv_mode={kv_mode.value!r} reads per-request paged KV state outside the step arguments"
    if (step_dependent := _step_dependent_attention(od_config)) is not None:
        return step_dependent
    cache_backend = od_config.cache_backend or "none"
    if cache_backend != "none":
        return f"cache_backend={cache_backend!r} decides per step whether the transformer runs at all"
    if offload_enabled(od_config):
        # Every strategy (model-level, layerwise, distributed layerwise) and the
        # diffusion_offload_config API: hooks move or all-gather the weights.
        return "CPU offload moves the weights that a captured graph reads"
    parallel_config = od_config.parallel_config
    if parallel_config.pipeline_parallel_size > 1:
        return "pipeline parallelism hands intermediate tensors between stages"
    if parallel_config.data_parallel_size > 1:
        # Replicas serve different requests, so one can capture a new shape while
        # another replays; the world-group capture agreement would then pair with
        # another replica's next collective and hang.
        return "data parallel replicas capture independently, so the capture agreement across ranks would deadlock"
    return None


def _capture_agreement_group() -> torch.distributed.ProcessGroup | None:
    """The DiT ranks' group, so a capture failure on one rank turns graphs off on all."""
    from vllm_omni.diffusion.distributed.parallel_state import get_world_group

    try:
        world = get_world_group()
    except AssertionError:
        return None
    return world.device_group if world.world_size > 1 else None


def _multi_rank_refusal(group: torch.distributed.ProcessGroup | None) -> str | None:
    # torch 2.14.0+xpu / oneCCL 2022.1.2: an XPU graph never frees the buffers of
    # the collectives it recorded, so every recapture leaks activation-sized memory
    # until the device runs out (a TP4 + EP DiT on B70 dies within a few requests).
    # Lift this refusal once the leak is fixed upstream.
    if group is not None and current_omni_platform.device_type == "xpu":
        return "XPU graphs leak the buffers of every captured collective, so a multi-rank DiT runs out of memory"
    return None


def build_denoise_graph_runner(
    od_config: Any,
    fn: Callable[..., Any],
    name: str,
    *,
    refusal: str | None = None,
) -> GraphedForward | None:
    """Return a graphed step runner if ``od_config`` opts in and nothing makes a step unsafe to replay.

    ``fn`` takes keyword arguments only (tensors, dicts/lists/tuples of them,
    and primitives) and returns a tensor or a container of tensors. ``refusal``
    lets the pipeline add its own reason to stay eager. The runner is called as
    ``runner(**kwargs)`` and returns fresh tensors on every call.
    """
    from vllm_omni.diffusion.distributed.utils import get_local_device

    requested = bool(od_config.diffusion_use_graph)
    # Stated either way: a silent None is indistinguishable from "engaged and did not pay".
    logger.info("%s: diffusion_use_graph=%s", name, requested)
    if not requested:
        return None
    refusal = refusal or _refusal(od_config)
    group = _capture_agreement_group()
    refusal = refusal or _multi_rank_refusal(group)
    if refusal is not None:
        logger.warning("%s: diffusion_use_graph ignored because %s", name, refusal)
        return None
    device = get_local_device()
    graph_cls = current_omni_platform.get_graphed_forward_cls()
    release = bool(od_config.diffusion_graph_release_after_denoise)
    runner = graph_cls(
        _StepForward(fn),
        device=device,
        max_entries=DENOISE_GRAPH_MAX_ENTRIES,
        warmup_iters=1,
        group=group,
        name=name,
        capture_context=_cache_emptied_first if release else None,
    )
    if not runner.enabled:
        logger.warning(
            "%s: diffusion_use_graph ignored because %s cannot capture device graphs on %s",
            name,
            graph_cls.__name__,
            device,
        )
        return None
    _RUNNERS.add(runner)
    return runner


def warn_if_denoise_graph_unsupported(od_config: Any, pipeline: Any) -> None:
    """Say so when ``diffusion_use_graph`` is set on a pipeline that never builds a runner.

    Pipelines opt in by assigning ``self._denoise_graph_runner`` (``None`` when refused, which
    :func:`build_denoise_graph_runner` already reports); anything else would ignore the flag silently.
    """
    if od_config.diffusion_use_graph and not hasattr(pipeline, "_denoise_graph_runner"):
        logger.warning(
            "diffusion_use_graph=True is ignored: %s does not support denoise graphs; running eager.",
            type(pipeline).__name__,
        )
