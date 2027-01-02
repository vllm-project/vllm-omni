# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Registered final layouts and Loader-owned online quantization state."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn

from ..components import ComponentCatalog, TensorDecl
from ..errors import ConstructionError, WriteError
from ..interfaces import WritePartition
from .manifest import WriteGroup


@dataclass(frozen=True)
class QuantOutputSpec:
    """One final layer-local output layout, independent of checkpoint values."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]


@dataclass(frozen=True)
class QuantInputWrite:
    """One original loader's validated contiguous destination and lazy source."""

    start: int
    source: torch.Tensor


class PartialQuantizer(Protocol):
    """Produce only owned physical outputs from original lazy loader writes."""

    def __call__(
        self,
        layer: QuantLayer,
        inputs: Mapping[str, Sequence[QuantInputWrite]],
        partitions: Mapping[str, WritePartition],
        device: torch.device,
    ) -> Mapping[str, torch.Tensor]:
        """Preserve the registered method's exact statistics, bytes and runtime state."""


@dataclass(frozen=True)
class QuantizationSpec:
    """Original loader inputs and jointly produced final outputs for one method."""

    inputs: tuple[str, ...]
    outputs: tuple[QuantOutputSpec, ...]
    identity: str
    tp_collective: bool = False
    kernel: str | None = None
    partial: PartialQuantizer | None = None
    init_processed: Callable[[QuantLayer], None] | None = None


class QuantMethod(Protocol):
    """The existing method operation retained by unified materialization."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Transform complete preweights and initialize runtime attributes."""


_REGISTRY: dict[type, Callable[[nn.Module], QuantizationSpec]] = {}


def register_quantization_method(method: type, specs: Callable[[nn.Module], QuantizationSpec]) -> None:
    """Register an exact method type's final layout declaration, rejecting conflicts."""
    if method in _REGISTRY and _REGISTRY[method] is not specs:
        raise ConstructionError(f"quantization method already registered: {method.__qualname__}")
    _REGISTRY[method] = specs


def _per_tensor_fp8(layer: nn.Module) -> QuantizationSpec:
    """Declare pinned CUDA Cutlass per-tensor FP8, including static kernel padding."""
    from vllm.model_executor.kernels.linear.fp8.cutlass import CutlassFp8LinearKernel
    from vllm.platforms import current_platform

    method = layer.quant_method
    if type(method.fp8_linear) is not CutlassFp8LinearKernel or method.requantization_source is not None:
        raise ConstructionError("unified per-tensor FP8 requires Cutlass without requantization")
    n, k = layer.weight.shape
    padded_k, padded_n = (k + 15) // 16 * 16, (n + 15) // 16 * 16
    inputs = tuple(name for name, _ in layer.named_parameters(recurse=False))
    if set(inputs) - {"weight", "bias"}:
        raise ConstructionError("unexpected per-tensor FP8 preweights")
    outputs = [
        QuantOutputSpec("weight", (padded_k, padded_n), current_platform.fp8_dtype(), (1, padded_k)),
        QuantOutputSpec("weight_scale", (1,), torch.float32, (1,)),
    ]
    bias = layer._parameters.get("bias")
    if bias is not None:
        outputs.append(QuantOutputSpec("bias", tuple(bias.shape), bias.dtype, tuple(bias.stride())))
    collective = layer.tp_size > 1 and (
        layer.input_size != layer.input_size_per_partition or layer.output_size != layer.output_size_per_partition
    )
    return QuantizationSpec(
        inputs,
        tuple(outputs),
        "fp8-per-tensor-static-amax-v1",
        collective,
        f"{type(method.fp8_linear).__module__}.{type(method.fp8_linear).__qualname__}",
        partial=_partial_per_tensor_fp8,
        init_processed=_init_processed_fp8,
    )


def quant_output_specs(layer: nn.Module) -> QuantizationSpec | None:
    """Return registered final outputs; reject every unknown quantization method."""
    method = getattr(layer, "quant_method", None)
    if method is None:
        return None
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    if type(method) in (UnquantizedLinearMethod, UnquantizedEmbeddingMethod):
        return None
    if Fp8PerTensorOnlineLinearMethod not in _REGISTRY:
        register_quantization_method(Fp8PerTensorOnlineLinearMethod, _per_tensor_fp8)
    producer = _REGISTRY.get(type(method))
    if producer is None:
        raise ConstructionError(
            f"unregistered quantization method: {type(method).__module__}.{type(method).__qualname__}"
        )
    spec = producer(layer)
    if not isinstance(spec.identity, str) or not spec.identity:
        raise ConstructionError("quantization method must declare a stable transform identity")
    parameters = dict(layer.named_parameters(recurse=False))
    if not spec.inputs or set(spec.inputs) != set(parameters) or len(set(spec.inputs)) != len(spec.inputs):
        raise ConstructionError("quantization declaration must cover every preweight exactly once")
    names = tuple(output.name for output in spec.outputs)
    if not names or len(set(names)) != len(names):
        raise ConstructionError("quantization outputs must have unique names")
    for output in spec.outputs:
        if (
            not output.name.isidentifier()
            or len(output.shape) != len(output.stride)
            or any(size < 0 for size in output.shape)
            or any(stride < 0 for stride in output.stride)
        ):
            raise ConstructionError("invalid quantization output layout", where=output.name)
    return spec


@dataclass
class QuantLayer:
    """One canonical layer's original preweights, aliases, and declared outputs."""

    path: str
    aliases: tuple[str, ...]
    module: nn.Module
    method: QuantMethod
    spec: QuantizationSpec
    parameters: dict[str, nn.Parameter]
    loaders: dict[str, Callable]
    started: bool = False
    complete: bool = False

    def name(self, local: str) -> str:
        """Qualify a layer-local tensor name."""
        return f"{self.path}.{local}" if self.path else local


class QuantizationPlan:
    """Retain quantization semantics inside Loader, projecting only opaque metadata."""

    def __init__(self, modules: Mapping[str, nn.Module]) -> None:
        """Discover exact registered methods and reclaim their original parameter loaders."""
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO, _get_original_loader

        paths: dict[int, list[str]] = {}
        for path, module in modules.items():
            paths.setdefault(id(module), []).append(path)
        self.layers: list[QuantLayer] = []
        preweights: set[int] = set()
        for aliases in paths.values():
            path = aliases[0]
            module = modules[path]
            spec = quant_output_specs(module)
            if spec is None:
                continue
            parameters = dict(module.named_parameters(recurse=False))
            if any(id(parameter) in preweights for parameter in parameters.values()):
                raise ConstructionError("quantized layers cannot share preweight objects", where=path)
            preweights.update(id(parameter) for parameter in parameters.values())
            loaders = {name: _get_original_loader(parameter) for name, parameter in parameters.items()}
            for name, parameter in parameters.items():
                parameter.weight_loader = loaders[name]
            LAYERWISE_INFO.pop(module, None)
            self.layers.append(
                QuantLayer(path, tuple(aliases[1:]), module, module.quant_method, spec, parameters, loaders)
            )

    @property
    def transient_bytes(self) -> int:
        """Return the largest layer's complete preweight allocation."""
        return max(
            (sum(parameter.nbytes for parameter in layer.parameters.values()) for layer in self.layers), default=0
        )

    @property
    def write_groups(self) -> tuple[WriteGroup, ...]:
        """Project atomic output ownership without exposing quantization semantics."""
        return tuple(
            WriteGroup(
                layer.path or "<root>",
                tuple(layer.name(output.name) for output in layer.spec.outputs),
                "tp" if layer.spec.tp_collective else None,
            )
            for layer in self.layers
        )

    def catalog_outputs(self, sources: Mapping[str, str]) -> dict[str, tuple[TensorDecl, ...]]:
        """Replace preweight metadata with final output declarations and aliases."""
        result = {}
        for layer in self.layers:
            source = next(
                (sources[layer.name(name)] for name in layer.spec.inputs if layer.name(name) in sources), None
            )
            outputs = []
            for output in layer.spec.outputs:
                parameter = layer.parameters.get(output.name)
                local_names = (output.name,) + tuple(
                    name
                    for name, value in layer.module._parameters.items()
                    if name != output.name and parameter is not None and value is parameter
                )
                aliases = tuple(
                    f"{path}.{name}" if path else name
                    for path in (layer.path, *layer.aliases)
                    for name in local_names
                    if path != layer.path or name != output.name
                )
                outputs.append(
                    TensorDecl(
                        layer.name(output.name),
                        aliases,
                        layer.path,
                        "quant_output",
                        output.shape,
                        output.dtype,
                        output.stride,
                        True,
                        source,
                    )
                )
            result[layer.path] = tuple(outputs)
        return result

    def content_metadata(self, catalog: ComponentCatalog) -> dict[str, list[dict[str, object]]]:
        """Fingerprint registered transform semantics without producer assignments."""
        import vllm

        result: dict[str, list[dict[str, object]]] = {}
        for layer in self.layers:
            owner = catalog.owner(layer.name(layer.spec.outputs[0].name))
            result.setdefault(owner, []).append(
                {
                    "layer": layer.path,
                    "method": f"{type(layer.method).__module__}.{type(layer.method).__qualname__}",
                    "transform": layer.spec.identity,
                    "kernel": layer.spec.kernel,
                    "registry_version": 1,
                    "vllm": vllm.__version__,
                    "torch": torch.__version__,
                    "inputs": [
                        (name, tuple(parameter.shape), str(parameter.dtype), tuple(parameter.stride()))
                        for name, parameter in layer.parameters.items()
                    ],
                    "outputs": [
                        (output.name, output.shape, str(output.dtype), output.stride) for output in layer.spec.outputs
                    ],
                }
            )
        return result


@dataclass(frozen=True)
class _WeightRun:
    """A contiguous unpadded input rectangle and its owned padded output offset."""

    start: int
    stop: int
    output: int
    rows: int
    width: int


def _owned_weight_runs(n: int, k: int, padded_k: int, first: int, last: int) -> tuple[_WeightRun, ...]:
    """Invert a physical padded interval using at most two boundary rows and one rectangle."""
    if first == last:
        return ()
    runs = []
    first_row, first_col = divmod(first, padded_k)
    last_row, last_col = divmod(last, padded_k)
    if first_col and first_row < n:
        stop_col = min(k, last_col if last_row == first_row else padded_k)
        if first_col < stop_col:
            runs.append(_WeightRun(first_row * k + first_col, first_row * k + stop_col, 0, 1, stop_col - first_col))
    begin = first_row + bool(first_col)
    end = min(last_row, n)
    if begin < end:
        runs.append(_WeightRun(begin * k, end * k, begin * padded_k - first, end - begin, k))
    if last_col and last_row < n and (last_row != first_row or not first_col):
        width = min(last_col, k)
        if width:
            runs.append(_WeightRun(last_row * k, last_row * k + width, last_row * padded_k - first, 1, width))
    return tuple(runs)


def materialize_quant_input(
    writes: Sequence[QuantInputWrite],
    ranges: Sequence[tuple[int, int]],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Copy source rectangles into one compact allocation without flattening strided views."""
    from .reader import _interval_selections

    values = torch.empty(sum(last - first for first, last in ranges), dtype=dtype, device=device)
    cursor = 0
    for first, last in ranges:
        for write in writes:
            begin = max(first, write.start)
            end = min(last, write.start + write.source.numel())
            if begin < end:
                regions = (
                    _interval_selections(begin - write.start, end - write.start, tuple(write.source.shape))
                    if write.source.ndim
                    else [((), 1)]
                )
                offset = cursor + begin - first
                for selection, length in regions:
                    source = write.source[selection]
                    values.narrow(0, offset, length).view(source.shape).copy_(source)
                    offset += length
        cursor += last - first
    return values


def _partial_per_tensor_fp8(
    layer: QuantLayer,
    inputs: Mapping[str, Sequence[QuantInputWrite]],
    partitions: Mapping[str, WritePartition],
    device: torch.device,
) -> Mapping[str, torch.Tensor]:
    """Apply the registered native FP8 recipe to disjoint compact preweights."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.online.fp8 import _fp8_scale
    from vllm.model_executor.layers.quantization.utils.quant_utils import amax_for_tp_weight_quant, weight_amax

    weight = layer.parameters["weight"]
    n, k = weight.shape
    output = next(output for output in layer.spec.outputs if output.name == "weight")
    padded_k = output.shape[0]
    partition = partitions["weight"]
    first, last = partition.start // output.dtype.itemsize, partition.stop // output.dtype.itemsize
    runs = _owned_weight_runs(n, k, padded_k, first, last)
    values = materialize_quant_input(inputs["weight"], [(run.start, run.stop) for run in runs], weight.dtype, device)
    amax = weight_amax(values).reshape(1) if values.numel() else torch.zeros(1, dtype=weight.dtype, device=device)
    torch.distributed.all_reduce(amax, op=torch.distributed.ReduceOp.MAX, group=partition.group)
    amax = amax_for_tp_weight_quant(amax, layer.spec.tp_collective)
    scale = _fp8_scale(amax)
    owned = torch.zeros(last - first, dtype=output.dtype, device=device)
    if values.numel():
        quantized, _ = ops.scaled_fp8_quant(values.reshape(1, -1), scale=scale)
        cursor = 0
        for run in runs:
            target = owned.as_strided((run.rows, run.width), (padded_k, 1), run.output)
            target.copy_(quantized.reshape(-1).narrow(0, cursor, run.stop - run.start).reshape(run.rows, run.width))
            cursor += run.stop - run.start
    result = {"weight": owned}
    for output in layer.spec.outputs:
        partition = partitions[output.name]
        first, last = partition.start // output.dtype.itemsize, partition.stop // output.dtype.itemsize
        if output.name == "weight_scale":
            result[output.name] = scale.narrow(0, first, last - first)
        elif output.name == "bias":
            parameter = layer.parameters[output.name]
            result[output.name] = materialize_quant_input(inputs[output.name], [(first, last)], parameter.dtype, device)
        elif output.name != "weight":
            raise WriteError("unsupported partial FP8 output", where=layer.name(output.name))
    _init_processed_fp8(layer)
    return result


def _init_processed_fp8(layer: QuantLayer) -> None:
    """Install Cutlass runtime metadata when another producer owns the final bytes."""
    from vllm.model_executor.utils import weights_already_processed

    n, k = layer.parameters["weight"].shape
    with weights_already_processed():
        layer.method.process_weights_after_loading(layer.module)
    layer.module.processed_weight_dims = (0, 1)
    layer.module.quant_method.fp8_linear.logical_output_size = n
    if k % 16 or n % 16:
        layer.parameters["weight"].weight_loader = layer.module.quant_method.fp8_linear.padded_weight_loader
