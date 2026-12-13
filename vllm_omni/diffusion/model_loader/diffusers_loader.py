# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import contextlib
import dataclasses
import fnmatch
import glob
import inspect
import json
import os
import re
import time
from collections.abc import Callable, Generator, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import huggingface_hub
import torch
from torch import nn
from vllm.config.load import LoadConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.weight_utils import (
    download_weights_from_hf,
    filter_files_not_needed_for_inference,
    maybe_download_from_modelscope,
    multi_thread_safetensors_weights_iterator,
    pt_weights_iterator,
    safetensors_weights_iterator,
)
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.attention.backends.trtllm_calibration import apply_skip_softmax_calibration
from vllm_omni.diffusion.attention.layer import validate_attention_schedule_candidates
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.hsdp import (
    HSDPInferenceConfig,
    HSDPShardContext,
    apply_hsdp_to_model,
    finalize_hsdp_root,
    prepare_hsdp_shard_context,
    shard_hsdp_module,
)
from vllm_omni.diffusion.lora.manager import LoRABackend
from vllm_omni.diffusion.model_loader.checkpoint_adapters import (
    get_checkpoint_adapter,
)
from vllm_omni.diffusion.model_loader.cooperative_staging import (
    cooperative_staging_weights_iterator,
    local_cooperative_context,
    prepare_cooperative_staging,
)
from vllm_omni.diffusion.model_loader.host_weight_loader import HWRLoaderMixin, _HWRCommitError
from vllm_omni.diffusion.model_loader.host_weight_plan import (
    HostWeightPlan,
    TensorBinding,
    build_checkpoint_binding_plan,
    build_checkpoint_mmap_plan,
    has_online_quantization,
)
from vllm_omni.diffusion.model_loader.prewarm import (
    checkpoint_fully_resident,
    parent_prewarm_is_active,
    pause_parent_prewarm_copy,
    resume_parent_prewarm_copy,
    should_pause_for_demand,
    start_weights_prewarm,
    stop_weights_prewarm,
    yield_parent_prewarm_file,
)
from vllm_omni.diffusion.model_loader.weight_reload import prepare_model_for_weight_reload
from vllm_omni.diffusion.models.diffusers_adapter.pipeline_diffusers_adapter import DiffusersAdapterPipeline
from vllm_omni.diffusion.offloader.component_utils import encoder_component_type
from vllm_omni.diffusion.offloader.config import (
    DIT_COMPONENT,
    TEXT_ENCODER_COMPONENT,
    OffloadStrategy,
    resolve_offload,
    validate_disk_backing,
)
from vllm_omni.diffusion.offloader.module_collector import ModuleDiscovery, PipelineModules
from vllm_omni.diffusion.offloader.offload_plan import BackingKind, OffloadPlan, get_offload_plan
from vllm_omni.diffusion.registry import DiffusionModelRegistry, initialize_model
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.transformers_utils.repo_utils import hf_api
from vllm_omni.utils.startup_timing import startup_span

if TYPE_CHECKING:
    from vllm_omni.distributed.weight_sharing.adapters import WeightSharingAdapter
    from vllm_omni.distributed.weight_sharing.backend import ImportedWeights
    from vllm_omni.distributed.weight_sharing.contracts import WeightSharingBackend


# download_gguf was removed from upstream vLLM (commit 6635279d8).
# Inlined from the last upstream version before the GGUF plugin migration.
def download_gguf(
    repo_id: str,
    quant_type: str,
    cache_dir: str | None = None,
    revision: str | None = None,
    ignore_patterns: str | list[str] | None = None,
) -> str:
    allow_patterns = [
        f"*-{quant_type}.gguf",
        f"*-{quant_type}-*.gguf",
        f"*/*-{quant_type}.gguf",
        f"*/*-{quant_type}-*.gguf",
    ]
    folder = download_weights_from_hf(
        model_name_or_path=repo_id,
        cache_dir=cache_dir,
        allow_patterns=allow_patterns,
        revision=revision,
        ignore_patterns=ignore_patterns,
    )
    local_files: list[str] = []
    for pattern in allow_patterns:
        glob_pattern = os.path.join(folder, pattern)
        local_files.extend(glob.glob(glob_pattern))
    if not local_files:
        raise ValueError(f"Downloaded GGUF files not found in {folder} for quant_type {quant_type}")
    local_files.sort(key=lambda x: (x.count("-"), x))
    return local_files[0]


logger = init_logger(__name__)


def _natural_sort_key(filepath: str) -> list:
    """Natural sort key for filenames with numeric components, e.g.
    model-00001-of-00005.safetensors -> ['model-', 1, '-of-', 5, '.safetensors']."""
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", os.path.basename(filepath))]


def _is_offline_quantized_checkpoint(quant_config: object) -> bool:
    """Return True when quantized weights are serialized in the checkpoint."""
    return (
        getattr(quant_config, "data_type", None) == "mx_fp"
        or bool(getattr(quant_config, "is_checkpoint_quantized", False))
        or _is_serialized_fp8_or_nvfp4(quant_config)
    )


def _is_serialized_fp8_or_nvfp4(quant_config: object) -> bool:
    checkpoint_markers = (
        "is_checkpoint_fp8_serialized",
        "is_checkpoint_nvfp4_serialized",
    )
    if any(bool(getattr(quant_config, marker, False)) for marker in checkpoint_markers):
        return True
    layers = getattr(quant_config, "quantized_layers", None)
    return bool(
        getattr(getattr(quant_config, "nvfp4_config", None), "is_checkpoint_nvfp4_serialized", False)
        and layers
        and all(layer.get("quant_algo") in ("FP8", "NVFP4") for layer in layers.values())
    )


DIFFUSION_MODEL_WEIGHTS_INDEX = "diffusion_pytorch_model.safetensors.index.json"
TRANSFORMER_WEIGHTS_INDEX = "model.safetensors.index.json"
DIFFUSION_MODEL_BIN_WEIGHTS_INDEX = "diffusion_pytorch_model.bin.index.json"
SAFETENSORS_INDEX_FILES = [DIFFUSION_MODEL_WEIGHTS_INDEX, TRANSFORMER_WEIGHTS_INDEX]
PT_INDEX_FILES = [DIFFUSION_MODEL_BIN_WEIGHTS_INDEX]
SHARDED_SAFETENSORS_PATTERN = re.compile(r"^(?P<family>.+)-\d+-of-(?P<count>\d+)\.safetensors$")


def _validate_unindexed_safetensors_layout(weight_files: Sequence[str]) -> None:
    """Reject ambiguous shard families when no index is available."""
    shard_counts: dict[str, set[int]] = {}
    for weight_file in weight_files:
        match = SHARDED_SAFETENSORS_PATTERN.fullmatch(os.path.basename(weight_file))
        if match is not None:
            shard_counts.setdefault(match.group("family"), set()).add(int(match.group("count")))

    conflicts = {family: sorted(counts) for family, counts in shard_counts.items() if len(counts) > 1}
    if conflicts:
        raise ValueError(
            "Ambiguous unindexed safetensors checkpoint with conflicting shard totals: "
            f"{conflicts}. Refusing to load potentially stale checkpoint shards."
        )


def _resolve_custom_pipeline_cls(custom_pipeline_name: str | type | None) -> type:
    """Resolve a custom pipeline reference to a class.

    Accepts either a fully qualified name string (resolved via import) or an
    already-imported class object (returned as-is).
    """
    if custom_pipeline_name is None:
        raise ValueError("custom_pipeline_name is required for load_format='custom_pipeline'")
    if isinstance(custom_pipeline_name, str):
        return resolve_obj_by_qualname(custom_pipeline_name)
    if isinstance(custom_pipeline_name, type):
        return custom_pipeline_name
    raise TypeError(
        f"custom_pipeline_name must be a qualified name string or a class, got {type(custom_pipeline_name).__name__}"
    )


def _is_distributed_rank_zero() -> bool:
    return (
        not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
        or torch.distributed.get_rank() == 0
    )


def _encoder_transport_group_size(*, data_parallel_size: int, sequence_parallel_size: int, uses_allgather: bool) -> int:
    """Return the collective group size that stages one encoder's weights.

    The backend derives its AllGather group from the effective data-parallel
    size, which falls back to the sequence-parallel size when data parallel is
    one, and only uses that group for a component whose own transfer is
    AllGather. Mirror that rule here so the loader and the backend agree under
    sequence parallelism.
    """
    if not uses_allgather:
        return 1
    return data_parallel_size if data_parallel_size > 1 else sequence_parallel_size


def _host_weight_plan_transfer(dit_uses_allgather: bool, group_size: int) -> str:
    """Describe a host-weight plan with the same group the sources use."""
    return "AllGather" if dit_uses_allgather and group_size > 1 else "rank-local"


@dataclasses.dataclass(frozen=True)
class _HSDPLoadRoot:
    name: str
    module: nn.Module
    context: HSDPShardContext


@dataclasses.dataclass(frozen=True)
class _HSDPModuleLoadGroup:
    name: str
    module: nn.Module
    context: HSDPShardContext


@dataclasses.dataclass(frozen=True)
class _PreShardedHSDPLoadPlan:
    roots: list[_HSDPLoadRoot]
    groups: list[_HSDPModuleLoadGroup]
    bindings: dict[str, TensorBinding]
    binding_names: frozenset[str]


def _dit_modules_for_mmap_plan(
    modules: PipelineModules, plan: OffloadPlan | None, *, selected: bool = True
) -> tuple[tuple[str, nn.Module], ...]:
    """DiTs whose resolved backing keeps the checkpoint-mmap plan.

    A DiT declaring ``PINNED`` (or a reserved ``DISK`` declaration the resolver
    degrades) keeps the ordinary loader and pinned staging; planning it from
    the checkpoint would leave meta parameters behind. A DiT the run did not
    select is not planned at all: the ordinary loader must keep its weights,
    because the backend only realizes selected components.
    """
    if not selected:
        return ()
    declared = plan.component_backing if plan is not None else {}
    return tuple(
        (name, dit)
        for name, dit in zip(modules.dit_names, modules.dits)
        if declared.get(name, BackingKind.CHECKPOINT_MMAP) is BackingKind.CHECKPOINT_MMAP
    )


def _meta_components_outside_plan(
    plan: HostWeightPlan,
    component_modules: Sequence[tuple[str, nn.Module]],
) -> list[str]:
    """Components left on meta although the plan does not own their source."""
    planned = plan.planned_source_prefixes
    return [
        prefix
        for prefix, module in component_modules
        if f"{prefix}." not in planned
        and any(getattr(tensor, "is_meta", False) for tensor in (*module.parameters(), *module.buffers()))
    ]


class DiffusersPipelineLoader(HWRLoaderMixin):
    """Model loader that can load diffusers pipeline components from disk."""

    @dataclasses.dataclass
    class ComponentSource:
        """A source for weights."""

        model_or_path: str
        """The model ID or path."""

        subfolder: str | None
        """The subfolder inside the model repo."""

        revision: str | None
        """The optional model revision."""

        prefix: str = ""
        """A prefix to prepend to all weights."""

        fall_back_to_pt: bool = True
        """Whether .pt weights can be used."""

        allow_patterns_overrides: list[str] | None = None
        """If defined, weights will load exclusively using these patterns."""

        weight_name_patterns: tuple[str, ...] | None = None
        """Optional tensor-name globs applied before safetensor materialization."""

        weight_iterator_factory: Callable[[], Iterable[tuple[str, torch.Tensor]]] | None = None
        """Optional streaming reader yielding unprefixed names; bypasses default prep and DLO mmap."""

        _prepared_weights: tuple[str, list[str], bool] | None = dataclasses.field(
            default=None, init=False, repr=False, compare=False
        )

        tp_shared: bool = True
        """Hint that every rank of the tensor-parallel group loads this source.

        Cooperative staging and the residency vote are collectives, so they may
        only run for a source that all ranks iterate. The loader verifies this at
        load start by exchanging the source lists (``_agree_tp_shared_sources``)
        and cooperates only for a prefix that is both reported by every rank and
        allowed here. Agreement therefore cannot grant cooperation this field
        denies - only withhold it - and this field alone decides when the exchange
        could not run. Set ``False`` for sources a model
        appends on a subset of ranks (for example a text encoder sharded over
        ``text_encoder_tp_size`` ranks); such a source loads per rank, which is
        also the only correct behaviour, since no peer holds the tensors its owner
        would broadcast.
        """

    counter_before_loading_weights: float = 0.0
    counter_after_loading_weights: float = 0.0

    def __init__(self, load_config: LoadConfig, od_config: OmniDiffusionConfig):
        self.load_config = load_config
        self.od_config = od_config
        self.quant_config = od_config.quantization_config
        self.parallel_config = od_config.parallel_config
        self.host_weight_plan: HostWeightPlan | None = None
        self._hwr_state: dict[str, object] | None = None
        self._last_load_request: dict[str, object] | None = None
        self._force_canonical_load = False
        # True while this rank loads weights that no peer loads (the HSDP
        # broadcast source). Staging collectives must stay off: peers are already
        # blocked in the broadcast, so a preflight here would wait forever.
        self._rank_local_weight_load = False
        # Prefixes of ``weights_sources`` that every TP rank iterates, as agreed
        # once per load. ``None`` means "not established", in which case the
        # per-model ``ComponentSource.tp_shared`` hint decides.
        self._tp_shared_prefixes: set[str] | None = None
        self._tp_shared_probed = False

    def take_host_weight_plan(self) -> HostWeightPlan | None:
        """Transfer the loader-produced plan to the offload backend."""
        plan = self.host_weight_plan
        self.host_weight_plan = None
        return plan

    @staticmethod
    def _repo_relative_path(subfolder: str | None, filename: str) -> str:
        if subfolder is None:
            return filename
        prefix = f"{subfolder.rstrip('/')}/"
        return filename if filename.startswith(prefix) else f"{prefix}{filename.lstrip('/')}"

    def _resolve_weight_index(
        self,
        model_name_or_path: Path | str,
        subfolder: str | None,
        revision: str | None,
        index_files: Sequence[str],
    ) -> list[str] | None:
        """Resolve an index and return its authoritative shard manifest."""
        is_local = os.path.isdir(model_name_or_path)
        index_paths: list[tuple[str, Path]] = []
        for index_file in index_files:
            repo_index_path = self._repo_relative_path(subfolder, index_file)
            if is_local:
                index_path = Path(model_name_or_path) / repo_index_path
                if index_path.is_file():
                    index_paths.append((index_file, index_path))
                continue

            try:
                index_path = hf_api().hf_hub_download(
                    repo_id=str(model_name_or_path),
                    filename=repo_index_path,
                    cache_dir=self.load_config.download_dir,
                    revision=revision,
                    local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
                )
            except huggingface_hub.errors.EntryNotFoundError:
                continue
            index_paths.append((index_file, Path(index_path)))

        if len(index_paths) > 1:
            raise ValueError(
                f"Multiple index files found in {model_name_or_path} with subfolder {subfolder}: "
                f"{[index_file for index_file, _ in index_paths]}"
            )
        if not index_paths:
            return None

        index_file, index_path = index_paths[0]
        with open(index_path) as f:
            index = json.load(f)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Weight index {index_file} must contain a non-empty `weight_map`")
        if not all(isinstance(filename, str) and filename for filename in weight_map.values()):
            raise ValueError(f"Weight index {index_file} contains an invalid shard filename")
        return sorted(set(weight_map.values()))

    def _prepare_weights(
        self,
        model_name_or_path: str,
        subfolder: str | None,
        revision: str | None,
        fall_back_to_pt: bool,
        allow_patterns_overrides: list[str] | None,
    ) -> tuple[str, list[str], bool]:
        """Prepare weights for the model.

        If the model is not local, it will be downloaded."""
        model_name_or_path = maybe_download_from_modelscope(model_name_or_path, revision) or model_name_or_path

        is_local = os.path.isdir(model_name_or_path)
        load_format = self.load_config.load_format
        use_safetensors = False
        indexed_weight_files = None
        if allow_patterns_overrides is None:
            for index_files in (SAFETENSORS_INDEX_FILES, PT_INDEX_FILES):
                indexed_weight_files = self._resolve_weight_index(
                    model_name_or_path,
                    subfolder,
                    revision,
                    index_files,
                )
                if indexed_weight_files is not None:
                    break

        # only hf is supported currently
        if load_format == "auto":
            load_format = "hf"

        # Some quantized models use .pt files for storing the weights.
        if load_format == "hf":
            allow_patterns = ["*.safetensors", "*.bin"]
        else:
            raise ValueError(f"Unknown load_format: {load_format}")

        if fall_back_to_pt:
            allow_patterns += ["*.pt"]

        if allow_patterns_overrides is not None:
            allow_patterns = allow_patterns_overrides

        if not is_local and indexed_weight_files is not None:
            hf_folder: Path | str = download_weights_from_hf_specific(
                model_name_or_path=str(model_name_or_path),
                cache_dir=self.load_config.download_dir,
                allow_patterns=[self._repo_relative_path(subfolder, filename) for filename in indexed_weight_files],
                revision=revision,
                ignore_patterns=self.load_config.ignore_patterns,
                require_all=True,
            )
        elif not is_local:
            hf_folder = download_weights_from_hf(
                model_name_or_path,
                self.load_config.download_dir,
                allow_patterns,
                revision,
                subfolder=subfolder,
                ignore_patterns=self.load_config.ignore_patterns,
            )
        else:
            hf_folder = model_name_or_path

        if subfolder is not None:
            hf_folder = os.path.join(hf_folder, subfolder)

        if indexed_weight_files is not None:
            hf_weights_files = [os.path.join(hf_folder, filename) for filename in indexed_weight_files]
            missing_files = [filename for filename in hf_weights_files if not os.path.isfile(filename)]
            if missing_files:
                raise FileNotFoundError(f"Weight files referenced in index but missing: {missing_files}")
            use_safetensors = any(filename.endswith(".safetensors") for filename in hf_weights_files)
        else:
            hf_weights_files = []
            for pattern in allow_patterns:
                hf_weights_files += glob.glob(os.path.join(hf_folder, pattern))
                if hf_weights_files:
                    # Decide by actual files rather than pattern name (patterns may include subfolders).
                    use_safetensors = any(f.endswith(".safetensors") for f in hf_weights_files)
                    break
            if use_safetensors:
                _validate_unindexed_safetensors_layout(hf_weights_files)
            else:
                hf_weights_files = filter_files_not_needed_for_inference(hf_weights_files)

        if len(hf_weights_files) == 0:
            raise RuntimeError(f"Cannot find any model weights with `{model_name_or_path}`")

        return str(hf_folder), hf_weights_files, use_safetensors

    def prepare_source(self, source: "ComponentSource") -> tuple[str, list[str], bool]:
        """Resolve a component once when construction needs to inspect its checkpoint."""
        if source._prepared_weights is None:
            source._prepared_weights = self._prepare_weights(
                source.model_or_path,
                source.subfolder,
                source.revision,
                source.fall_back_to_pt,
                source.allow_patterns_overrides,
            )
        return source._prepared_weights

    @staticmethod
    def _notify_weight_source_resolved(
        model: nn.Module | None, prefix: str, weights_dir: str, weight_files: Sequence[str] | None
    ) -> None:
        callback = getattr(model, "on_weight_source_resolved", None) if model is not None else None
        if callable(callback):
            callback(prefix, weights_dir, tuple(weight_files) if weight_files is not None else None)

    def _stop_weights_prewarm(self) -> None:
        """Hand page-cache ownership from speculative prewarm to the loader."""
        handle = getattr(self, "_weights_prewarm_handle", None)
        if handle is not None:
            stopped = stop_weights_prewarm(handle)
            self._weights_prewarm_handle = None
            if not stopped:
                # The reader outlived the bounded stop+terminate window, so it
                # keeps issuing speculative I/O against the demand path. Say so
                # here: prewarm itself only logs, and this is the only place
                # that knows demand loading is about to start regardless.
                logger.warning(
                    "Weights prewarm reader did not stop before demand loading; "
                    "checkpoint I/O may be shared with speculative reads."
                )

    def _yield_prewarm_file(self, path: str) -> None:
        yield_parent_prewarm_file(path)
        handle = getattr(self, "_weights_prewarm_handle", None)
        if handle is not None:
            handle.yield_file(path)

    def _pause_prewarm_copy(self) -> None:
        pause_parent_prewarm_copy()
        handle = getattr(self, "_weights_prewarm_handle", None)
        if handle is not None:
            handle.pause_copy()

    def _resume_prewarm_copy(self) -> None:
        resume_parent_prewarm_copy()
        handle = getattr(self, "_weights_prewarm_handle", None)
        if handle is not None:
            handle.resume_copy()

    def _iter_safetensors(self, files: list[str], *, use_tqdm: bool, strategy: str):
        """Yield tensors file-by-file; pause remaining copies only while this
        component's staging actually needs the disk."""
        paused_here = False
        try:
            for index, path in enumerate(files):
                self._yield_prewarm_file(path)
                if index == 0 and should_pause_for_demand(path):
                    self._pause_prewarm_copy()
                    paused_here = True
                yield from safetensors_weights_iterator(
                    [path],
                    use_tqdm and index == 0,
                    strategy,
                )
        finally:
            if paused_here:
                self._resume_prewarm_copy()

    def _get_weights_iterator(
        self,
        source: "ComponentSource",
        model: nn.Module | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights based on the load format."""
        if source.weight_iterator_factory is not None:
            if self.counter_before_loading_weights == 0.0:
                self.counter_before_loading_weights = time.perf_counter()
            factory = source.weight_iterator_factory

            def prefixed_weights() -> Generator[tuple[str, torch.Tensor], None, None]:
                reader = iter(factory())
                try:
                    for name, tensor in reader:
                        yield source.prefix + name, tensor
                finally:
                    if close := getattr(reader, "close", None):
                        close()

            return prefixed_weights()
        hf_folder, hf_weights_files, use_safetensors = self.prepare_source(source)
        source._prepared_weights = None
        self._notify_weight_source_resolved(model, source.prefix, hf_folder, hf_weights_files)
        # Executors without a parent handoff may use local prewarm during
        # pipeline construction. Stop those broad readers before demand
        # loading so they cannot compete with targeted staging faults.
        self._stop_weights_prewarm()

        # Decide the static gate before choosing the source iterator. Excluded
        # paths must retain their existing multi-thread loader rather than pay
        # the deterministic-order cost for cooperation they will never enter.
        # Only config-derived conditions may gate the collective below; anything
        # this rank discovers at runtime (whether a safetensors snapshot is
        # complete, CUDA visibility, pinned availability, page-cache state) goes
        # into the vote instead, or one rank would enter while a peer skips it.
        staging_config_ok = self._staging_config_ok()
        use_pinned_staging = use_safetensors and staging_config_ok
        local_eligible = use_pinned_staging and torch.cuda.is_available() and is_pin_memory_available()

        # Cooperative TP staging plans byte buckets from the tensor stream and
        # runs one collective per bucket, assuming every rank sees the SAME
        # stream in the SAME order. The multi-thread iterator yields shards in
        # completion order — nondeterministic, so two ranks would compute
        # different bucket plans and their collectives would be malformed
        # (observed as a NCCL watchdog timeout, not an error). Force the
        # deterministic single-thread order whenever cooperation can engage.
        tp_cooperative = False
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size

                tp_cooperative = get_tensor_model_parallel_world_size() > 1
        except (ImportError, AttributeError, AssertionError, RuntimeError, ValueError):
            tp_cooperative = False

        cooperative_context = None
        # Collectives are per component, so they may only be issued for a source
        # that every rank iterates. The observed set (see
        # ``_agree_tp_shared_sources``) can only *withhold* cooperation from what the
        # annotation already allows, never grant it: an author may have meant
        # something else by ``tp_shared=False`` than rank-locality. When no exchange
        # ran, the annotation alone decides. Everything else - CUDA visibility,
        # pinned availability, page-cache state - travels inside the vote.
        agreed_prefixes = getattr(self, "_tp_shared_prefixes", None)
        source_shared = getattr(source, "tp_shared", True)
        if agreed_prefixes is not None:
            source_shared = source_shared and source.prefix in agreed_prefixes
        if (
            tp_cooperative
            and source_shared
            and staging_config_ok
            and not getattr(self, "_rank_local_weight_load", False)
        ):
            # Strict probe: a one-page-per-chunk hit is not enough to skip the
            # group load. Readahead faults that page without bringing the chunk
            # in, and the fallback then rereads the checkpoint on every rank.
            local_resident = (
                local_eligible and bool(hf_weights_files) and checkpoint_fully_resident(hf_weights_files, strict=True)
            )
            cooperative_context = prepare_cooperative_staging(
                local_eligible,
                local_resident=local_eligible and local_resident,
            )
            if cooperative_context.resident:
                # Fully page-cache resident: skip the cooperative group AND the
                # pinned-staging wrapper, loading per rank through the
                # multithread iterator exactly like the pre-staging loader (the
                # executor restores OMP threads so any fp32->bf16 cast the
                # consumer still does is parallel). Nothing is left for
                # cooperation to win once the pages are warm.
                use_pinned_staging = False
            elif cooperative_context.comm is None and use_pinned_staging:
                cooperative_context = local_cooperative_context()
        elif use_pinned_staging:
            # Rank-local source, single-rank load, or an excluded destination:
            # staging must not resolve the TP group, because no peer gets here.
            cooperative_context = local_cooperative_context()
        cooperation_enabled = cooperative_context is not None and cooperative_context.comm is not None
        if cooperation_enabled and getattr(self.od_config, "enable_multithread_weight_load", False):
            logger.info("Cooperative TP staging active; multi-thread weight loading is bypassed for this component.")
        use_multithread = (
            use_safetensors
            and source.weight_name_patterns is None
            and self.od_config.enable_multithread_weight_load
            and self.load_config.safetensors_load_strategy != "torchao"
            and not cooperation_enabled
        )
        if use_multithread:
            num_threads = self.od_config.num_weight_load_threads
            # Concurrent opens cannot yield per file; stop those shards first.
            sorted_hf_weights_files = sorted(hf_weights_files, key=_natural_sort_key)
            for path in sorted_hf_weights_files:
                self._yield_prewarm_file(path)

            def _multithread_iter():
                # Concurrent opens cannot yield per file; pause remaining
                # copies only if these shards still need the disk.
                paused_here = not checkpoint_fully_resident(sorted_hf_weights_files)
                if paused_here:
                    self._pause_prewarm_copy()
                try:
                    yield from multi_thread_safetensors_weights_iterator(
                        sorted_hf_weights_files,
                        self.load_config.use_tqdm_on_load,
                        max_workers=num_threads,
                    )
                finally:
                    if paused_here:
                        self._resume_prewarm_copy()

            weights_iterator = _multithread_iter()
        elif not use_safetensors:
            # PyTorch pickles (.bin/.pt/.pth); torchao-serialized checkpoints take this path too.
            sorted_hf_weights_files = sorted(hf_weights_files, key=_natural_sort_key)
            weights_iterator = pt_weights_iterator(
                sorted_hf_weights_files,
                self.load_config.use_tqdm_on_load,
                self.load_config.pt_load_map_location,
            )
        elif use_safetensors and source.weight_name_patterns is not None:
            if self.load_config.safetensors_load_strategy == "torchao":
                raise ValueError("Tensor-name filtered loading does not support safetensors_load_strategy='torchao'.")

            from safetensors import safe_open

            patterns = source.weight_name_patterns

            def filtered_safetensors_iterator():
                for filename in sorted(hf_weights_files, key=_natural_sort_key):
                    with safe_open(filename, framework="pt") as handle:
                        for name in handle.keys():  # noqa: SIM118
                            if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
                                yield name, handle.get_tensor(name)

            weights_iterator = filtered_safetensors_iterator()
        else:
            if tp_cooperative:
                # Glob order is not contractual; the cooperative plan needs
                # an identical file order on every rank.
                hf_weights_files = sorted(hf_weights_files, key=_natural_sort_key)
            weights_iterator = self._iter_safetensors(
                hf_weights_files,
                use_tqdm=self.load_config.use_tqdm_on_load,
                strategy=self.load_config.safetensors_load_strategy,
            )

        if self.counter_before_loading_weights == 0.0:
            self.counter_before_loading_weights = time.perf_counter()
        # Apply the prefix.
        prefixed_weights_iterator = ((source.prefix + name, tensor) for (name, tensor) in weights_iterator)
        if model is not None:
            checkpoint_adapter = self._get_checkpoint_adapter(model, source, use_safetensors)
            if checkpoint_adapter is not None:
                if getattr(self.od_config, "lora_application", "runtime") == "startup-merge":
                    raise ValueError("startup-merge requires original floating checkpoints without quantized adapters")
                prefixed_weights_iterator = checkpoint_adapter.adapt(prefixed_weights_iterator)

        # Stage the final tensors (post-adapter) through pooled pinned memory so the
        # consumer's H2D copies take the DMA fast path. Staging must sit after any
        # checkpoint adapter: adapters may hold tensors across iterations (e.g.
        # deferred dequantization), which would violate the recycling contract.
        # Non-quantized HSDP builds the model on CPU (hsdp_defer_to_cpu) and
        # loads weights there: no H2D copy exists for pinned DMA to speed up,
        # so staging would be pure overhead. Runtime eligibility still travels
        # into the cooperative vote so every TP rank reaches the same decision.
        if use_pinned_staging:
            # Destination dtypes so mismatched checkpoints (fp32 ckpt -> bf16
            # params) are cast while staging: a dtype-converting H2D copy_
            # falls off the pinned fast path, so without the fused cast staging
            # gains nothing for such checkpoints. Exact param-name matches win
            # (protecting intentionally-fp32 params); names the map misses
            # (renamed/fused weights, q/k/v -> qkv) are cast to default_dtype.
            target_dtypes = None
            default_dtype = None
            if model is not None and local_eligible:
                target_dtypes = {n: p.dtype for n, p in model.named_parameters()}
                target_dtypes.update({n: b.dtype for n, b in model.named_buffers()})
                # The blanket fallback is unsafe for quantized sources: their
                # fp32 scale tensors travel under pre-fusion checkpoint names
                # (q_proj.weight_scale -> qkv_proj.weight_scale only inside
                # load_weights), so the map misses them and a default cast
                # would corrupt dequantization. Quantized sources cast only on
                # exact matches; everything else passes through unchanged.
                if self._get_source_quant_config(source) is None:
                    default_dtype = getattr(self.od_config, "dtype", None)
            # Under TP the iterator splits staging across the group and
            # broadcasts GPU buckets (each rank stages ~1/N); single-GPU and
            # non-distributed runs degrade to plain per-rank pinned staging.
            prefixed_weights_iterator = cooperative_staging_weights_iterator(
                prefixed_weights_iterator,
                target_dtypes=target_dtypes,
                default_dtype=default_dtype,
                local_eligible=local_eligible,
                context=cooperative_context,
            )
        return prefixed_weights_iterator

    def _get_source_quant_config(self, source: "ComponentSource") -> object | None:
        quant_config = self.quant_config
        resolve = getattr(quant_config, "resolve", None)
        if resolve is not None:
            return resolve(source.prefix.rstrip("."))
        return quant_config

    def _get_checkpoint_adapter(
        self,
        model: nn.Module,
        source: "ComponentSource",
        use_safetensors: bool,
    ):
        return get_checkpoint_adapter(
            model=model,
            source=source,
            quant_config=self._get_source_quant_config(source),
            use_safetensors=use_safetensors,
        )

    def get_all_weights(
        self,
        model: nn.Module,
        sources: Sequence["ComponentSource"] | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Yield every component's weights, establishing the source agreement first.

        This is the single funnel both ``load_weights`` and direct callers use, and
        its reachability is exactly the per-component vote's: a rank that iterates no
        source issues no collective either. Keeping the agreement here rather than in
        ``load_weights`` means no path can run the vote without having agreed, and no
        path owes an exchange it never reaches.
        """
        self._agree_tp_shared_sources(model)
        if sources is None:
            sources = self._get_weight_sources(model)
        for source in sources:
            yield from self._get_weights_iterator(source, model=model)

    @staticmethod
    def _stream_online_quant_weights_to_cpu(
        model: nn.Module,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Offload each online-quantized layer as soon as it is complete.

        Upstream vLLM's online layerwise loader materializes and quantizes a
        layer synchronously while consuming ``weights``.  Generator execution
        resumes after that weight has been consumed, which gives us a safe
        point to move completed layers to CPU before the next layer is loaded.
        This bounds accelerator residency during CPU-offloaded model startup
        instead of retaining the entire quantized model until loading ends.
        """
        from vllm.model_executor.model_loader.reload.layerwise import (
            get_layerwise_info,
        )

        pending = {
            module
            for module in model.modules()
            if getattr(getattr(module, "quant_method", None), "uses_meta_device", False)
            and get_layerwise_info(module).can_load()
        }
        offloaded = 0

        def offload_completed() -> None:
            nonlocal offloaded
            for module in tuple(pending):
                if get_layerwise_info(module).can_load():
                    continue
                module.to("cpu")
                pending.remove(module)
                offloaded += 1

        for weight in weights:
            # This runs after the consumer has handled the previous yield.
            offload_completed()
            yield weight
        offload_completed()

        # Quantization workspaces and the old accelerator-side parameter
        # storages are now reusable cache blocks.  Release them before the
        # remaining (unquantized) model tensors are copied to CPU; otherwise
        # the cached quantization footprint and final offload overlap in the
        # process-level startup peak.
        if offloaded:
            torch.accelerator.empty_cache()

        logger.info(
            "Stream-offloaded %d online-quantized layers to CPU during weight loading",
            offloaded,
        )

    @staticmethod
    def _finalize_online_quant_weights_to_cpu(model: nn.Module) -> None:
        """Bound deferred quantization after the weight consumer has returned."""
        from vllm.model_executor.model_loader.reload.layerwise import (
            finalize_layerwise_processing,
            get_layerwise_info,
        )

        # A consumer may buffer the iterator before assigning weights. Do not
        # finalize at generator exhaustion: the last buffered tensors may not
        # have reached their layers yet.
        for module in model.modules():
            if not getattr(getattr(module, "quant_method", None), "uses_meta_device", False):
                continue
            if get_layerwise_info(module).can_load():
                # Padded linears cannot finish during checkpoint consumption.
                # Finalizing the whole model would accumulate them on device.
                finalize_layerwise_processing(module, model_config=None)
            # Also catch the final layer if the consumer processed it after
            # the streaming generator's last offload_completed() call.
            module.to("cpu")

    def _get_weight_sources(self, model: nn.Module) -> tuple["ComponentSource", ...]:
        return tuple(
            cast(
                Iterable[DiffusersPipelineLoader.ComponentSource],
                getattr(model, "weights_sources", ()),
            )
        )

    def _staging_config_ok(self) -> bool:
        """Whether this configuration may ever use pinned/cooperative staging.

        Config-derived only, so it is safe to gate a collective on: a checkpoint's
        on-disk format, CUDA visibility, pinned availability and page-cache state
        are per-rank facts and must travel inside the vote instead.
        """
        return (
            self.load_config.safetensors_load_strategy != "torchao"
            and not getattr(self.od_config, "enable_cpu_offload", False)
            and not getattr(self.od_config, "enable_layerwise_offload", False)
            and not getattr(self.od_config, "enable_distributed_layerwise_offload", False)
            and not (self.parallel_config.use_hsdp and self.quant_config is None)
        )

    def _agree_tp_shared_sources(self, model: nn.Module) -> None:
        """Learn once, from every TP rank, which weight sources all of them iterate.

        Staging collectives are issued per component, so the *set* of components has
        to match across ranks. That set is model code (``weights_sources``) and
        MiniMax-H3 already appends one conditionally (``rank < text_encoder_tp_size``),
        which stranded the group for 600 s before ``ComponentSource.tp_shared``
        existed. A per-model annotation is easy to forget, so this exchanges the
        lists once per load and lets the ranks define the shared set themselves: a
        divergence degrades to per-rank loading for the odd source instead of a
        hang, and the log names the disagreement.

        Called from ``get_all_weights``, whose reachability matches the per-component
        vote: a rank that iterates no component issues no collective, so it owes no
        agreement either. Skipped for a rank-local load (its peers are already inside
        another collective), for a consumer-only shared-backbone load, and for
        configurations where staging is impossible. Any failure leaves the answer
        ``None``, which keeps the static ``tp_shared`` hint in charge.
        """
        if getattr(self, "_tp_shared_probed", False):
            return
        self._tp_shared_probed = True
        self._tp_shared_prefixes = None
        if getattr(self, "_rank_local_weight_load", False):
            return
        try:
            if not self._staging_config_ok():
                return
        except (AttributeError, TypeError, ValueError):
            return
        local: list[str] | None
        try:
            local = [source.prefix for source in self._get_weight_sources(model)]
        except (AttributeError, TypeError, ValueError):
            # Still join the exchange: a rank that skipped it would strand peers.
            local = None
        try:
            if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
                return
            from vllm.distributed.parallel_state import get_tp_group

            group = get_tp_group()
            cpu_group = getattr(group, "cpu_group", None)
            world = int(getattr(group, "world_size", 1))
            if world <= 1 or cpu_group is None:
                return
            gathered: list[list[str] | None] = [None] * world
            torch.distributed.all_gather_object(gathered, local, group=cpu_group)
        except (ImportError, AttributeError, AssertionError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning(
                "Cooperative staging: could not exchange TP weight-source lists (%s); "
                "keeping the per-model tp_shared hints.",
                exc,
            )
            return
        if any(item is None for item in gathered):
            logger.warning(
                "Cooperative staging: a TP rank could not report its weight sources; "
                "keeping the per-model tp_shared hints."
            )
            return
        if all(item == local for item in gathered):
            self._tp_shared_prefixes = set(local or ())
            return
        shared = set(local or ())
        for item in gathered:
            shared &= set(item or ())
        # A duplicate prefix (several sources with ``prefix=""``) cannot be matched
        # by name alone; cooperating on it could give two ranks different counts.
        if any(len(item or ()) != len(set(item or ())) for item in gathered):
            logger.warning(
                "Cooperative staging: TP ranks disagree on their weight sources and the "
                "lists contain duplicate prefixes %s; loading every component per rank.",
                " vs ".join(str(list(item)) for item in gathered),
            )
            self._tp_shared_prefixes = set()
            return
        # The protocol also needs the same *order*, so keep only the prefixes that
        # sit at the same position in every rank's filtered list.
        filtered = [tuple(prefix for prefix in (item or ()) if prefix in shared) for item in gathered]
        aligned = {
            filtered[0][index]
            for index in range(min(len(order) for order in filtered))
            if all(order[index] == filtered[0][index] for order in filtered)
        }
        logger.warning(
            "Cooperative staging: TP ranks disagree on their weight sources (%s); "
            "cooperating only for %s and loading the rest per rank.",
            ", ".join(f"rank{index}={list(item or ())}" for index, item in enumerate(gathered)),
            sorted(aligned),
        )
        self._tp_shared_prefixes = aligned

    def _get_expected_parameter_names(self, model: nn.Module) -> set[str]:
        """Return parameter names that should be covered by strict load checks.

        A parameter with an initialized checkpoint default can explicitly set
        ``is_checkpoint_optional``. It is still loaded when present on disk.
        """
        all_parameter_names = {
            name for name, param in model.named_parameters() if not getattr(param, "is_checkpoint_optional", False)
        }
        sources = self._get_weight_sources(model)

        # Keep strict behavior if no source metadata exists.
        if not sources:
            return all_parameter_names

        # Empty prefix means "root" source, i.e. entire model should be covered.
        if any(source.prefix == "" for source in sources):
            return all_parameter_names

        source_prefixes = tuple(source.prefix for source in sources if source.prefix)
        if not source_prefixes:
            return all_parameter_names
        return {name for name in all_parameter_names if name.startswith(source_prefixes)}

    def _maybe_fuse_distilled_lora(self, model: nn.Module) -> None:
        """Fuse distilled LoRA weights into the model before sharding or quantization."""
        lora_backend = self.od_config.lora_backend
        if lora_backend != LoRABackend.DISTILL and lora_backend != "distill":
            return

        if getattr(model, "lora_is_fused", False):
            return

        lora_path = self.od_config.lora_path
        if not lora_path:
            return

        if isinstance(lora_path, list) and len(lora_path) == 1:
            lora_path = lora_path[0]

        if hasattr(model, "load_lora_weights"):
            lora_scale = self.od_config.lora_scale
            if any(scale > 1.0 for scale in (lora_scale if isinstance(lora_scale, list) else [lora_scale])):
                logger.warning("lora_scale > 1.0 may not take any effect when using distilled LoRA backend.")
            logger.info("Fusing distilled LoRA weights from %s into %s", lora_path, model.__class__.__name__)
            model.load_lora_weights(lora_path)
            setattr(model, "lora_is_fused", True)
        else:
            logger.warning("Pipeline %s does not support loading distilled LoRA weights.", model.__class__.__name__)

    def _broadcast_model_weights(
        self,
        model: nn.Module,
        target_device: torch.device,
        src_rank: int = 0,
        bucket_cap_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        """Broadcast model parameters and buffers from src_rank to all other ranks using coalesced bucketing."""
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() <= 1:
            return

        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        backend = torch.distributed.get_backend()
        is_cpu_backend = backend == "gloo"

        logger.info(
            "Worker %d: %s full model weights via %s across %d ranks",
            rank,
            "Broadcasting" if rank == src_rank else "Receiving",
            backend,
            world_size,
        )
        t0 = time.perf_counter()

        all_tensors = [p.data for _, p in model.named_parameters() if p.numel() > 0] + [
            b.data for _, b in model.named_buffers() if b.numel() > 0
        ]
        if not all_tensors:
            return

        count = len(all_tensors)
        total_bytes = sum(t.numel() * t.element_size() for t in all_tensors)

        # Group tensors into buckets by dtype and maximum byte size
        buckets: list[list[torch.Tensor]] = []
        curr_bucket: list[torch.Tensor] = []
        curr_bytes = 0

        for tensor in all_tensors:
            t_bytes = tensor.numel() * tensor.element_size()
            if curr_bucket and (curr_bucket[0].dtype != tensor.dtype or curr_bytes + t_bytes > bucket_cap_bytes):
                buckets.append(curr_bucket)
                curr_bucket = []
                curr_bytes = 0
            curr_bucket.append(tensor)
            curr_bytes += t_bytes

        if curr_bucket:
            buckets.append(curr_bucket)

        for bucket in buckets:
            tot_numel = sum(t.numel() for t in bucket)
            dtype = bucket[0].dtype

            if is_cpu_backend:
                if rank == src_rank:
                    flat_cpu = torch.cat([t.detach().to("cpu").reshape(-1) for t in bucket])
                else:
                    flat_cpu = torch.empty(tot_numel, dtype=dtype)
                torch.distributed.broadcast(flat_cpu, src=src_rank)
                if rank != src_rank:
                    offset = 0
                    for t in bucket:
                        n = t.numel()
                        t.copy_(flat_cpu[offset : offset + n].view_as(t))
                        offset += n
                del flat_cpu
            else:
                if rank == src_rank:
                    flat_cpu = torch.cat([t.detach().to("cpu").reshape(-1) for t in bucket])
                    dev_flat = flat_cpu.to(target_device, non_blocking=False)
                    del flat_cpu
                    torch.distributed.broadcast(dev_flat, src=src_rank)
                    del dev_flat
                else:
                    dev_flat = torch.empty(tot_numel, dtype=dtype, device=target_device)
                    torch.distributed.broadcast(dev_flat, src=src_rank)
                    flat_cpu = dev_flat.to("cpu", non_blocking=False)
                    del dev_flat
                    offset = 0
                    for t in bucket:
                        n = t.numel()
                        t.copy_(flat_cpu[offset : offset + n].view_as(t), non_blocking=False)
                        offset += n
                    del flat_cpu

        if not is_cpu_backend and target_device.type != "cpu":
            from vllm_omni.platforms import current_omni_platform

            current_omni_platform.synchronize()
        torch.distributed.barrier()

        elapsed = time.perf_counter() - t0
        gb = total_bytes / 1e9
        logger.info(
            "Worker %d: Shared weight broadcast complete (%d tensors, %d buckets, %.2f GB) in %.2fs (%.2f GB/s)",
            rank,
            count,
            len(buckets),
            gb,
            elapsed,
            gb / max(elapsed, 1e-6),
        )

    def load_model(
        self,
        load_device: str,
        load_format: str | None = "default",
        custom_pipeline_name: str | type[nn.Module] | None = None,
        device: torch.device | None = None,
        weight_sharing_backend: "WeightSharingBackend | None" = None,
    ) -> nn.Module:
        """Load a model, using the runner-owned backend when weight sharing is enabled.

        The caller retains the backend and session identity across load failures;
        a failed shared load must not be replayed with a replacement backend.
        The runner validates the load format before requesting shared loading.
        """
        self.host_weight_plan = None
        self._hwr_state = None
        # A fresh load starts with no agreed source set; the previous model's
        # answer must not leak into this one.
        self._tp_shared_prefixes = None
        self._tp_shared_probed = False
        self._last_load_request = {
            "load_device": load_device,
            "load_format": load_format,
            "custom_pipeline_name": custom_pipeline_name,
            "device": device,
        }
        if load_format is None:
            load_format = "default"
        # Executors without a parent startup handoff prewarm the exact
        # checkpoint while the pipeline is built. Demand loading owns the same
        # revision/cache, and finally cancels speculative I/O on every exit.
        model_ref = getattr(self.od_config, "model", None)
        prewarm_enabled = bool(getattr(self.od_config, "enable_weights_prewarm", False))
        self._weights_prewarm_handle = (
            start_weights_prewarm(
                str(model_ref),
                revision=getattr(self.od_config, "revision", None),
                cache_dir=self.load_config.download_dir,
            )
            if model_ref and prewarm_enabled
            else None
        )
        try:
            return self._load_model(
                load_device,
                load_format,
                custom_pipeline_name,
                device,
                weight_sharing_backend=weight_sharing_backend,
            )
        finally:
            self._stop_weights_prewarm()

    def _load_model(
        self,
        load_device: str,
        load_format: str,
        custom_pipeline_name: str | type[nn.Module] | None,
        device: torch.device | None,
        weight_sharing_backend: "WeightSharingBackend | None" = None,
    ) -> nn.Module:
        # CPU offload + quantization: for offline-quantized models (e.g., AutoRound MXFP8),
        # weights are already quantized in the checkpoint — load directly on CPU.
        # For online quantization, load on device so quantization can run on accelerator,
        # then move back to CPU afterward.
        offload_after_quant = False
        post_load_device = None
        if load_device == "cpu" and self.quant_config is not None and device is not None:
            quant_cfg = self.quant_config
            if _is_offline_quantized_checkpoint(quant_cfg):
                # Marlin repacking requires CUDA even when the checkpoint lives on CPU.
                if _is_serialized_fp8_or_nvfp4(quant_cfg):
                    post_load_device = device
                logger.info("Offline-quantized model with CPU offload, loading weights directly on CPU")
            else:
                pipeline_cls = None
                if load_format == "default":
                    pipeline_cls = DiffusionModelRegistry._try_load_model_cls(
                        getattr(self.od_config, "model_class_name", None)
                    )
                supports_cpu_load = getattr(pipeline_cls, "supports_cpu_load_with_online_quantization", None)
                if supports_cpu_load is not None and supports_cpu_load(quant_cfg, device):
                    logger.info("Pipeline handles online quantization during CPU weight loading")
                else:
                    load_device = device.type
                    offload_after_quant = True
                    logger.info(
                        "Online quantization with CPU offload, using %s for weight loading (will offload back to CPU)",
                        load_device,
                    )

        target_device = torch.device(load_device)
        shared_group = self._get_shared_weight_group()
        if shared_group is not None:
            if weight_sharing_backend is None:
                raise ValueError("shared-backbone loading requires a runner-owned weight-sharing backend")
            return self._load_model_with_shared_backbone(
                shared_group, custom_pipeline_name, target_device, weight_sharing_backend
            )
        skipped_pipeline_load = False
        timing_labels = {"device": target_device.type, "load_format": load_format}
        with set_default_torch_dtype(self.od_config.dtype):
            if self.parallel_config.use_hsdp:
                with startup_span(logger, "model.hsdp_load", **timing_labels):
                    model = self._load_model_with_hsdp(
                        target_device=device,
                        load_format=load_format,
                        custom_pipeline_name=custom_pipeline_name,
                        offload_after_quant=offload_after_quant,
                    )
            else:
                # The model is headed back to host memory right after online
                # quantization, so over-wide NPU-unquantizable fallback weights
                # load straight into host memory instead of round-tripping
                # through the accelerator (~24 GiB startup peak on MiniMax H3).
                from vllm_omni.quantization.int8_config import load_unquantizable_fallback_on_cpu

                fallback_ctx = load_unquantizable_fallback_on_cpu() if offload_after_quant else contextlib.nullcontext()
                with fallback_ctx, startup_span(logger, "model.pipeline_construct", **timing_labels):
                    model = self._init_from_load_format(load_format, target_device, custom_pipeline_name, is_hsdp=False)

                resolved_offload = resolve_offload(self.od_config)
                startup_merge = getattr(self.od_config, "lora_application", "runtime") == "startup-merge"
                distributed_offload = resolved_offload.strategy in (
                    OffloadStrategy.DISTRIBUTED_LAYER_WISE,
                    OffloadStrategy.SUBMODULE,
                )
                dit_distributed_offload = distributed_offload and resolved_offload.offloads(DIT_COMPONENT)
                dit_uses_allgather = dit_distributed_offload and resolved_offload.uses_allgather(DIT_COMPONENT)
                tensor_parallel_size = int(self.parallel_config.tensor_parallel_size)
                use_hsdp = bool(self.parallel_config.use_hsdp)
                data_parallel_size = int(cast(int, self.parallel_config.data_parallel_size))
                sequence_parallel_size = int(cast(int, self.parallel_config.sequence_parallel_size))
                dlo_group_size = data_parallel_size if data_parallel_size > 1 else sequence_parallel_size
                modules = ModuleDiscovery.discover(model)
                plan = get_offload_plan(model)
                selected_encoders = [
                    encoder
                    for name, encoder in zip(modules.encoder_names, modules.encoders)
                    if resolved_offload.offloads(TEXT_ENCODER_COMPONENT)
                    and encoder_component_type(name, plan) == TEXT_ENCODER_COMPONENT
                ]
                allgather_modules: list[nn.Module] = []
                if dlo_group_size > 1:
                    if dit_uses_allgather:
                        allgather_modules.extend(modules.dits)
                    if (
                        distributed_offload
                        and resolved_offload.offloads(TEXT_ENCODER_COMPONENT)
                        and resolved_offload.uses_allgather(TEXT_ENCODER_COMPONENT)
                    ):
                        allgather_modules.extend(selected_encoders)
                allgather_online_quant = any(self._has_online_quant(module) for module in allgather_modules)
                if allgather_online_quant:
                    unsupported_methods = {
                        method
                        for module in allgather_modules
                        for method in self._unsupported_dlo_allgather_online_quant_methods(module)
                    }
                    if unsupported_methods:
                        raise ValueError(
                            "DLO+AllGather supports online quantization only for "
                            "per-tensor FP8, INT8, MXFP8, MXFP4, and opt-in plain-byte MX linears "
                            "(host-loaded unquantized fallback layers are also allowed); "
                            f"unsupported online methods: {', '.join(sorted(unsupported_methods))}. "
                            "Use rank-local transfer for the affected component or "
                            "disable online quantization."
                        )
                    logger.info(
                        "Validated online methods (per-tensor FP8, INT8, MXFP8, MXFP4, opt-in plain-byte MX) "
                        "for every component using DLO+AllGather"
                    )

                plan_result = None
                # A DiT that resolves to PINNED (declared explicitly, or a
                # reserved DISK declaration the resolver degrades) must keep the
                # ordinary loader and its pinned staging. Planning it from the
                # checkpoint would skip ordinary materialization while the
                # backend's per-component eligibility keeps it out of mmap
                # realization, leaving meta parameters behind.
                dit_mmap_modules = _dit_modules_for_mmap_plan(
                    modules, plan, selected=resolved_offload.offloads(DIT_COMPONENT)
                )
                weight_sources = self._get_weight_sources(model)
                hwr_state = None
                if not self._force_canonical_load:
                    try:
                        hwr_state = self._resolve_hwr(
                            model,
                            modules,
                            dist_offload=dit_distributed_offload,
                            use_allgather=dit_uses_allgather,
                            load_format=load_format,
                            sources=weight_sources,
                        )
                    except _HWRCommitError:
                        from vllm_omni.host_weight_runtime import RuntimeMode

                        mode = RuntimeMode(self.od_config.host_weight_runtime_mode)
                        if mode is not RuntimeMode.PREFERRED:
                            raise
                        logger.warning(
                            "HWR restore commit failed; discarding the model and retrying a fresh canonical load",
                            exc_info=True,
                        )
                        del model
                        return self.load_fresh_canonical_model()
                self._hwr_state = hwr_state
                hwr_active = hwr_state is not None
                if hwr_active and hwr_state is not None:
                    self.host_weight_plan = cast(HostWeightPlan | None, hwr_state.get("plan"))
                plan_result = None
                encoder_mmap_modules: tuple[tuple[str, nn.Module], ...] = ()
                quantized_encoders: list[str] = []
                if (
                    distributed_offload
                    and not hwr_active
                    and not self._force_canonical_load
                    and not (plan and plan.independently_managed_submodules)
                    and not startup_merge
                    and not any(source.weight_iterator_factory is not None for source in weight_sources)
                ):
                    lora_backend = self.od_config.lora_backend
                    has_distilled_lora = lora_backend in (LoRABackend.DISTILL, "distill") and bool(
                        self.od_config.lora_path
                    )
                    encoder_uses_allgather = (
                        resolved_offload.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE
                        and resolved_offload.uses_allgather(TEXT_ENCODER_COMPONENT)
                    )
                    encoder_mmap_modules = self._mmap_encoder_modules(
                        modules,
                        plan,
                        selected=resolved_offload.offloads(TEXT_ENCODER_COMPONENT),
                        use_hsdp=use_hsdp,
                        dp_size=_encoder_transport_group_size(
                            data_parallel_size=data_parallel_size,
                            sequence_parallel_size=sequence_parallel_size,
                            uses_allgather=encoder_uses_allgather,
                        ),
                        uses_allgather=encoder_uses_allgather,
                        dit_mmap_ready=not dit_uses_allgather or dlo_group_size <= 1,
                    )
                    quantized_encoders = [
                        name for name, module in encoder_mmap_modules if self._has_online_quant(module)
                    ]
                    if quantized_encoders:
                        logger.info(
                            "Keeping online-quantized encoder(s) %s on the ordinary loader; "
                            "the checkpoint-mmap path skips quantization finalization",
                            quantized_encoders,
                        )
                        encoder_mmap_modules = tuple(
                            (name, module) for name, module in encoder_mmap_modules if name not in quantized_encoders
                        )
                    if dit_mmap_modules or encoder_mmap_modules:
                        plan_result = build_checkpoint_mmap_plan(
                            model,
                            dit_modules=dit_mmap_modules,
                            sources=weight_sources,
                            model_path=str(self.od_config.model) or None,
                            tensor_parallel_size=tensor_parallel_size,
                            use_hsdp=use_hsdp,
                            online_quantization=any(self._has_online_quant(module) for _, module in dit_mmap_modules),
                            has_distilled_lora=has_distilled_lora,
                            encoder_modules=encoder_mmap_modules,
                        )
                        self.host_weight_plan = plan_result.plan

                host_weight_plan = self.host_weight_plan

                if host_weight_plan is not None:
                    stranded = _meta_components_outside_plan(
                        host_weight_plan, (*dit_mmap_modules, *encoder_mmap_modules)
                    )
                    if stranded:
                        raise RuntimeError(
                            "DLO checkpoint-mmap planning left meta tensors in component(s) "
                            f"{stranded} whose weight sources are outside the host-weight plan; "
                            "the ordinary loader cannot materialize meta parameters "
                            "(planning reason: "
                            f"{getattr(plan_result, 'fallback_reason', None) or 'component preflight failed'})"
                        )
                    logger.info(
                        "DLO host-weight plan active (%s, %s): skipping ordinary materialization for %s",
                        _host_weight_plan_transfer(dit_uses_allgather, dlo_group_size),
                        host_weight_plan.backing_kind,
                        sorted(host_weight_plan.planned_source_prefixes) or "legacy DiT sources",
                    )
                    if host_weight_plan.backing_kind != "host_weight_runtime":
                        for prefix in sorted(host_weight_plan.planned_source_prefixes):
                            for name, b in host_weight_plan.bindings.items():
                                path = getattr(b, "file_path", None) or (getattr(b, "file_paths", ()) or (None,))[0]
                                if name.startswith(prefix) and path:
                                    self._notify_weight_source_resolved(model, prefix, str(Path(path).parent), None)
                                    break
                    ordinary_sources = tuple(
                        source
                        for source in weight_sources
                        if source.prefix not in host_weight_plan.planned_source_prefixes
                    )
                    if ordinary_sources:
                        logger.info(
                            "Loading %d component weight source(s) outside the DLO host-weight plan",
                            len(ordinary_sources),
                        )
                        self.load_weights(
                            model,
                            sources=ordinary_sources,
                            planned_weights=host_weight_plan.bindings,
                        )
                        ordinary_roots = [
                            name
                            for name in dict.fromkeys(source.prefix.rstrip(".") for source in ordinary_sources)
                            if getattr(model, name, None) is not None
                        ]
                        if ordinary_roots:
                            self._process_weights_after_loading(
                                model,
                                post_load_device or target_device,
                                only_modules=frozenset(ordinary_roots),
                            )
                    else:
                        skipped_pipeline_load = True
                else:
                    if distributed_offload and plan_result is not None:
                        logger.info(
                            "DLO direct checkpoint mmap unavailable; using ordinary loader: %s",
                            plan_result.fallback_reason,
                        )
                        meta_tensors = [name for name, parameter in model.named_parameters() if parameter.is_meta]
                        if meta_tensors and not has_online_quantization(model):
                            raise RuntimeError(
                                "DLO checkpoint-mmap planning failed after the model was built on meta, "
                                "so the ordinary loader cannot materialize it "
                                f"({plan_result.fallback_reason}); first meta tensors: {meta_tensors[:5]}"
                            )
                    with startup_span(logger, "model.weights_apply", **timing_labels):
                        if dit_distributed_offload and startup_merge:
                            logger.info("DLO startup LoRA uses the ordinary loader to fuse weights before offload")
                        logger.debug("Loading weights on %s ...", load_device)
                        if offload_after_quant:
                            marked = self._request_offload_after_quant(model)
                            if marked:
                                logger.info(
                                    "Online quantization will return each of %d layers to CPU as it is quantized",
                                    marked,
                                )
                        if load_format == "diffusers":
                            # from_pretrained bypasses _get_weights_iterator.
                            # Only a live prewarm reader needs the directory
                            # walk and residency probe; otherwise both are
                            # wasted mincore work on the default (prewarm off)
                            # path.
                            local_reader = getattr(self, "_weights_prewarm_handle", None)
                            if local_reader is not None or parent_prewarm_is_active():
                                model_ref = getattr(self.od_config, "model", None)
                                adapter_files: list[str] = []
                                if model_ref and os.path.isdir(str(model_ref)):
                                    for root, _, names in os.walk(str(model_ref)):
                                        for name in names:
                                            if name.endswith(".safetensors"):
                                                adapter_files.append(os.path.join(root, name))
                                    for adapter_path in adapter_files:
                                        self._yield_prewarm_file(adapter_path)
                                    if not checkpoint_fully_resident(adapter_files):
                                        self._pause_prewarm_copy()
                                else:
                                    self._stop_weights_prewarm()
                            cast(DiffusersAdapterPipeline, model).load_weights()
                        else:
                            if offload_after_quant:
                                self.load_weights(model, stream_online_quant_to_cpu=True)
                            else:
                                self.load_weights(model)
                    self._maybe_fuse_distilled_lora(model)
                    with startup_span(logger, "model.post_load_processing", **timing_labels):
                        self._process_weights_after_loading(model, post_load_device or target_device)

                # A warm final-layout hit has already completed all
                # byte-changing work through the restorer.  Shared runtime
                # finalization happens once at the end for both cold and warm
                # paths; the warm path never re-enters the ordinary
                # materialization/finalization pipeline.

            if offload_after_quant:
                with startup_span(logger, "model.quantization_offload", **timing_labels):
                    model.to("cpu")
                logger.info("Quantization complete, offloaded model back to CPU")

        try:
            if skipped_pipeline_load:
                post_load = getattr(model, "post_load_weights", None)
                if callable(post_load):
                    post_load()
            self._apply_skip_softmax_calibration(model)
            model = model.eval()
            if self._hwr_state is not None:
                warm_snapshot = self._hwr_state.get("warm_snapshot")
                if warm_snapshot is not None:
                    self._assert_final_layout_tensors_unchanged(model, cast(dict[str, tuple[int, str]], warm_snapshot))
                self._publish_hwr_after_load(model, ModuleDiscovery.discover(model), self._hwr_state)
        except Exception:
            hwr_plan = self._hwr_state.get("plan") if self._hwr_state is not None else None
            if isinstance(hwr_plan, HostWeightPlan):
                carrier = hwr_plan.lease_carrier
                if carrier is not None:
                    carrier.close()
                from vllm_omni.host_weight_runtime import RuntimeMode

                mode = RuntimeMode(self.od_config.host_weight_runtime_mode)
                if mode is RuntimeMode.PREFERRED:
                    logger.warning(
                        "HWR warm finalization failed; discarding the model and retrying a fresh canonical load",
                        exc_info=True,
                    )
                    del model
                    return self.load_fresh_canonical_model()
            raise
        self._validate_attention_schedule_candidates(model)
        self._log_w4a8_fallback_load_summaries(model)
        self._attach_offload_startup_state(model)
        return model

    @staticmethod
    def _log_w4a8_fallback_load_summaries(model: nn.Module) -> None:
        """Ask discovered DiTs to report W4A8 state at the common load exit.

        Each DiT derives readiness from its processed layers, so a deferred
        weight plan cannot be mistaken for the ordinary or HSDP load path.
        """
        components = ModuleDiscovery.discover(model)
        for component_name, dit in zip(components.dit_names, components.dits):
            candidate = getattr(dit, "_log_w4a8_fallback_load_summary", None)
            if callable(candidate):
                reporter = cast(Callable[[str], None], candidate)
                reporter(component_name)

    @staticmethod
    def _request_offload_after_quant(model: nn.Module) -> int:
        """Ask online-quant layers to return to host memory once quantized.

        The weights only visit the accelerator so the quant kernels can run on
        them; ``load_model`` sends the model back to the host afterwards either
        way. Without this the whole transformer accumulates on device until that
        final move, which for MiniMax H3 is a ~43 GiB peak that no longer fits
        beside a resident TP-sharded text encoder — even though layer-wise
        offload means none of it is supposed to be resident at inference time.

        Only quant methods that advertise ``supports_offload_after_quant`` are
        asked, since the implementation has to know when a layer is finished.
        Deferring materialization to the ``meta`` device does not imply that.
        """
        marked = 0
        for module in model.modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is None or not getattr(quant_method, "supports_offload_after_quant", False):
                continue
            quant_method.enable_offload_after_quant()
            marked += 1
        return marked

    @staticmethod
    def _has_online_quant(model: nn.Module) -> bool:
        """Whether any layer uses an online-quant method that defers weight
        materialization onto the ``meta`` device (upstream vLLM
        ``uses_meta_device=True``, e.g. online FP8)."""
        return has_online_quantization(model)

    @staticmethod
    def _mmap_encoder_modules(
        modules: PipelineModules,
        plan: OffloadPlan | None,
        *,
        selected: bool,
        use_hsdp: bool,
        dp_size: int,
        uses_allgather: bool,
        dit_mmap_ready: bool = True,
    ) -> tuple[tuple[str, nn.Module], ...]:
        """Encoders whose declaration the loader can serve from checkpoint mmap.

        The same fail-closed rule the resolver applies decides eligibility here,
        so an encoder never joins the plan with a backing the backend will
        refuse to stream; every other encoder keeps the ordinary loader.

        The backend enables rank-local mmap from the DiT transport, and a
        multi-rank AllGather DiT group releases the mmap handles after loading.
        An encoder added to the plan in that topology would therefore skip its
        ordinary weight source without anyone realizing it from the plan, so
        ``dit_mmap_ready`` keeps the encoder on the ordinary loader instead.

        A rank that owns no encoder shard holds a weight-less stub. It has no
        weight source to plan from, and planning it would fail the whole plan,
        the DiT included, so the stub stays on the ordinary loader.
        """
        if plan is None or not selected or not dit_mmap_ready:
            return ()
        selected_encoders: list[tuple[str, nn.Module]] = []
        for name, encoder in zip(modules.encoder_names, modules.encoders):
            if getattr(encoder, "is_loaded", True) is False:
                continue
            if encoder_component_type(name, plan) != TEXT_ENCODER_COMPONENT:
                continue
            requested = plan.component_backing.get(name)
            if requested is None or requested is BackingKind.PINNED:
                continue
            unsupported = validate_disk_backing(
                backing=requested,
                one_shot=name in plan.one_shot_component_paths,
                use_hsdp=use_hsdp,
                dp_size=dp_size,
                uses_allgather=uses_allgather,
            )
            if unsupported is not None:
                continue
            selected_encoders.append((name, encoder))
        return tuple(selected_encoders)

    @staticmethod
    def _unsupported_dlo_allgather_online_quant_methods(model: nn.Module) -> tuple[str, ...]:
        """Return unsupported online-quant methods for DLO AllGather.

        Per-tensor online FP8, online INT8, online MXFP8, and the vLLM XPU
        MXFP4 online method are safe after the ordinary loader has finalized
        their weight and scale parameters.
        DLO shards those runtime tensors by dtype and reconstructs their
        recorded shapes and strides before the kernel consumes them. They all
        keep plain transportable 1-byte dtypes over ordinary strided views:

        - online INT8: int8 weight plus fp32 scale, either contiguous (NPU,
          pre-transposed (K, N)) or a transposed view (CUDA, stride (1, K));
        - online MXFP8: fp8 weight plus e8m0 block scale, either contiguous
          (NPU: (K, N) weight with (K_groups/2, N, 2) scale) or with the
          scale stored as a transposed view (vLLM kernel, .t() over a
          contiguous (K/32, N) buffer).
        - online MXFP4 (vLLM XPU kernel): packed float4_e2m1fn_x2 weight plus
          a uint8/e8m0 block scale, both one-byte transport dtypes.
        - H3 native MX: plain ND uint8 weight and E8M0 scale tensors.

        Both shape families are already covered by the physical-order packing
        that online FP8 requires. Other online methods may create different
        scale, packing, or aliasing layouts (e.g. dual-scale fp4 pairs,
        swizzled or NZ hardware formats) and remain fail-closed until
        validated.

        ``UnquantizedHostLinearMethod`` is also allowed: it backs layers too
        wide for npu_quant_matmul, loads their weights straight into host
        memory, and its runtime layout is a plain contiguous bf16 weight —
        identical to the ordinary unquantized path DLO already shards.
        """
        from vllm.model_executor.layers.quantization.online.fp8 import (
            Fp8PerTensorOnlineLinearMethod,
        )

        from vllm_omni.quantization.int8_config import (
            Int8OnlineLinearMethod,
            NPUInt8OnlineLinearMethod,
            UnquantizedHostLinearMethod,
        )

        try:
            from vllm_omni.quantization.mxfp8_config import (
                NPUMxfp8OnlineLinearMethod,
                VllmMxfp8OnlineLinearMethod,
            )

            mxfp8_online_methods: tuple[type, ...] = (
                NPUMxfp8OnlineLinearMethod,
                VllmMxfp8OnlineLinearMethod,
            )
        except ImportError:
            # MXFP8 requires a vLLM build with MXFP8 kernel support; treat it
            # as absent when the module cannot be imported.
            mxfp8_online_methods = ()

        try:
            from vllm_omni.quantization.mxfp4_config import (
                VllmMxfp4OnlineLinearMethod,
            )

            mxfp4_online_methods: tuple[type, ...] = (VllmMxfp4OnlineLinearMethod,)
        except ImportError:
            # MXFP4 requires a vLLM build with Mxfp4OnlineLinearMethod support.
            mxfp4_online_methods = ()

        allowed_online_methods: tuple[type, ...] = (
            Fp8PerTensorOnlineLinearMethod,
            Int8OnlineLinearMethod,
            NPUInt8OnlineLinearMethod,
            UnquantizedHostLinearMethod,
            *mxfp8_online_methods,
            *mxfp4_online_methods,
        )

        unsupported: set[str] = set()
        for module in model.modules():
            quant_method = getattr(module, "quant_method", None)
            if not getattr(quant_method, "uses_meta_device", False):
                continue
            if not isinstance(quant_method, allowed_online_methods) and (
                getattr(quant_method, "supports_dlo_allgather_plain_bytes", False) is not True
            ):
                unsupported.add(type(quant_method).__name__)
        return tuple(sorted(unsupported))

    def _apply_skip_softmax_calibration(self, model: nn.Module) -> None:
        cfg = self.od_config.diffusion_attention_config
        # A schedule profile can be the only spec carrying calibration, so discovery has to
        # look past the baseline config or that candidate would stay dense at runtime.
        schedule = self.od_config.diffusion_attention_schedule
        apply_skip_softmax_calibration(cfg, model, schedule=schedule)

    def _validate_attention_schedule_candidates(self, model: nn.Module) -> None:
        """Reject an incompatible prepared candidate before the model is served.

        The traversal resolves the same per-candidate calibration dict that stamping uses. It does
        not read stamped impl state. Without a schedule it walks nothing.
        """
        if self.od_config.diffusion_attention_schedule is None:
            return
        validated = validate_attention_schedule_candidates(model, self.od_config)
        logger.debug("Attention schedule: %d prepared candidate(s) passed startup checks.", validated)

    def _process_weights_after_loading(
        self,
        model: nn.Module,
        target_device: torch.device,
        *,
        preprocessed_module_names: frozenset[str] = frozenset(),
        only_modules: frozenset[str] = frozenset(),
        modules_to_process: Sequence[nn.Module] | None = None,
    ) -> None:
        """Process weights after loading for quantization methods.

        This handles vLLM's quantization methods that need to process weights
        after loading (e.g., FP8 online quantization from BF16/FP16 weights).
        Shared modules must pass the preprocessed-weight capability check before
        import; they initialize local kernels without transforming shared tensors.

        ``only_modules`` scopes the pass to the named component roots and
        everything under them. The plan-active load path must finalize a
        component it kept on the ordinary loader without touching the
        mmap-planned components: a model-wide pass would move those onto the
        target device, which defeats streaming (and raises on the file-backed
        meta reservations).

        ``modules_to_process`` scopes the pass to the given module objects
        (identity match); pre-sharded HSDP can use it to limit processing to
        the current load group.
        """
        if preprocessed_module_names:
            from vllm.model_executor.utils import weights_already_processed

        # Newer upstream vLLM online-quant methods (uses_meta_device=True) create
        # weights on the ``meta`` device and materialize them just-in-time as each
        # layer's weights finish loading (via the layerwise online-process loader).
        # Any "straggler" layers whose weights were not fully materialized during
        # load (padded / partially-loaded layers) remain on ``meta``. Upstream's
        # base_loader calls finalize_layerwise_processing() to materialize them;
        # the diffusion loader must mirror that, otherwise the module.to() below
        # raises "Cannot copy out of meta tensor; no data!". This whole meta-device
        # handling is gated on online quant actually being in use, so that the
        # proven code path for everything else (in particular FSDP/HSDP-sharded
        # params, whose per-parameter .data cannot be cross-device reassigned) is
        # left untouched. Import lazily so older vLLM (no meta-device quant) is
        # unaffected.
        has_online_quant = self._has_online_quant(model)
        if has_online_quant:
            from vllm.model_executor.model_loader.reload.layerwise import (
                finalize_layerwise_processing,
            )

            # model_config is only dereferenced by finalize for vLLM Attention /
            # MLAAttention layers; diffusion DiT models use their own attention and
            # have none, so passing None is safe here.
            finalize_layerwise_processing(model, model_config=None)

        selected_module_ids = None if modules_to_process is None else {id(module) for module in modules_to_process}
        for module_name, module in model.named_modules():
            if only_modules and not any(
                module_name == root or module_name.startswith(f"{root}.") for root in only_modules
            ):
                continue
            if selected_module_ids is not None and id(module) not in selected_module_ids:
                continue
            quant_method = getattr(module, "quant_method", None)
            if quant_method is None or not isinstance(quant_method, QuantizeMethodBase):
                continue

            if module_name in preprocessed_module_names:
                with weights_already_processed():
                    quant_method.process_weights_after_loading(module)
                continue

            # Layers finished during loading would only be staged onto the target
            # device for a process call that immediately returns. That round trip
            # is wasted work in general, and undoes the point of the offload for
            # layers that already went back to the host.
            if getattr(module, "_already_called_process_weights_after_loading", False):
                continue

            if has_online_quant:
                # Online quant may leave straggler params on the ``meta`` device.
                # Move only real (non-meta) params onto the target device for
                # processing and restore them afterward, mirroring upstream vLLM's
                # device_loading_context — a blanket module.to(target_device) would
                # raise NotImplementedError on meta params. Online quant initializes
                # on the accelerator, so params are normally already on the target
                # device and this loop is a no-op move; the point is to skip meta.
                original_devices: dict[str, torch.device] = {}
                for name, param in module.named_parameters():
                    if param.device.type != "meta" and param.device != target_device:
                        original_devices[name] = param.device
                        param.data = param.data.to(target_device)

                quant_method.process_weights_after_loading(module)

                # Restore pre-existing params to their original device; leave any
                # newly created (e.g. quantized) params on the target device.
                for name, param in module.named_parameters():
                    if name in original_devices:
                        param.data = param.data.to(original_devices[name])
            else:
                # No meta params possible here. Preserve the original FSDP/HSDP-aware
                # whole-module move (module.to()), which correctly handles sharded
                # DTensor params that per-parameter .data reassignment cannot.
                module_device = next(module.parameters(), None)
                if module_device is not None:
                    module_device = module_device.device
                postprocess_device = getattr(module, "_quant_weight_postprocess_device", target_device)
                needs_device_move = module_device != postprocess_device

                if needs_device_move:
                    module.to(postprocess_device)

                quant_method.process_weights_after_loading(module)

                if needs_device_move:
                    module.to(module_device)

    def load_weights(
        self,
        model: nn.Module,
        *,
        stream_online_quant_to_cpu: bool = False,
        sources: Sequence["ComponentSource"] | None = None,
        planned_weights: Iterable[str] = (),
        weight_name_filter: Callable[[str], bool] | None = None,
        disallow_weights: Iterable[str] = (),
    ) -> None:
        if getattr(self.od_config, "lora_application", "runtime") == "startup-merge":
            prepare = getattr(model, "prepare_startup_lora", None)
            model_class = type(model)
            if model_class.__dict__.get("supports_startup_lora_fusion") is not True or not callable(prepare):
                raise ValueError(f"startup-merge is not supported by {model_class.__name__}")
            prepare()
        weights_to_load = self._get_expected_parameter_names(model)
        reader = self.get_all_weights(model) if sources is None else self.get_all_weights(model, sources=sources)
        try:
            weights = reader
            if weight_name_filter is not None:
                weights = ((name, tensor) for name, tensor in weights if not weight_name_filter(name))
            if stream_online_quant_to_cpu:
                weights = self._stream_online_quant_weights_to_cpu(model, weights)
            # closing(): if load_weights raises, the suspended staging generator
            # (and its pinned pool) must not be kept alive by the traceback.
            with contextlib.closing(weights) as all_weights:
                loaded_weights = model.load_weights(all_weights)
        finally:
            if close := getattr(reader, "close", None):
                close()
        if stream_online_quant_to_cpu:
            self._finalize_online_quant_weights_to_cpu(model)
        if loaded_weights is None:
            if disallow_weights:
                raise ValueError(
                    "shared-backbone loading requires load-weight tracking, but model.load_weights returned None"
                )
        else:
            loaded_weights = set(loaded_weights)
            overlap = loaded_weights.intersection(disallow_weights)
            if overlap:
                raise ValueError(
                    "a checkpoint key wrote into a shared weight and may have corrupted "
                    f"the AR provider's storage: {sorted(overlap)}"
                )
            loaded_weights = loaded_weights.union(planned_weights)

        self.counter_after_loading_weights = time.perf_counter()
        logger.info_once(
            "Loading weights took %.2f seconds",
            self.counter_after_loading_weights - self.counter_before_loading_weights,
        )
        # TODO(Isotr0py): Enable weights loading check after decoupling
        # all components' weights loading (AutoModel.from_pretrained etc).
        # We only enable strict check for non-quantized models
        # that have loaded weights tracking currently.
        if loaded_weights is not None:
            weights_not_loaded = weights_to_load - loaded_weights
            # Offline formats can require scales that older online loaders
            # were allowed to synthesize. Do not apply that legacy tolerance
            # to an explicitly required checkpoint tensor.
            required_missing = {
                name
                for name, param in model.named_parameters()
                if name in weights_not_loaded and getattr(param, "is_checkpoint_required", False)
            }
            if required_missing:
                raise ValueError(f"Required weights were not initialized from checkpoint: {required_missing}")
            # NOTE: if the model is quantized, ignore not_loaded check for scale
            # weights. ModelOpt FP8 carries a per-tensor `weight_scale` and a
            # static activation `input_scale`, which the quant method may
            # fold/track differently than plain parameters.
            weights_scale_not_loaded = {
                name for name in weights_not_loaded if name.endswith(("weight_scale", "input_scale"))
            }
            weights_not_loaded = weights_not_loaded - weights_scale_not_loaded
            if weights_not_loaded:
                self._check_unloaded_weights(weights_not_loaded)
            if weights_scale_not_loaded:
                logger.warning(
                    f"Following weight_scale weights were not initialized from checkpoint: {weights_scale_not_loaded}"
                )

    @staticmethod
    def _is_expected_quantized_weight(name: str) -> bool:
        """Return True if *name* is a quantization-specific parameter.

        Quantization methods (GPTQ, AWQ, FP8, Autoround, etc.) create extra
        parameters that have no counterpart in an unquantized checkpoint.
        These are expected to be absent and should not trigger a load error.
        """
        # Weight suffixes that quantization methods register in the model but
        # are not present in unquantized checkpoints.
        _QUANTIZED_WEIGHT_SUFFIXES = (
            # GPTQ / AWQ / AutoRound – g_idx is optional (not all checkpoints include it)
            ".g_idx",
            # FP8
            ".weight_scale",
            ".weight_scale_inv",
            ".input_scale",
            # INT8  (weight_scale already covered above)
        )
        return name.endswith(_QUANTIZED_WEIGHT_SUFFIXES)

    def _check_unloaded_weights(
        self,
        weights_not_loaded: set[str],
    ) -> None:
        """Validate unloaded weights, tolerating expected quantization artifacts.

        For quantized models, weights matching known quant-specific suffixes
        are logged as a warning.  Any *other* missing weight raises
        ``ValueError`` regardless of quantization.
        """
        if self.quant_config is None:
            raise ValueError(
                "The quantization config is None, and the following weights "
                f"were not initialized from checkpoint: {weights_not_loaded}"
            )

        expected_missing = {w for w in weights_not_loaded if self._is_expected_quantized_weight(w)}
        unexpected_missing = weights_not_loaded - expected_missing

        if expected_missing:
            logger.warning(
                "Following weights were not initialized from checkpoint (expected for quantized models): %s",
                expected_missing,
            )
        if unexpected_missing:
            raise ValueError(f"Following weights were not initialized from checkpoint: {unexpected_missing}")

    def _init_from_load_format(
        self,
        load_format: str,
        target_device: torch.device,
        custom_pipeline_name: str | type[nn.Module] | None = None,
        is_hsdp: bool = False,
        backbone_meta: bool = False,
    ) -> nn.Module:
        """Initialize the model from a specified load format."""
        if load_format == "custom_pipeline":
            # NOTE: Custom pipelines call HuggingFace `from_pretrained(...).to(device)`
            # internally. If we construct them under `with target_device:` (CUDA),
            # safetensors takes a direct-to-GPU fast path that calls `cudaMalloc`
            # via the driver API and BYPASSES PyTorch's caching allocator.
            # That makes those bytes invisible to CuMemAllocator, so `sleep()`
            # cannot offload/unmap them and GPU memory stays pinned.
            #
            # Fix: build the custom pipeline on CPU first (no default device
            # context), then explicitly move it to the target device. The
            # subsequent `.to(target_device)` issues `torch.empty(..., device=cuda)`
            # + `copy_`, which goes through the caching allocator and is fully
            # tracked by CuMemAllocator.
            model_cls = _resolve_custom_pipeline_cls(custom_pipeline_name)
            with set_current_diffusion_config(self.od_config):
                kwargs = (
                    {"checkpoint_loader": self}
                    if "checkpoint_loader" in inspect.signature(model_cls).parameters
                    else {}
                )
                model = model_cls(od_config=self.od_config, **kwargs)
            # HSDP normally defers GPU placement to apply_hsdp_to_model to keep peak
            # load-time memory on CPU. Online quantization (e.g. fp8) runs CUDA-only
            # kernels inside load_weights via the layerwise loader, so when a quant
            # config is set we initialize on the accelerator like the non-HSDP path;
            # apply_hsdp_to_model shards GPU-resident params equally well.
            hsdp_defer_to_cpu = is_hsdp and self.quant_config is None
            if not hsdp_defer_to_cpu and target_device.type != "cpu":
                model.to(target_device)
        else:
            hsdp_defer_to_cpu = is_hsdp and self.quant_config is None
            device_ctx = contextlib.nullcontext() if hsdp_defer_to_cpu else target_device
            with device_ctx:
                if load_format == "default":
                    model_init_kwargs = {"backbone_meta": True} if backbone_meta else None
                    model = initialize_model(self.od_config, model_init_kwargs=model_init_kwargs, loader=self)
                elif load_format == "diffusers":
                    model = DiffusersAdapterPipeline(od_config=self.od_config, device=target_device)
                else:
                    raise ValueError(f"Unknown load_format: {load_format}")
        prepare_model_for_weight_reload(model, self.od_config, target_device)
        return model

    def _get_shared_weight_group(self) -> Any | None:
        """Return the startup layer's shared-group config, if one is attached."""
        return getattr(self.od_config, "weight_sharing", None)

    def _load_model_with_shared_backbone(
        self,
        shared_group: Any,
        custom_pipeline_name: str | type[nn.Module] | None,
        target_device: torch.device,
        backend: "WeightSharingBackend",
    ) -> nn.Module:
        """Build a consumer pipeline with a meta backbone and bind the provider.

        This is the step-2 consumer branch: construct the shared backbone on
        ``meta`` (private components stay on the target device), import the AR
        final weights through CUDA IPC, bind the views, then load only the
        stage-private weights from disk.  It intentionally bypasses the
        ordinary (whole-backbone) load path to avoid a second backbone peak.
        """
        if getattr(shared_group, "role", None) != "consumer":
            raise ValueError("diffusion weight sharing requires role='consumer'")
        # Consumer-only branch: its TP peers may belong to another stage, and the
        # shared component list already comes from the provider, so this path must
        # not start the source-agreement exchange. The static hint decides instead.
        self._tp_shared_probed = True
        if self.quant_config is not None:
            raise ValueError("shared-backbone loading does not support quantization in v1")
        if self.parallel_config.use_hsdp:
            raise ValueError("shared-backbone loading does not support HSDP in v1")
        if self.od_config.lora_application in ("merged", "startup-merge"):
            raise ValueError("shared-backbone loading does not support merged LoRA adapters or startup-merge")
        resolved_offload = resolve_offload(self.od_config)
        if resolved_offload.strategy is not OffloadStrategy.NONE and resolved_offload.offloads(DIT_COMPONENT):
            raise ValueError("shared-backbone loading does not support DiT offload; imported weights must remain bound")

        from vllm_omni.platforms import current_omni_platform

        device_index = current_omni_platform.current_device()
        expected_device = current_omni_platform.get_torch_device(device_index)
        if target_device.type not in ("cpu", "meta") and (
            target_device.type != expected_device.type or target_device.index not in (None, device_index)
        ):
            raise ValueError(
                f"Weight-sharing target device {target_device} does not match current device {expected_device}"
            )

        with set_default_torch_dtype(self.od_config.dtype):
            model = self._init_from_load_format(
                "default",
                target_device,
                custom_pipeline_name,
                is_hsdp=False,
                backbone_meta=True,
            )

        get_adapter = getattr(model, "get_weight_sharing_adapter", None)
        if not callable(get_adapter):
            raise ValueError(f"consumer model {type(model).__name__} has no get_weight_sharing_adapter hook")
        adapter: WeightSharingAdapter = get_adapter()

        payload = getattr(shared_group, "payload", None)
        if payload is None:
            raise ValueError("consumer weight sharing requires the provider's claimed payload")
        # Reject unsupported finalization before creating any IPC mappings.
        shared = adapter.shared_param_full_names(model)
        shared_module_names = frozenset(name.rsplit(".", 1)[0] for name in shared)
        shared_set = set(shared)
        for full_name, _param in model.named_parameters():
            if full_name.rsplit(".", 1)[0] in shared_module_names and full_name not in shared_set:
                raise ValueError(f"shared-backbone module owns a non-shared param: {full_name}")
        for full_name, _buffer in model.named_buffers():
            owner_name = full_name.rsplit(".", 1)[0]
            if owner_name not in shared_module_names:
                continue
            owner = model.get_submodule(owner_name) if owner_name else model
            if full_name.rsplit(".", 1)[1] not in owner._non_persistent_buffers_set:
                raise ValueError(f"shared-backbone module owns a persistent buffer: {full_name}")
        for name, module in model.named_modules():
            if name not in shared_module_names:
                continue
            method = getattr(module, "quant_method", None)
            if method is not None and (
                not isinstance(method, QuantizeMethodBase)
                or not getattr(method, "supports_pre_processed_weights", False)
            ):
                raise ValueError(f"{name}: {type(method).__name__} does not support preprocessed shared weights")

        # The runner already owns the backend; keep the successful pipeline's
        # lifecycle handles here too for normal teardown.
        model._weight_share_backend = backend
        model._weight_share_import = None
        imported: ImportedWeights | None
        try:
            imported = adapter.open_backbone_import(
                backend, model, payload=payload, group=shared_group, device_index=device_index
            )
            model._weight_share_import = imported

            params_by_name = dict(model.named_parameters())
            # Local kernel initialization must preserve the imported bindings.
            shared_data_ptrs = {name: params_by_name[name].data_ptr() for name in shared}

            # Mark shared params as planned and drop checkpoint keys that feed
            # them. disallow_weights is a backstop that fails loudly if the
            # predicate misses a key that would write into the provider storage.
            self.load_weights(
                model,
                planned_weights=shared,
                weight_name_filter=adapter.is_shared_checkpoint_name,
                disallow_weights=shared,
            )
            self._process_weights_after_loading(model, target_device, preprocessed_module_names=shared_module_names)

            params_by_name = dict(model.named_parameters())
            for name in shared:
                param = params_by_name.get(name)
                if param is None:
                    raise ValueError(f"shared backbone weight disappeared after import: {name}")
                if param.data_ptr() != shared_data_ptrs[name]:
                    raise ValueError(f"shared backbone weight was repacked after import: {name}")
            meta_left = [name for name in shared if params_by_name[name].device.type == "meta"]
            if meta_left:
                raise ValueError(f"shared backbone parameters remain on meta after attach: {meta_left[:16]}")
        except Exception:
            imported = model._weight_share_import
            if imported is not None:
                try:
                    result = backend.close_import(imported)
                except Exception:
                    backend.mark_failed(imported)
                else:
                    if result.status != "CLOSED":
                        backend.mark_failed(imported)
            raise

        model = model.eval()
        self._attach_offload_startup_state(model)
        return model

    def _load_model_with_pre_sharded_hsdp(
        self,
        model: nn.Module,
        discovered_modules: PipelineModules,
        hsdp_config: HSDPInferenceConfig,
        target_device: torch.device,
    ) -> nn.Module:
        """Shard meta DiT parameters before reading their rank-local checkpoint slices."""
        from torch.distributed.checkpoint import load as dcp_load

        from vllm_omni.diffusion.model_loader.checkpoint_load_proxy import _PlannedFilesReader

        if self.counter_before_loading_weights == 0.0:
            self.counter_before_loading_weights = time.perf_counter()

        load_plan = self._prepare_pre_sharded_hsdp_load(
            model,
            discovered_modules,
            hsdp_config,
            target_device,
        )
        self._check_no_unplanned_meta_tensors(model, load_plan.binding_names)
        self._validate_pre_sharded_hsdp_bindings(load_plan)

        self._process_pre_sharded_hsdp_groups_on_meta(load_plan)

        for group in load_plan.groups:
            logger.debug("Applying meta-first HSDP shard to %s", group.name)
            shard_hsdp_module(group.module, group.context)
        for root in load_plan.roots:
            logger.debug("Finalizing meta-first HSDP root %s", root.name)
            finalize_hsdp_root(root.module, root.context)

        self._materialize_pre_sharded_hsdp_state(model, load_plan, target_device)

        targets = self._get_pre_sharded_hsdp_targets(model, load_plan)
        checkpoint_states, local_payload_bytes = self._prepare_pre_sharded_checkpoint_states(
            load_plan,
            targets,
        )

        thread_count = int(self.od_config.num_weight_load_threads)
        if _is_distributed_rank_zero():
            directory_label = "directory" if len(checkpoint_states) == 1 else "directories"
            logger.info(
                "Pre-sharded HSDP loading %.2f GiB of rank-local tensor slices directly into "
                "FSDP-owned storage from %d HF safetensors %s with %d reader thread(s) per rank",
                local_payload_bytes / 1024**3,
                len(checkpoint_states),
                directory_label,
                thread_count,
            )

        checkpoint_files: dict[Path, dict[str, str]] = {}
        for binding in load_plan.bindings.values():
            checkpoint_dir = Path(binding.file_path).parent
            checkpoint_files.setdefault(checkpoint_dir, {})[binding.checkpoint_key] = binding.file_path

        for checkpoint_dir in sorted(checkpoint_states, key=str):
            reader = _PlannedFilesReader(checkpoint_dir, checkpoint_files[checkpoint_dir], thread_count)
            # Each worker has the full checkpoint available and each DTensor
            # already describes its rank-local destination slice. Avoid DCP's
            # coordinator collectives, which can leave rank 0 with less GPU
            # memory headroom than the other HSDP workers.
            dcp_load(checkpoint_states[checkpoint_dir], storage_reader=reader, no_dist=True)

        remaining_meta = self._pre_sharded_meta_target_names(model, load_plan)
        if remaining_meta:
            raise ValueError(
                "Pre-sharded HSDP checkpoint loading left tensors on meta; "
                f"first missing tensors: {remaining_meta[:16]}"
            )

        self._finalize_pre_sharded_hsdp_loaded_weights(load_plan)

        self.counter_after_loading_weights = time.perf_counter()
        logger.info_once(
            "Loading weights took %.2f seconds",
            self.counter_after_loading_weights - self.counter_before_loading_weights,
        )
        self._move_non_hsdp_modules(discovered_modules, target_device)
        return model

    @staticmethod
    def _validate_pre_sharded_hsdp_bindings(load_plan: _PreShardedHSDPLoadPlan) -> None:
        unsupported = [name for name, binding in load_plan.bindings.items() if binding.transform is not None]
        if unsupported:
            raise ValueError(
                "Pre-sharded HSDP requires checkpoint tensors in runtime layout; "
                f"tensor transforms are unsupported: {unsupported[:16]}"
            )
        non_safetensors = sorted(
            {
                binding.file_path
                for binding in load_plan.bindings.values()
                if not binding.file_path.endswith(".safetensors")
            }
        )
        if non_safetensors:
            raise ValueError(
                f"Pre-sharded HSDP requires existing HF safetensors files; unsupported files: {non_safetensors[:8]}"
            )

    @staticmethod
    def _get_pre_sharded_hsdp_targets(
        model: nn.Module,
        load_plan: _PreShardedHSDPLoadPlan,
    ) -> dict[str, torch.Tensor]:
        targets: dict[str, torch.Tensor] = {
            **dict(model.named_buffers()),
            **dict(model.named_parameters()),
        }
        missing_targets = sorted(load_plan.binding_names - targets.keys())
        if missing_targets:
            raise ValueError(
                f"Pre-sharded HSDP changed checkpoint target names; first missing targets: {missing_targets[:16]}"
            )
        return targets

    @staticmethod
    def _materialize_pre_sharded_hsdp_state(
        model: nn.Module,
        load_plan: _PreShardedHSDPLoadPlan,
        target_device: torch.device,
    ) -> None:
        """Materialize the installed FSDP rank-local state before checkpoint I/O.

        ``fully_shard`` supports meta initialization through ``Module.to_empty``:
        its registered ``_apply`` hooks update the internal sharded storage to
        point at the newly allocated rank-local tensors. Modules are materialized
        in the same HSDP-group order and child-first traversal used by ordinary
        ``fully_shard`` initialization instead of the forward traversal used by
        a recursive ``to_empty`` call.
        PyTorch's swap-on-conversion mode preserves Parameter identity so that
        post-load kernel objects created before sharding cannot retain stale
        references to the original meta Parameters.

        A complete checkpoint plan covers every parameter and persistent buffer
        in each DiT.  Non-persistent buffers are not checkpoint entries, so keep
        their initialized values across ``to_empty``.
        """
        unplanned_parameters: list[str] = []
        saved_buffers: dict[str, torch.Tensor] = {}
        for root in load_plan.roots:
            prefix = f"{root.name}."
            for local_name, _parameter in root.module.named_parameters():
                full_name = prefix + local_name
                if full_name not in load_plan.binding_names:
                    unplanned_parameters.append(full_name)
            for local_name, buffer in root.module.named_buffers():
                full_name = prefix + local_name
                if full_name in load_plan.binding_names:
                    continue
                if buffer.device.type == "meta":
                    raise ValueError(f"Pre-sharded HSDP cannot preserve an unplanned meta buffer: {full_name}")
                saved_buffers[full_name] = buffer.detach().cpu().clone()

        if unplanned_parameters:
            raise ValueError(
                "Pre-sharded HSDP requires checkpoint coverage for every DiT parameter; "
                f"first unplanned parameters: {unplanned_parameters[:16]}"
            )

        previous_swap_mode = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            sharded_group_roots = {group.module for group in load_plan.groups}
            materialized_modules: set[nn.Module] = set()
            for group in load_plan.groups:
                for module in DiffusersPipelineLoader._hsdp_managed_modules_post_order(
                    group.module,
                    nested_hsdp_roots=sharded_group_roots - {group.module},
                ):
                    if module not in materialized_modules:
                        module.to_empty(device=target_device, recurse=False)
                        materialized_modules.add(module)
            for root in load_plan.roots:
                for module in DiffusersPipelineLoader._hsdp_managed_modules_post_order(
                    root.module,
                    nested_hsdp_roots=sharded_group_roots,
                ):
                    if module not in materialized_modules:
                        module.to_empty(device=target_device, recurse=False)
                        materialized_modules.add(module)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(previous_swap_mode)

        if saved_buffers:
            materialized_buffers = dict(model.named_buffers())
            with torch.no_grad():
                for name, value in saved_buffers.items():
                    target = materialized_buffers[name]
                    target.copy_(value.to(device=target.device, dtype=target.dtype))

    @staticmethod
    def _hsdp_managed_modules_post_order(
        root: nn.Module,
        *,
        nested_hsdp_roots: set[nn.Module],
    ) -> list[nn.Module]:
        """Mirror FSDP's child-first managed-module traversal.

        Nested FSDP roots own their own parameters and are materialized in their
        corresponding load group, so the enclosing traversal must not descend
        into them.
        """
        modules: list[nn.Module] = []
        visited: set[nn.Module] = set()

        def visit(module: nn.Module) -> None:
            if module in visited:
                return
            visited.add(module)
            for child in module.children():
                if child not in nested_hsdp_roots:
                    visit(child)
            modules.append(module)

        visit(root)
        return modules

    @staticmethod
    def _prepare_pre_sharded_checkpoint_states(
        load_plan: _PreShardedHSDPLoadPlan,
        targets: dict[str, torch.Tensor],
    ) -> tuple[dict[Path, dict[str, torch.Tensor]], int]:
        from torch.distributed.tensor import DTensor

        checkpoint_states: dict[Path, dict[str, torch.Tensor]] = {}
        checkpoint_owners: dict[tuple[Path, str], str] = {}
        local_payload_bytes = 0
        for name, binding in load_plan.bindings.items():
            target = targets[name]

            checkpoint_dir = Path(binding.file_path).parent
            owner_key = (checkpoint_dir, binding.checkpoint_key)
            if previous_owner := checkpoint_owners.get(owner_key):
                raise ValueError(
                    "Pre-sharded HSDP cannot bind one checkpoint tensor to multiple runtime tensors: "
                    f"{binding.checkpoint_key!r} maps to both {previous_owner!r} and {name!r}"
                )
            checkpoint_owners[owner_key] = name

            if target.device.type == "meta":
                raise ValueError(f"Pre-sharded HSDP target {name!r} was not materialized")

            local_target = target.to_local() if isinstance(target, DTensor) else target
            local_payload_bytes += local_target.numel() * local_target.element_size()
            checkpoint_states.setdefault(checkpoint_dir, {})[binding.checkpoint_key] = target
        return checkpoint_states, local_payload_bytes

    @staticmethod
    def _pre_sharded_meta_target_names(
        model: nn.Module,
        load_plan: _PreShardedHSDPLoadPlan,
    ) -> list[str]:
        from torch.distributed.tensor import DTensor

        targets = {
            **dict(model.named_buffers()),
            **dict(model.named_parameters()),
        }
        return [
            name
            for name in load_plan.binding_names
            if (target := targets[name]).device.type == "meta"
            or (isinstance(target, DTensor) and target.to_local().device.type == "meta")
        ]

    @staticmethod
    def _process_pre_sharded_hsdp_groups_on_meta(load_plan: _PreShardedHSDPLoadPlan) -> None:
        modules_to_process: list[tuple[nn.Module, QuantizeMethodBase]] = []
        for group in load_plan.groups:
            for _, module in group.module.named_modules():
                quant_method = getattr(module, "quant_method", None)
                if quant_method is None or not isinstance(quant_method, QuantizeMethodBase):
                    continue
                modules_to_process.append((module, quant_method))

        if not modules_to_process:
            return
        for root in load_plan.roots:
            if not getattr(root.module, "_hsdp_pre_sharded_meta_post_load", False):
                raise ValueError(
                    f"Model {type(root.module).__name__} has not declared its post-load processing safe "
                    "for pre-sharded meta initialization"
                )
        for module, quant_method in modules_to_process:
            if type(quant_method) is not UnquantizedLinearMethod:
                raise ValueError(
                    "Pre-sharded HSDP does not support the selected post-load processing; "
                    f"{type(module).__name__} uses {type(quant_method).__name__}"
                )
        for module, quant_method in modules_to_process:
            quant_method.process_weights_after_loading(module)

    def _prepare_pre_sharded_hsdp_load(
        self,
        model: nn.Module,
        discovered_modules: PipelineModules,
        hsdp_config: HSDPInferenceConfig,
        target_device: torch.device,
    ) -> _PreShardedHSDPLoadPlan:
        outer_dit_names, outer_dits = discovered_modules.outermost_dits()
        if not outer_dits:
            raise ValueError("No DiT modules discovered for HSDP sharding")

        sources = self._get_weight_sources(model)
        plan_result = build_checkpoint_binding_plan(
            model,
            dit_modules=tuple(zip(outer_dit_names, outer_dits)),
            sources=sources,
            model_path=str(self.od_config.model) or None,
            tensor_parallel_size=int(self.parallel_config.tensor_parallel_size),
            online_quantization=False,
        )
        if plan_result.plan is None:
            raise ValueError(f"Pre-sharded HSDP checkpoint loading is incompatible: {plan_result.fallback_reason}")
        plan = plan_result.plan
        unsupported_sources = [source.prefix for source in sources if source.prefix not in plan.planned_source_prefixes]
        if unsupported_sources:
            raise ValueError(
                "Pre-sharded HSDP checkpoint loading requires dedicated DiT sources; "
                f"unsupported source prefixes: {unsupported_sources}"
            )

        roots: list[_HSDPLoadRoot] = []
        groups: list[_HSDPModuleLoadGroup] = []
        for outer_name, outer_dit in zip(outer_dit_names, outer_dits):
            conditions = getattr(outer_dit, "_hsdp_shard_conditions", None)
            if not conditions:
                raise ValueError(f"Model {type(outer_dit).__name__} has no _hsdp_shard_conditions defined")

            context = prepare_hsdp_shard_context(
                outer_dit,
                hsdp_config,
                target_device=target_device,
            )
            roots.append(_HSDPLoadRoot(outer_name, outer_dit, context))
            for local_name, module in reversed(list(outer_dit.named_modules())):
                if not any(condition(local_name, module) for condition in conditions):
                    continue
                if not local_name:
                    raise ValueError("_hsdp_shard_conditions must not select the DiT root")
                full_name = f"{outer_name}.{local_name}" if local_name else outer_name
                groups.append(_HSDPModuleLoadGroup(full_name, module, context))

        parameters = dict(model.named_parameters())
        targets: dict[str, torch.Tensor] = {**dict(model.named_buffers()), **parameters}
        preserved_params = {param for root in roots for param in root.context.ignored_params or ()}
        # Pre-sharded HSDP streams one checkpoint slice per runtime tensor; a
        # fused binding has no single slice, so it cannot join this plan.
        dit_bindings = {name: binding for name, binding in plan.bindings.items() if isinstance(binding, TensorBinding)}
        if len(dit_bindings) != len(plan.bindings):
            raise ValueError("Pre-sharded HSDP cannot serve fused checkpoint bindings")
        binding_names = frozenset(dit_bindings)
        self._release_hsdp_checkpoint_targets_to_meta(
            model,
            targets,
            parameters,
            binding_names,
            preserved_params,
        )

        return _PreShardedHSDPLoadPlan(
            roots=roots,
            groups=groups,
            bindings=dit_bindings,
            binding_names=binding_names,
        )

    @staticmethod
    def _check_no_unplanned_meta_tensors(model: nn.Module, planned_names: frozenset[str]) -> None:
        unplanned_meta = [
            name
            for name, tensor in (*model.named_parameters(), *model.named_buffers())
            if tensor.device.type == "meta" and name not in planned_names
        ]
        if unplanned_meta:
            raise ValueError(
                "Pre-sharded HSDP initialized tensors on meta that are not covered by the "
                f"checkpoint plan. First unplanned tensors: {unplanned_meta[:16]}"
            )

    @staticmethod
    def _release_hsdp_checkpoint_targets_to_meta(
        model: nn.Module,
        targets: dict[str, torch.Tensor],
        parameters: dict[str, nn.Parameter],
        binding_names: frozenset[str],
        preserved_params: set[nn.Parameter],
    ) -> None:
        released: dict[str, tuple[int, float]] = {}
        for name in binding_names:
            target = targets[name]
            if target in preserved_params or target.device.type == "meta":
                continue
            logical_gib = target.numel() * target.element_size() / 1024**3
            device_type = target.device.type
            count, gib = released.get(device_type, (0, 0.0))
            released[device_type] = (count + 1, gib + logical_gib)
            if name in parameters:
                replacement = DiffusersPipelineLoader._make_parameter_like(
                    target,
                    torch.empty_like(target, device="meta"),
                )
                torch.utils.swap_tensors(target, replacement)
            else:
                replacement = torch.empty_like(target, device="meta")
                torch.utils.swap_tensors(target, replacement)
        if released:
            logger.info("Released HSDP checkpoint-covered tensors to meta before pre-sharded load: %s", released)

    @staticmethod
    def _make_parameter_like(template: nn.Parameter, tensor: torch.Tensor) -> nn.Parameter:
        """Create a Parameter on new storage while preserving loader metadata."""
        if type(template) is nn.Parameter:
            replacement = nn.Parameter(tensor, requires_grad=template.requires_grad)
            replacement.__dict__.update(getattr(template, "__dict__", {}))
            return replacement

        replacement = template.__class__.__new__(template.__class__, tensor)
        replacement.__dict__.update(getattr(template, "__dict__", {}))
        replacement.requires_grad_(template.requires_grad)
        return replacement

    @staticmethod
    def _finalize_pre_sharded_hsdp_loaded_weights(
        load_plan: _PreShardedHSDPLoadPlan,
    ) -> None:
        """Run model post-load hooks for tensors materialized by pre-sharded loading."""
        for root in load_plan.roots:
            post_load = getattr(root.module, "post_load_weights", None)
            if callable(post_load):
                post_load()
            root.module.eval()
            validate = getattr(root.module, "validate_loaded_weights", None)
            if callable(validate):
                prefix = f"{root.name}."
                validate({name.removeprefix(prefix) for name in load_plan.binding_names if name.startswith(prefix)})

    @staticmethod
    def _move_non_hsdp_modules(
        discovered_modules: PipelineModules,
        target_device: torch.device,
    ) -> None:
        modules_to_move: list[nn.Module] = []
        if discovered_modules.vaes is not None:
            modules_to_move.extend(discovered_modules.vaes)
        if discovered_modules.encoders is not None:
            modules_to_move.extend(discovered_modules.encoders)
        if discovered_modules.resident_modules is not None:
            modules_to_move.extend(discovered_modules.resident_modules)
        for module in modules_to_move:
            module.to(target_device)

    def _load_model_with_hsdp(
        self,
        target_device: torch.device,
        load_format: str = "default",
        custom_pipeline_name: str | type[nn.Module] | None = None,
        offload_after_quant: bool = False,
    ) -> nn.Module:
        """Load model with HSDP sharding for inference.

        The pipeline contains multiple components (text_encoder, VAE, transformer).
        Only the transformer is sharded with HSDP. Other components are loaded normally.

        Approach: Load weights first using model's load_weights (handles QKV fusion etc.),
        then apply HSDP sharding to redistribute weights across GPUs.
        """
        hsdp_config = HSDPInferenceConfig(
            enabled=True,
            hsdp_replicate_size=self.parallel_config.hsdp_replicate_size,
            hsdp_shard_size=self.parallel_config.hsdp_shard_size,
            hsdp_shard_layers=self.parallel_config.hsdp_shard_layers,
            param_dtype=self.od_config.dtype,
        )

        # Initialize model WITHOUT device context (weights start on CPU).
        # Unlike the non-HSDP path which uses `with target_device:` to create weights
        # directly on GPU, HSDP needs weights on CPU first so they can be redistributed
        # across GPUs by apply_hsdp_to_model. The model's load_weights handles weight
        # mapping (QKV fusion, etc.).
        if load_format == "diffusers":
            raise ValueError("HSDP is not supported with the diffusers adapter load format")
        strategy = self.od_config.hsdp_weight_load_strategy
        if strategy == "pre_sharded":
            if load_format != "default":
                raise ValueError(
                    f"hsdp_weight_load_strategy={strategy!r} currently supports only diffusion_load_format='default'"
                )
            if self.od_config.lora_path:
                raise ValueError(f"hsdp_weight_load_strategy={strategy!r} does not support LoRA yet")
        elif strategy != "full":
            raise ValueError(f"Unknown hsdp_weight_load_strategy: {strategy!r}")

        if strategy == "pre_sharded":
            model = self._init_from_load_format(load_format, target_device, custom_pipeline_name, is_hsdp=True)
            discovered_modules = ModuleDiscovery.discover(model)
            _, outer_dits = discovered_modules.outermost_dits()
            if outer_dits and all(getattr(dit, "_hsdp_pre_sharded_block_load", False) for dit in outer_dits):
                from vllm_omni.diffusion.model_loader.checkpoint_load_proxy import load_with_checkpoint_proxies

                if self.counter_before_loading_weights == 0.0:
                    self.counter_before_loading_weights = time.perf_counter()
                load_with_checkpoint_proxies(self, model, discovered_modules, hsdp_config, target_device)
                self.counter_after_loading_weights = time.perf_counter()
                logger.info_once(
                    "Loading weights took %.2f seconds",
                    self.counter_after_loading_weights - self.counter_before_loading_weights,
                )
                self._move_non_hsdp_modules(discovered_modules, target_device)
                return model
            if self.quant_config is not None or self._has_online_quant(model):
                raise ValueError(
                    f"hsdp_weight_load_strategy={strategy!r} does not support quantization for models without "
                    "block-local weight loading (_hsdp_pre_sharded_block_load)"
                )
            return self._load_model_with_pre_sharded_hsdp(
                model,
                discovered_modules,
                hsdp_config,
                target_device,
            )

        # Same host-fallback bound as the ordinary path: with a quant config the
        # HSDP path initializes on the accelerator (hsdp_defer_to_cpu=False), so
        # over-wide NPU-unquantizable fallback weights would otherwise round-trip
        # through the device before apply_hsdp_to_model shards them. Loading them
        # straight into host memory keeps the load-time device peak at the
        # quantizable layers alone; sharding then distributes the fallback like
        # any other parameter. Broadcast loading excludes online quantization
        # already, so the context below only ever matters on the ordinary
        # per-rank branch -- but spanning both is harmless.
        from vllm_omni.quantization.int8_config import load_unquantizable_fallback_on_cpu

        fallback_ctx = load_unquantizable_fallback_on_cpu() if offload_after_quant else contextlib.nullcontext()
        with fallback_ctx:
            model = self._init_from_load_format(load_format, target_device, custom_pipeline_name, is_hsdp=True)
            world_size = 1
            rank = 0
            if torch.distributed.is_initialized():
                world_size = torch.distributed.get_world_size()
                rank = torch.distributed.get_rank()

            has_online_quant = self._has_online_quant(model) or (
                self.quant_config is not None and not getattr(self.quant_config, "is_checkpoint_quantized", False)
            )
            enable_broadcast = bool(self.od_config.enable_broadcast_weight_load) and world_size > 1

            if enable_broadcast and has_online_quant:
                logger.info(
                    "Worker %d: Online quantization detected; falling back to ordinary "
                    "per-rank weight loading for HSDP",
                    rank,
                )
                enable_broadcast = False

            if enable_broadcast:
                if rank == 0:
                    # The source rank loads alone; every other rank is already
                    # parked in the broadcast, so this load must not issue a
                    # staging collective (a quantized HSDP run keeps pinned
                    # staging enabled, and its preflight would strand the group).
                    self._rank_local_weight_load = True
                    try:
                        self.load_weights(model)
                    finally:
                        self._rank_local_weight_load = False
                    self._maybe_fuse_distilled_lora(model)
                self._broadcast_model_weights(model, target_device=target_device, src_rank=0)
                if (
                    rank != 0
                    and self.od_config.lora_backend in (LoRABackend.DISTILL, "distill")
                    and self.od_config.lora_path
                    and hasattr(model, "load_lora_weights")
                ):
                    setattr(model, "lora_is_fused", True)
            else:
                self.load_weights(model)
                self._maybe_fuse_distilled_lora(model)

        # Quantization methods must finish while parameters are ordinary local
        # tensors. Some post-load transforms use operations (for example,
        # torch.unique in ModelOpt NVFP4) that do not support DTensor inputs.
        self._process_weights_after_loading(model, target_device)

        # Discover pipeline components (DiT, encoders, VAEs) via
        # ModuleDiscovery, which consults SupportsComponentDiscovery
        # when available and falls back to well-known attribute names.
        # This supports nested pipelines (e.g. LTX2DistilledPipeline
        # where the transformer lives at "pipe.transformer").
        discovered_modules = ModuleDiscovery.discover(model)

        # Shard only the outermost DiTs. A pipeline may list a DiT and one of its
        # submodules as separate DiTs (e.g. Cosmos3's transformer and the nested
        # transformer.language_model) for offload's independent rings; for HSDP an
        # inner DiT is already covered by its ancestor's _hsdp_shard_conditions, so
        # sharding it again would double-wrap blocks and require the inner stack to
        # declare its own conditions.
        outer_dit_names, outer_dits = discovered_modules.outermost_dits()

        # Online FP8 quantization (Fp8OnlineLinearMethod) leaves layer weights
        # as non-contiguous transpose views (qweight.t()) so the Cutlass kernel
        # gets a column-major B. FSDP2 fully_shard rejects non-contiguous params.
        # Rewrite affected layers in-place to row-major contiguous storage and
        # shift the .t() to GEMM-call time. Layers using other quant methods or
        # already-contiguous weights are left untouched.
        if self.quant_config is not None:
            from vllm_omni.diffusion.quantization.hsdp_fp8 import (
                prepare_fp8_layers_for_fsdp,
            )

            for trans in outer_dits:
                prepare_fp8_layers_for_fsdp(trans)

        if not outer_dits:
            raise ValueError("No DiT modules discovered for HSDP sharding")

        # Apply HSDP sharding to each outermost DiT transformer
        for name, trans in zip(outer_dit_names, outer_dits):
            logger.debug("Applying HSDP to %s", name)
            apply_hsdp_to_model(trans, hsdp_config, target_device=target_device)

        # HSDP only shards transformer modules. All other runtime modules must
        # be placed on the execution device explicitly after sharding.
        modules_to_move: list[nn.Module] = []
        if discovered_modules.vaes is not None:
            modules_to_move.extend(discovered_modules.vaes)
        if discovered_modules.encoders is not None:
            modules_to_move.extend(discovered_modules.encoders)
        if discovered_modules.resident_modules is not None:
            modules_to_move.extend(discovered_modules.resident_modules)

        for module in modules_to_move:
            module.to(target_device)

        return model
