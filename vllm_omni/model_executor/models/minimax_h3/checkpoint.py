# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax H3 checkpoint resolution for the AR text-encoder stage."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

from vllm.transformers_utils.config import get_hf_file_to_dict

from vllm_omni.diffusion.utils.hf_utils import get_diffusion_model_index
from vllm_omni.model_executor.model_loader.weight_utils import (
    download_weights_from_hf_specific,
)

_FASTH3_MODULAR_MODEL_PREFIX = "FastVideo/"
_NATIVE_PARTITIONS = ("FL2VA", "Ref2VA")
FASTH3_BASE_MODEL = "MiniMaxAI/MiniMax-H3"
EVERWORLD_OMNI_TURBO_MODEL_ID = "EverWorld/EverWorld-Omni-1.0-Turbo"
EVERWORLD_OMNI_TURBO_BASE_SCHEDULE: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0)
_SHARED_MODULAR_COMPONENTS = ("text_encoder", "vae", "audio_vae")
# External partitioned MiniMax-H3 base repos (such as ``MiniMaxAI/MiniMax-H3``)
# store shared components under ``FL2VA/``, while Diffusers modular indexes
# (such as ``EverWorld/EverWorld-Omni-1.0[-Turbo]``) declare either bare
# component names (``text_encoder``, ``tokenizer``, ``processor``, ``vae``,
# ``audio_vae``) or explicit ``FL2VA/...`` paths. External shared sources map
# those bare Diffusers aliases onto ``FL2VA/...``. Same-repository Hub
# components do not silently alias ``vae`` to ``video_vae`` or ignore
# ``FL2VA/...``: their declared parent layout (root ``""`` or ``"FL2VA"``)
# must be consistent within each bundle and drives both download and loading.
_EXTERNAL_MODULAR_SUBFOLDERS = {
    "text_encoder": frozenset({"text_encoder", "FL2VA/text_encoder"}),
    "tokenizer": frozenset({"tokenizer", "FL2VA/tokenizer"}),
    "processor": frozenset({"processor", "FL2VA/processor"}),
    "vae": frozenset({"vae", "video_vae", "FL2VA/video_vae"}),
    "audio_vae": frozenset({"audio_vae", "FL2VA/audio_vae"}),
}
_SAME_REPO_MODULAR_SUBFOLDER_PARENTS = {
    "text_encoder": {"text_encoder": "", "FL2VA/text_encoder": "FL2VA"},
    "tokenizer": {"tokenizer": "", "FL2VA/tokenizer": "FL2VA"},
    "processor": {"processor": "", "FL2VA/processor": "FL2VA"},
    "vae": {"video_vae": "", "FL2VA/video_vae": "FL2VA"},
    "audio_vae": {"audio_vae": "", "FL2VA/audio_vae": "FL2VA"},
}


class ModularComponentSource(NamedTuple):
    repo: str
    subfolder: str | None = None
    revision: str | None = None


class ModularTransformerContract(NamedTuple):
    partition: str
    subfolder: str
    unified_single_dit: bool
    source: ModularComponentSource | None


class ModularSharedSourcePlan(NamedTuple):
    """Authoritative download and directory plan for a shared component bundle."""

    external_source: ModularComponentSource | None
    parent_subdir: str
    allow_patterns: tuple[str, ...]


def _normalize_repo(repo: str) -> str:
    return repo.rstrip("/").lower()


def _normalize_subfolder(subfolder: str | None, *, default: str, component: str) -> str:
    if subfolder is None:
        return default
    cleaned = subfolder.strip("/")
    if not cleaned or "\\" in cleaned or any(part in {"", ".", ".."} for part in cleaned.split("/")):
        raise ValueError(f"invalid MiniMax-H3 {component} subfolder {subfolder!r}")
    return cleaned


def _source_identity(
    source: ModularComponentSource,
    *,
    default_subfolder: str,
    component: str,
) -> tuple[str, str, str | None]:
    return (
        _normalize_repo(source.repo),
        _normalize_subfolder(source.subfolder, default=default_subfolder, component=component),
        source.revision,
    )


def _validate_same_repo_component(
    source: ModularComponentSource,
    *,
    model: str,
    revision: str | None,
    component: str,
) -> None:
    if Path(model).is_dir():
        if source.revision is not None and revision is not None and source.revision != revision:
            raise ValueError(
                f"modular MiniMax-H3 checkpoint at {model} pins {component} revision {source.revision!r}, "
                f"which does not match requested revision {revision!r}"
            )
        return
    if _normalize_repo(source.repo) != _normalize_repo(model):
        raise ValueError(
            f"modular MiniMax-H3 checkpoint {model!r} declares {component} in external repository "
            f"{source.repo!r}; {component} weights must reside in the requested repository"
        )
    if source.revision is not None and source.revision != revision:
        raise ValueError(
            f"modular MiniMax-H3 checkpoint {model!r} pins {component} revision {source.revision!r}, "
            f"which does not match requested revision {revision!r}"
        )


def _looks_like_local_path(model: str) -> bool:
    """Return True when ``model`` is shaped like a filesystem path rather than a Hub repo ID."""
    return (
        not model or Path(model).is_absolute() or model.startswith((".", "~")) or model.count("/") > 1 or "\\" in model
    )


def is_fasth3_modular(model: str, revision: str | None = None) -> bool:
    """Return True when ``model`` uses the FastVideo FastH3 modular contract."""
    del revision
    path = Path(model)
    if path.is_dir():
        return (path / "fastvideo_inference.json").is_file()
    return model.startswith(_FASTH3_MODULAR_MODEL_PREFIX)


def read_minimax_h3_modular_index(model: str, revision: str | None = None) -> dict[str, object]:
    """Read a modular MiniMax-H3 pipeline index from a local directory or Hub repository."""
    path = Path(model)
    if path.is_dir():
        for filename in ("model_index.json", "modular_model_index.json"):
            index_path = path / filename
            if index_path.is_file():
                loaded = json.loads(index_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    return loaded
        return {}
    if _looks_like_local_path(model):
        return {}
    index = get_diffusion_model_index(model, revision=revision)
    return dict(index) if isinstance(index, Mapping) else {}


def modular_component_source(
    index: Mapping[str, object],
    component: str,
) -> ModularComponentSource | None:
    """Return ``ModularComponentSource(repo, subfolder, revision)`` for a modular index entry, or ``None``."""
    entry = index.get(component)
    if not isinstance(entry, list) or len(entry) < 3 or not isinstance(entry[2], Mapping):
        return None
    repo = entry[2].get("pretrained_model_name_or_path")
    if not isinstance(repo, str) or not repo:
        return None
    subfolder = entry[2].get("subfolder")
    revision = entry[2].get("revision")
    return ModularComponentSource(
        repo=repo,
        subfolder=subfolder if isinstance(subfolder, str) and subfolder else None,
        revision=revision if isinstance(revision, str) and revision else None,
    )


def resolve_modular_transformer_contract(
    model: str,
    revision: str | None,
    index: Mapping[str, object],
    *,
    requested_partition: str,
) -> ModularTransformerContract:
    """Resolve and validate the active DiT identity for a non-FastH3 modular checkpoint."""
    explicit = index.get("_minimax_h3")
    explicit_partition = str(explicit.get("partition", "")).lower() if isinstance(explicit, Mapping) else ""
    if explicit_partition and explicit_partition not in {"fl2va", "ref2va"}:
        raise ValueError(f"invalid MiniMax-H3 partition {explicit_partition!r} at {model}")

    tf_source = modular_component_source(index, "transformer")
    ref_source = modular_component_source(index, "transformer_ref")
    tf_id = (
        _source_identity(tf_source, default_subfolder="transformer", component="transformer")
        if tf_source is not None
        else None
    )
    ref_id = (
        _source_identity(ref_source, default_subfolder="transformer_ref", component="transformer_ref")
        if ref_source is not None
        else None
    )
    unified_single_dit = tf_id is not None and ref_id is not None and tf_id == ref_id

    if tf_source is not None and ref_source is not None and not unified_single_dit:
        if explicit_partition:
            selected_partition = explicit_partition
        elif requested_partition in {"fl2va", "ref2va"}:
            selected_partition = requested_partition
        else:
            raise ValueError(
                f"modular MiniMax-H3 checkpoint at {model} declares distinct transformer {tf_id} and "
                f"transformer_ref {ref_id} sources; pass --task-type fl2va or --task-type ref2va to select "
                "one partition, or align both entries to the same repository, subfolder, and revision"
            )
        if isinstance(explicit, Mapping) and explicit.get("tasks"):
            declared_tasks = (
                {str(task).lower() for task in explicit["tasks"]} if isinstance(explicit["tasks"], list) else set()
            )
            if "ref2va" in declared_tasks and (declared_tasks & {"t2va", "fl2va"}):
                raise ValueError(
                    f"modular MiniMax-H3 checkpoint at {model} declares combined tasks {sorted(declared_tasks)} "
                    f"with distinct transformer {tf_id} and transformer_ref {ref_id} sources"
                )
        active_component = "transformer_ref" if selected_partition == "ref2va" else "transformer"
        active_source = ref_source if selected_partition == "ref2va" else tf_source
        _validate_same_repo_component(active_source, model=model, revision=revision, component=active_component)
        subfolder = _normalize_subfolder(
            active_source.subfolder,
            default=active_component,
            component=active_component,
        )
        return ModularTransformerContract(
            partition=selected_partition,
            subfolder=subfolder,
            unified_single_dit=False,
            source=active_source,
        )

    selected_partition = explicit_partition or ("ref2va" if requested_partition == "ref2va" else "fl2va")
    if tf_source is not None:
        _validate_same_repo_component(tf_source, model=model, revision=revision, component="transformer")
        subfolder = _normalize_subfolder(tf_source.subfolder, default="transformer", component="transformer")
    else:
        subfolder = "transformer"
    return ModularTransformerContract(
        partition=selected_partition,
        subfolder=subfolder,
        unified_single_dit=unified_single_dit,
        source=tf_source,
    )


def _resolve_same_repo_parent_subdir(
    index: Mapping[str, object],
    *,
    components: tuple[str, ...],
    bundle_name: str,
) -> str:
    """Validate and return the shared parent subdir (``""`` or ``"FL2VA"``) for same-repo components."""
    parents: dict[str, str] = {}
    for comp in components:
        source = modular_component_source(index, comp)
        if source is None:
            continue
        default_sub = "video_vae" if comp == "vae" else comp
        norm = _normalize_subfolder(source.subfolder, default=default_sub, component=comp)
        parent = _SAME_REPO_MODULAR_SUBFOLDER_PARENTS[comp].get(norm)
        if parent is None:
            allowed = sorted(_SAME_REPO_MODULAR_SUBFOLDER_PARENTS[comp])
            if comp == "vae" and norm == "vae":
                raise ValueError(
                    f"same-repository MiniMax-H3 vae subfolder must be one of {allowed}; "
                    f"got {source.subfolder!r} (bare 'vae' alias is only supported for external "
                    "partitioned MiniMax-H3 repositories)"
                )
            raise ValueError(
                f"unsupported same-repository MiniMax-H3 {comp} subfolder {source.subfolder!r}; "
                f"expected one of {allowed}"
            )
        parents[comp] = parent
    unique_parents = set(parents.values())
    if len(unique_parents) > 1:
        raise ValueError(
            f"same-repository MiniMax-H3 {bundle_name} components declare inconsistent subfolder layouts: {parents}"
        )
    return next(iter(unique_parents), "")


def resolve_modular_text_encoder_source(index: Mapping[str, object]) -> ModularComponentSource | None:
    """Resolve and validate the declared text_encoder/tokenizer/processor source."""
    te_source = modular_component_source(index, "text_encoder")
    tok_source = modular_component_source(index, "tokenizer")
    proc_source = modular_component_source(index, "processor")
    if te_source is None:
        if tok_source is not None or proc_source is not None:
            raise ValueError("modular MiniMax-H3 checkpoint declares tokenizer/processor without a text_encoder source")
        return None
    if te_source.subfolder is not None:
        norm = _normalize_subfolder(te_source.subfolder, default="text_encoder", component="text_encoder")
        if norm not in _EXTERNAL_MODULAR_SUBFOLDERS["text_encoder"]:
            raise ValueError(f"unsupported MiniMax-H3 text_encoder subfolder {te_source.subfolder!r}")
    for aux_name, aux_source in (("tokenizer", tok_source), ("processor", proc_source)):
        if aux_source is None:
            continue
        if (_normalize_repo(aux_source.repo), aux_source.revision) != (
            _normalize_repo(te_source.repo),
            te_source.revision,
        ):
            raise ValueError(
                f"modular MiniMax-H3 checkpoint declares {aux_name} from ({aux_source.repo!r}, "
                f"revision={aux_source.revision!r}), which does not match text_encoder source "
                f"({te_source.repo!r}, revision={te_source.revision!r})"
            )
        if aux_source.subfolder is not None:
            aux_norm = _normalize_subfolder(aux_source.subfolder, default=aux_name, component=aux_name)
            if aux_norm not in _EXTERNAL_MODULAR_SUBFOLDERS[aux_name]:
                raise ValueError(f"unsupported MiniMax-H3 {aux_name} subfolder {aux_source.subfolder!r}")
    return te_source


def resolve_modular_vae_source(index: Mapping[str, object]) -> ModularComponentSource | None:
    """Resolve and validate the shared video/audio VAE repository source."""
    vae_source = modular_component_source(index, "vae")
    audio_vae_source = modular_component_source(index, "audio_vae")
    for comp_name, source in (("vae", vae_source), ("audio_vae", audio_vae_source)):
        if source is not None and source.subfolder is not None:
            norm = _normalize_subfolder(source.subfolder, default=comp_name, component=comp_name)
            if norm not in _EXTERNAL_MODULAR_SUBFOLDERS[comp_name]:
                raise ValueError(f"unsupported MiniMax-H3 {comp_name} subfolder {source.subfolder!r}")
    if vae_source is not None and audio_vae_source is not None:
        if (_normalize_repo(vae_source.repo), vae_source.revision) != (
            _normalize_repo(audio_vae_source.repo),
            audio_vae_source.revision,
        ):
            raise ValueError(
                f"modular MiniMax-H3 checkpoint declares vae ({vae_source.repo!r}, "
                f"revision={vae_source.revision!r}) and audio_vae ({audio_vae_source.repo!r}, "
                f"revision={audio_vae_source.revision!r}) from different sources"
            )
    return vae_source or audio_vae_source


def resolve_modular_text_encoder_plan(
    model: str | None,
    revision: str | None,
    index: Mapping[str, object],
    *,
    model_root: Path | None = None,
) -> ModularSharedSourcePlan:
    """Resolve authoritative text_encoder/tokenizer/processor source before consulting local files.

    For remote Hub models, local cached files inside the returned snapshot are used
    only when the declared ``text_encoder`` identity matches ``(model, revision)``;
    an explicit external ``(repo, revision)`` always overrides warm-cache files.
    Local overrides of an external declaration are permitted only when the caller
    explicitly passed a local directory as ``model``.
    """
    te_source = resolve_modular_text_encoder_source(index)
    is_remote = model is not None and not Path(model).is_dir()

    if is_remote:
        assert model is not None
        if te_source is None or _normalize_repo(te_source.repo) == _normalize_repo(model):
            if te_source is not None and te_source.revision is not None and te_source.revision != revision:
                raise ValueError(
                    f"modular MiniMax-H3 checkpoint {model!r} pins text_encoder revision "
                    f"{te_source.revision!r}, which does not match requested revision {revision!r}"
                )
            parent_subdir = _resolve_same_repo_parent_subdir(
                index,
                components=("text_encoder", "tokenizer", "processor"),
                bundle_name="text_encoder",
            )
            prefix = f"{parent_subdir}/" if parent_subdir else ""
            return ModularSharedSourcePlan(
                external_source=None,
                parent_subdir=parent_subdir,
                allow_patterns=(
                    f"{prefix}text_encoder/**",
                    f"{prefix}tokenizer/**",
                    f"{prefix}processor/**",
                ),
            )
        return ModularSharedSourcePlan(
            external_source=te_source,
            parent_subdir="FL2VA",
            allow_patterns=("FL2VA/text_encoder/**", "FL2VA/tokenizer/**", "FL2VA/processor/**"),
        )

    local_root = model_root or (Path(model) if model is not None else None)
    if te_source is None:
        return ModularSharedSourcePlan(
            external_source=None,
            parent_subdir="",
            allow_patterns=("text_encoder/**", "tokenizer/**", "processor/**"),
        )
    tf_source = modular_component_source(index, "transformer")
    if tf_source is not None and _normalize_repo(te_source.repo) == _normalize_repo(tf_source.repo):
        if te_source.revision is not None and revision is not None and te_source.revision != revision:
            raise ValueError(
                f"modular MiniMax-H3 checkpoint at {model or local_root} pins text_encoder revision "
                f"{te_source.revision!r}, which does not match requested revision {revision!r}"
            )
        parent_subdir = _resolve_same_repo_parent_subdir(
            index,
            components=("text_encoder", "tokenizer", "processor"),
            bundle_name="text_encoder",
        )
        prefix = f"{parent_subdir}/" if parent_subdir else ""
        return ModularSharedSourcePlan(
            external_source=None,
            parent_subdir=parent_subdir,
            allow_patterns=(
                f"{prefix}text_encoder/**",
                f"{prefix}tokenizer/**",
                f"{prefix}processor/**",
            ),
        )
    if local_root is not None and (local_root / "text_encoder" / "config.json").is_file():
        return ModularSharedSourcePlan(
            external_source=None,
            parent_subdir="",
            allow_patterns=("text_encoder/**", "tokenizer/**", "processor/**"),
        )
    return ModularSharedSourcePlan(
        external_source=te_source,
        parent_subdir="FL2VA",
        allow_patterns=("FL2VA/text_encoder/**", "FL2VA/tokenizer/**", "FL2VA/processor/**"),
    )


def resolve_modular_vae_plan(
    model: str | None,
    revision: str | None,
    index: Mapping[str, object],
    *,
    model_root: Path | None = None,
) -> ModularSharedSourcePlan:
    """Resolve authoritative video/audio VAE source before consulting local files.

    Mirrors ``resolve_modular_text_encoder_plan``: remote Hub models honor an
    explicit external ``(repo, revision)`` regardless of warm-cache contents in
    the wrapper snapshot, and same-repo Hub VAEs strictly enforce their declared
    ``video_vae`` / ``FL2VA/video_vae`` layout across download and loading.
    """
    vae_source = resolve_modular_vae_source(index)
    is_remote = model is not None and not Path(model).is_dir()

    if is_remote:
        assert model is not None
        if vae_source is None or _normalize_repo(vae_source.repo) == _normalize_repo(model):
            if vae_source is not None and vae_source.revision is not None and vae_source.revision != revision:
                raise ValueError(
                    f"modular MiniMax-H3 checkpoint {model!r} pins vae revision "
                    f"{vae_source.revision!r}, which does not match requested revision {revision!r}"
                )
            parent_subdir = _resolve_same_repo_parent_subdir(
                index,
                components=("vae", "audio_vae"),
                bundle_name="vae",
            )
            prefix = f"{parent_subdir}/" if parent_subdir else ""
            return ModularSharedSourcePlan(
                external_source=None,
                parent_subdir=parent_subdir,
                allow_patterns=(f"{prefix}video_vae/**", f"{prefix}audio_vae/**"),
            )
        return ModularSharedSourcePlan(
            external_source=vae_source,
            parent_subdir="FL2VA",
            allow_patterns=("FL2VA/video_vae/**", "FL2VA/audio_vae/**"),
        )

    local_root = model_root or (Path(model) if model is not None else None)
    if vae_source is None:
        return ModularSharedSourcePlan(
            external_source=None,
            parent_subdir="",
            allow_patterns=("video_vae/**", "audio_vae/**"),
        )
    tf_source = modular_component_source(index, "transformer")
    if tf_source is not None and _normalize_repo(vae_source.repo) == _normalize_repo(tf_source.repo):
        if vae_source.revision is not None and revision is not None and vae_source.revision != revision:
            raise ValueError(
                f"modular MiniMax-H3 checkpoint at {model or local_root} pins vae revision "
                f"{vae_source.revision!r}, which does not match requested revision {revision!r}"
            )
        parent_subdir = _resolve_same_repo_parent_subdir(
            index,
            components=("vae", "audio_vae"),
            bundle_name="vae",
        )
        prefix = f"{parent_subdir}/" if parent_subdir else ""
        return ModularSharedSourcePlan(
            external_source=None,
            parent_subdir=parent_subdir,
            allow_patterns=(f"{prefix}video_vae/**", f"{prefix}audio_vae/**"),
        )
    if local_root is not None and (local_root / "video_vae").is_dir() and (local_root / "audio_vae").is_dir():
        return ModularSharedSourcePlan(
            external_source=None,
            parent_subdir="",
            allow_patterns=("video_vae/**", "audio_vae/**"),
        )
    return ModularSharedSourcePlan(
        external_source=vae_source,
        parent_subdir="FL2VA",
        allow_patterns=("FL2VA/video_vae/**", "FL2VA/audio_vae/**"),
    )


def _is_external_shared_modular_index(index: Mapping[str, object]) -> bool:
    """Return True for a derivative ``MiniMaxH3ModularPipeline`` with external shared components."""
    if index.get("_class_name") != "MiniMaxH3ModularPipeline":
        return False
    transformer = modular_component_source(index, "transformer")
    if transformer is None or _normalize_repo(transformer.repo) == _normalize_repo(FASTH3_BASE_MODEL):
        return False
    if isinstance(index.get("_minimax_h3"), Mapping):
        return True
    return any(
        (source := modular_component_source(index, component)) is not None
        and _normalize_repo(source.repo) != _normalize_repo(transformer.repo)
        for component in _SHARED_MODULAR_COMPONENTS
    )


def read_fasth3_contract(model: str, revision: str | None = None) -> dict[str, object]:
    path = Path(model)
    if path.is_dir():
        contract = path / "fastvideo_inference.json"
        return json.loads(contract.read_text()) if contract.is_file() else {}
    if model.startswith(_FASTH3_MODULAR_MODEL_PREFIX):
        return get_hf_file_to_dict("fastvideo_inference.json", model, revision=revision) or {}
    return {}


def fasth3_base_revision(contract: Mapping[str, object]) -> str:
    source = contract.get("base_model_revision", "")
    prefix = f"hf://{FASTH3_BASE_MODEL}@"
    if not isinstance(source, str) or not source.startswith(prefix) or not source[len(prefix) :]:
        raise ValueError("FastH3 Omni must pin a MiniMaxAI/MiniMax-H3 base_model_revision")
    return source[len(prefix) :]


def minimax_h3_transformer_subfolder(*, model: str | None, revision: str | None = None) -> str:
    if not model:
        return "transformer"
    contract = read_fasth3_contract(model, revision)
    if contract:
        return "transformer_ref" if contract.get("model_type") == "ref2va" else "transformer"
    if is_minimax_h3_modular(model, revision):
        index = read_minimax_h3_modular_index(model, revision)
        return resolve_modular_transformer_contract(
            model,
            revision,
            index,
            requested_partition="fl2va",
        ).subfolder
    return "transformer"


MINIMAX_H3_ENCODER_DOWNLOAD_PATTERNS = {
    partition: [
        f"{subdir}/text_encoder/**",
        f"{subdir}/video_vae/**",
        f"{subdir}/audio_vae/**",
    ]
    for partition, subdir in {"fl2va": "FL2VA", "ref2va": "Ref2VA"}.items()
}
MINIMAX_H3_ENCODER_DOWNLOAD_PATTERNS["combined"] = MINIMAX_H3_ENCODER_DOWNLOAD_PATTERNS["fl2va"]


def is_minimax_h3_modular(model: str, revision: str | None = None) -> bool:
    path = Path(model)
    if path.is_dir():
        # Native MiniMax-H3 snapshots can advertise the Diffusers modular
        # class and even ship ``modular_model_index.json`` while retaining the
        # legacy FL2VA / Ref2VA layout, so the partitions take precedence over
        # the marker files that FastH3 modular releases carry.
        if any((path / partition / "model_index.json").is_file() for partition in _NATIVE_PARTITIONS):
            return False
        if (path / "modular_model_index.json").is_file() or (path / "fastvideo_inference.json").is_file():
            return True
        if (path / "model_index.json").is_file():
            loaded = json.loads((path / "model_index.json").read_text(encoding="utf-8"))
            return isinstance(loaded, Mapping) and _is_external_shared_modular_index(loaded)
        return False
    if _looks_like_local_path(model) or model.rstrip("/").lower() == FASTH3_BASE_MODEL.lower():
        return False
    index = get_diffusion_model_index(model, revision=revision) or {}
    if model.startswith(_FASTH3_MODULAR_MODEL_PREFIX):
        return index.get("_class_name") == "MiniMaxH3ModularPipeline"
    return _is_external_shared_modular_index(index)


def resolve_minimax_h3_partition(
    model: str,
    task_type: str | None,
    *,
    auto_partition: str,
) -> str:
    task = str(task_type or "auto").lower()
    if task not in {"auto", "combined", "t2va", "fl2va", "ref2va"}:
        raise ValueError(
            f"MiniMax-H3 task_type must be one of auto, combined, t2va, fl2va, or ref2va; got {task_type!r}"
        )
    path = Path(model)
    if task == "auto" and path.is_dir() and path.name in {"FL2VA", "Ref2VA"}:
        return path.name.lower()
    if task in {"auto", "combined"}:
        return auto_partition
    return "ref2va" if task == "ref2va" else "fl2va"


def resolve_minimax_h3_encoder_model_root(
    model: str,
    revision: str | None,
    task_type: str | None,
) -> str:
    path = Path(model)
    partition = resolve_minimax_h3_partition(model, task_type, auto_partition="fl2va")
    modular = is_minimax_h3_modular(model, revision)
    if modular:
        contract = read_fasth3_contract(model, revision)
        if contract.get("model_type") == "ref2va":
            snapshot = download_weights_from_hf_specific(
                model_name_or_path=FASTH3_BASE_MODEL,
                cache_dir=None,
                allow_patterns=MINIMAX_H3_ENCODER_DOWNLOAD_PATTERNS["ref2va"],
                revision=fasth3_base_revision(contract),
                require_all=True,
            )
            return str(Path(snapshot) / "Ref2VA" / "text_encoder")
        if not is_fasth3_modular(model, revision):
            index = read_minimax_h3_modular_index(model, revision)
            te_plan = resolve_modular_text_encoder_plan(
                model,
                revision,
                index,
                model_root=path if path.is_dir() else None,
            )
            if te_plan.external_source is not None:
                snapshot = download_weights_from_hf_specific(
                    model_name_or_path=te_plan.external_source.repo,
                    cache_dir=None,
                    allow_patterns=MINIMAX_H3_ENCODER_DOWNLOAD_PATTERNS["fl2va"],
                    revision=te_plan.external_source.revision,
                    require_all=True,
                )
                return str(Path(snapshot) / te_plan.parent_subdir / "text_encoder")
            te_rel = Path(te_plan.parent_subdir) / "text_encoder" if te_plan.parent_subdir else Path("text_encoder")
            if path.is_dir():
                return str(path / te_rel)
            snapshot = download_weights_from_hf_specific(
                model_name_or_path=model,
                cache_dir=None,
                allow_patterns=[f"{te_rel.as_posix()}/**"],
                revision=revision,
                require_all=True,
            )
            return str(Path(snapshot) / te_rel)

    if path.is_dir():
        if path.name == "text_encoder" and (path / "config.json").is_file():
            return str(path)
        if modular:
            return str(path / "text_encoder")
        if path.name in {"FL2VA", "Ref2VA"}:
            path = path.parent
        subdir = "Ref2VA" if partition == "ref2va" else "FL2VA"
        return str(path / subdir / "text_encoder")
    snapshot = download_weights_from_hf_specific(
        model_name_or_path=model,
        cache_dir=None,
        allow_patterns=["text_encoder/**"] if modular else MINIMAX_H3_ENCODER_DOWNLOAD_PATTERNS[partition],
        revision=revision,
        require_all=True,
    )

    if modular:
        return str(Path(snapshot) / "text_encoder")
    subdir = "Ref2VA" if partition == "ref2va" else "FL2VA"
    return str(Path(snapshot) / subdir / "text_encoder")


resolve_minimax_h3_model_root = resolve_minimax_h3_encoder_model_root


__all__ = [
    "EVERWORLD_OMNI_TURBO_BASE_SCHEDULE",
    "EVERWORLD_OMNI_TURBO_MODEL_ID",
    "ModularComponentSource",
    "ModularSharedSourcePlan",
    "ModularTransformerContract",
    "is_fasth3_modular",
    "is_minimax_h3_modular",
    "modular_component_source",
    "read_minimax_h3_modular_index",
    "resolve_minimax_h3_encoder_model_root",
    "resolve_minimax_h3_model_root",
    "resolve_minimax_h3_partition",
    "resolve_modular_text_encoder_plan",
    "resolve_modular_text_encoder_source",
    "resolve_modular_transformer_contract",
    "resolve_modular_vae_plan",
    "resolve_modular_vae_source",
]
