# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax H3 checkpoint resolution for the AR text-encoder stage."""

import json
from collections.abc import Mapping
from pathlib import Path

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
) -> tuple[str, str | None, str | None] | None:
    """Return ``(repo_id, subfolder, revision)`` for a Diffusers modular index entry, or ``None``."""
    entry = index.get(component)
    if not isinstance(entry, list) or len(entry) < 3 or not isinstance(entry[2], Mapping):
        return None
    repo = entry[2].get("pretrained_model_name_or_path")
    if not isinstance(repo, str) or not repo:
        return None
    subfolder = entry[2].get("subfolder")
    revision = entry[2].get("revision")
    return (
        repo,
        subfolder if isinstance(subfolder, str) and subfolder else None,
        revision if isinstance(revision, str) and revision else None,
    )


def _is_external_shared_modular_index(index: Mapping[str, object]) -> bool:
    """Return True for a derivative ``MiniMaxH3ModularPipeline`` with external shared components."""
    if index.get("_class_name") != "MiniMaxH3ModularPipeline":
        return False
    transformer = modular_component_source(index, "transformer")
    if transformer is None or transformer[0].rstrip("/").lower() == FASTH3_BASE_MODEL.lower():
        return False
    if isinstance(index.get("_minimax_h3"), Mapping):
        return True
    return any(
        (source := modular_component_source(index, component)) is not None
        and source[0].rstrip("/").lower() != transformer[0].rstrip("/").lower()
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
    contract = read_fasth3_contract(model or "", revision)
    return "transformer_ref" if contract.get("model_type") == "ref2va" else "transformer"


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
        if not is_fasth3_modular(model, revision) and not (
            path.is_dir() and (path / "text_encoder" / "config.json").is_file()
        ):
            index = read_minimax_h3_modular_index(model, revision)
            te_source = modular_component_source(index, "text_encoder")
            if te_source is not None and te_source[0].rstrip("/").lower() != model.rstrip("/").lower():
                snapshot = download_weights_from_hf_specific(
                    model_name_or_path=te_source[0],
                    cache_dir=None,
                    allow_patterns=MINIMAX_H3_ENCODER_DOWNLOAD_PATTERNS["fl2va"],
                    revision=te_source[2],
                    require_all=True,
                )
                return str(Path(snapshot) / "FL2VA" / "text_encoder")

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
    "is_fasth3_modular",
    "is_minimax_h3_modular",
    "modular_component_source",
    "read_minimax_h3_modular_index",
    "resolve_minimax_h3_encoder_model_root",
    "resolve_minimax_h3_model_root",
    "resolve_minimax_h3_partition",
]
