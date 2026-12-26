# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The thinker checkpoint of a Sophon-Realtime v2 package.

The package keeps the speech model in ``thinker/`` and the picture reader in ``vision/`` (``visual.safetensors``, a
Qwen3.5 ``config.json`` over the thinker's weights, and the audio path's configs in ``vision/audio/``). The thinker
stage loads the two laid over each other: a folder of links to ``thinker/`` with ``vision/`` on top, made once in
vLLM's cache. Nothing is copied.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from vllm import envs

THINKER, VISION = "thinker", "vision"
# The packages this process has laid out, newest last
LOADED: list[Path] = []


def package_root(model: str, revision: str | None) -> Path:
    """The package as a local folder: the model itself, or its Hub snapshot of the files the thinker needs."""
    if Path(model).is_dir():
        return Path(model)
    if Path(model).is_absolute() or model.startswith(("./", "../", "~")) or "://" in model:
        raise FileNotFoundError(f"Sophon-Realtime v2 package folder does not exist: {model}")
    from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

    return Path(
        download_weights_from_hf_specific(
            model_name_or_path=model,
            cache_dir=None,
            allow_patterns=["config.json", f"{THINKER}/**", f"{VISION}/**", "prompts/**"],
            revision=revision,
            require_all=True,
        )
    )


def overlay(root: Path, cache: Path) -> Path:
    """Links to thinker/ with vision/ laid on top, in a folder named after the package's real path."""
    thinker, vision = root / THINKER, root / VISION
    if not (vision / "config.json").is_file():
        raise FileNotFoundError(f"{vision} has no config.json; Sophon-Realtime v2 needs the vision/ folder")
    key = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    target = cache / key / THINKER
    target.mkdir(parents=True, exist_ok=True)
    package = cache / key / "package"
    if not package.is_symlink():
        package.symlink_to(root.resolve())
    wanted = {path.name: path for path in thinker.iterdir()}
    wanted.update({path.name: path for path in vision.iterdir()})
    for name, source in wanted.items():
        link = target / name
        if link.is_symlink() and os.readlink(link) == str(source.resolve()):
            continue
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(source.resolve())
    for link in target.iterdir():
        if link.name not in wanted and link.is_symlink():
            link.unlink()
    return target


def cache_root() -> Path:
    return Path(envs.VLLM_CACHE_ROOT) / "sophon_realtime_v2"


def resolve_thinker_checkpoint(model: str, revision: str | None, task_type: str | None) -> str:
    del task_type
    root = package_root(model, revision)
    LOADED.append(root)
    return str(overlay(root, cache_root()))


def current_package() -> Path:
    """The package this server runs: the one laid out in this process, else the newest laid out in the cache."""
    if LOADED:
        return LOADED[-1]
    links = sorted(cache_root().glob("*/package"), key=lambda link: link.lstat().st_mtime)
    if not links:
        raise RuntimeError("no Sophon-Realtime v2 package has been loaded")
    return links[-1].resolve()
