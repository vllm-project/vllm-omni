# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The released Depth Anything 3 any-view checkpoints and how to recognize them.

The Hub repositories ship ``model.safetensors`` and a ``config.json`` that is
neither a Transformers nor a Diffusers config; its ``model_name`` names the
model. ``resolve_variant`` maps a Hub id or a local directory to that name.
This module has no torch dependency so the config resolver can import it
cheaply.

``VARIANTS`` lists the any-view models. ``da3metric-large``, ``da3mono-large``
and ``da3nested-giant-large`` use other heads or nest two networks and are not
served. ``HUB_CHECKPOINTS`` maps each served Hub repository to its
``model_name``. Small and Base weights are Apache-2.0; Large and Giant are
CC-BY-NC-4.0, except that the DA3-LARGE-1.1 model card says Apache-2.0 while
the upstream README lists CC-BY-NC-4.0.
"""

from __future__ import annotations

import json
import os

VARIANTS = ("da3-small", "da3-base", "da3-large", "da3-giant")
CHECKPOINT_FILE = "model.safetensors"

HUB_CHECKPOINTS = {
    "depth-anything/DA3-SMALL": "da3-small",
    "depth-anything/DA3-BASE": "da3-base",
    "depth-anything/DA3-LARGE": "da3-large",
    "depth-anything/DA3-LARGE-1.1": "da3-large",
    "depth-anything/DA3-GIANT": "da3-giant",
    "depth-anything/DA3-GIANT-1.1": "da3-giant",
}


def resolve_variant(model: str) -> str | None:
    """Name the any-view model a Hub id or local directory holds.

    Args:
        model: A Hub repository id (matched case-insensitively against
            ``HUB_CHECKPOINTS``) or a directory holding ``config.json`` and
            ``model.safetensors``.

    Returns:
        One of ``VARIANTS``, or ``None`` when ``model`` is not an any-view
        checkpoint, including when its ``config.json`` is unreadable.
    """
    normalized = str(model).strip().rstrip("/")
    for repo, variant in HUB_CHECKPOINTS.items():
        if normalized.lower() == repo.lower():
            return variant
    config_path = os.path.join(normalized, "config.json")
    if not os.path.isfile(config_path) or not os.path.isfile(os.path.join(normalized, CHECKPOINT_FILE)):
        return None
    try:
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return None
    variant = config.get("model_name") if isinstance(config, dict) else None
    return variant if variant in VARIANTS else None
