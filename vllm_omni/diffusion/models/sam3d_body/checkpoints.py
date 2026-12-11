# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The released SAM 3D Body checkpoints and how to recognize them.

The Hub repositories ship a PyTorch state dict (``model.ckpt``), a training
config (``model_config.yaml``) and the MHR body rig (``assets/mhr_model.pt``),
but no Hugging Face or Diffusers config, so ``is_sam3d_body_checkpoint``
recognizes them by repository id or by that file layout.

``HUB_REPOSITORIES`` lists the official repositories, which are gated, and
the ungated copies by ``jetjodh``, whose checkpoint, config, rig asset and
license have the same sizes and git blob ids as the official files and which
can be downloaded without an access token. All of them are under the SAM
License. Only the DINOv3-H+ checkpoint is implemented; the ViT-H repositories
are listed so that serving one fails with a clear message from the pipeline
instead of "no config".

This module has no torch dependency so the config resolver can import it
cheaply.
"""

from __future__ import annotations

import os

CHECKPOINT_FILE = "model.ckpt"
CONFIG_FILE = "model_config.yaml"
MHR_ASSET = "assets/mhr_model.pt"

HUB_REPOSITORIES = (
    "facebook/sam-3d-body-dinov3",
    "facebook/sam-3d-body-vith",
    "jetjodh/sam-3d-body-dinov3",
    "jetjodh/sam-3d-body-vith",
)


def is_sam3d_body_checkpoint(model: str) -> bool:
    """Tell whether a model id or local directory is a SAM 3D Body checkpoint.

    Args:
        model: A Hub repository id (case-insensitive, a trailing slash is
            ignored) or a local directory.

    Returns:
        True for the repositories in ``HUB_REPOSITORIES`` and for a directory
        that holds the state dict, the config and the rig asset.
    """
    normalized = str(model).strip().rstrip("/")
    if normalized.lower() in HUB_REPOSITORIES:
        return True
    return os.path.isdir(normalized) and all(
        os.path.isfile(os.path.join(normalized, name)) for name in (CHECKPOINT_FILE, CONFIG_FILE, MHR_ASSET)
    )
