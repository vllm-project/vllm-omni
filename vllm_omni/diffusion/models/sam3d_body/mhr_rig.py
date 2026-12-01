# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The MHR body rig that turns pose, shape and scale parameters into a posed mesh.

SAM 3D Body checkpoints ship Meta's Momentum Human Rig as a TorchScript archive,
``assets/mhr_model.pt``. The file is byte-identical to the one in the Apache-2.0
MHR release v1.2.2 (https://github.com/facebookresearch/MHR) and holds the
skeleton, blend shapes, pose correctives and skinning weights of the mesh at level of detail 1
(18439 vertices) together with their evaluation graph. ``MhrRig`` loads it
once, when the pipeline is built; the network evaluates it after every decoder
layer.

TorchScript archives are not plain weight files: ``torch.jit.load`` restores the
compiled graph stored in the archive (it cannot run arbitrary Python, unlike a
pickle). Serve checkpoints from sources you trust.
"""

from __future__ import annotations

import torch
from torch import nn


class MhrRig(nn.Module):
    """The TorchScript MHR rig as a frozen float32 module."""

    def __init__(self, path: str, device: torch.device | str | None = None):
        """Load the rig.

        Args:
            path: Path of the ``mhr_model.pt`` TorchScript archive.
            device: Device to load the rig's tensors onto.

        Raises:
            RuntimeError: The file is not a loadable TorchScript archive.
        """
        super().__init__()
        self.rig = torch.jit.load(path, map_location=device)
        for param in self.rig.parameters():
            param.requires_grad = False

    def forward(
        self, shape: torch.Tensor, model_params: torch.Tensor, expression: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pose the mesh.

        Args:
            shape: ``[B, 45]`` identity blend shape coefficients.
            model_params: ``[B, 204]`` rig parameters: translation, rotation,
                joint parameters and skeleton scales.
            expression: ``[B, 72]`` face expression coefficients.

        Returns:
            ``(vertices, skeleton_state)``: ``[B, 18439, 3]`` vertices in
            centimeters and ``[B, 127, 8]`` joint states (position in
            centimeters, quaternion, scale).
        """
        vertices, skeleton_state = self.rig(shape, model_params, expression)
        return vertices, skeleton_state
