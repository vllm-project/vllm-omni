# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SAM 3D Body: 3D human bodies from person boxes.

``Sam3DBodyPipeline`` is exported lazily, so that the config resolver can
import ``.checkpoints`` and the API server ``.inputs`` and ``.payload`` without
the pipeline's dependencies.

The network code in ``sam_licensed/`` is derived from Meta's reference
implementation and is under the SAM License, not Apache-2.0; see
``sam_licensed/NOTICE``.
"""

from __future__ import annotations

__all__ = ["Sam3DBodyPipeline"]


def __getattr__(name: str) -> type:
    """Import and return ``Sam3DBodyPipeline`` on first access.

    Raises:
        AttributeError: ``name`` is not ``Sam3DBodyPipeline``.
    """
    if name == "Sam3DBodyPipeline":
        from .pipeline_sam3d_body import Sam3DBodyPipeline

        return Sam3DBodyPipeline
    raise AttributeError(name)
