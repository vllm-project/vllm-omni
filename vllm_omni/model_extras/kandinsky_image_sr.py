# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Request fields of the Kandinsky ImageSR 2.0 pipeline.

The shared examples (``--extra-args``) and the OpenAI chat API's ``extra_body`` forward these fields to
``OmniDiffusionSamplingParams.extra_args``: the scale (1, 2 or 4), the calibrated creativity 0..8 or a raw baked
timestep, and the low-quality tile overlap in (0, 0.5]. ``n`` is the chat request's standard field. The chat API
drops it for diffusion models unless they declare it, and the pre-process rejects any ``n`` other than 1.
"""

from __future__ import annotations

KANDINSKY_IMAGE_SR_EXTRA_BODY_PARAMS = frozenset({"upscale_factor", "creativity", "one_step_t", "overlap", "n"})
