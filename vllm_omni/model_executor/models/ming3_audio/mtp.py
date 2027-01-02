# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolve the Ming-3.0 audio MTP layer as a vLLM speculative drafter.

Ming-3.0-audio checkpoints store the Bailing-MoE-v3 text backbone, including
its ``num_nextn_predict_layers`` MTP layer, under ``text_config``. This is the
layout of the Bailing-v3 VL composite, which vLLM already maps to
``BailingMoeV3MTPModel``, but vLLM does not know the audio architecture.

The ``mtp`` speculator therefore presents the audio composite to vLLM under the
VL architecture name. Other methods, such as ``draft_model`` with a Ming-3.0
audio checkpoint as a standalone drafter, keep the audio architecture.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING

from transformers import PretrainedConfig
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

MING3_AUDIO_ARCHITECTURE = "BailingMoeV3AudioForConditionalGeneration"
BAILING_V3_VL_ARCHITECTURE = "BailingMoeV3VLForConditionalGeneration"

_upstream_draft_hf_overrides = MTPSpeculatorConfig.draft_hf_overrides.__func__


def override_as_bailing_v3_vl(
    override: Callable[[PretrainedConfig], PretrainedConfig],
    hf_config: PretrainedConfig,
) -> PretrainedConfig:
    """Apply ``override`` with the Ming-3.0 audio composite named as Bailing-v3 VL.

    Only the primary architecture is checked, as the upstream override also keys
    on ``architectures[0]``. The input config is not modified by the renaming.
    """
    architectures = getattr(hf_config, "architectures", None) or ()
    if MING3_AUDIO_ARCHITECTURE in architectures[:1]:
        hf_config = copy.deepcopy(hf_config)
        hf_config.architectures = [BAILING_V3_VL_ARCHITECTURE]
    return override(hf_config)


def mtp_draft_hf_overrides(
    cls: type[MTPSpeculatorConfig], spec: SpeculativeConfig
) -> Callable[[PretrainedConfig], PretrainedConfig]:
    """``MTPSpeculatorConfig.draft_hf_overrides`` with the Ming-3.0 audio case.

    The upstream transform runs on the renamed composite, so nested RoPE
    overrides still apply before the text config is extracted and callable
    overrides after it. A Transformers-backend draft is built from the target
    config as is, so it is returned unwrapped.

    The result is pickled to engine-core processes, so it is a
    ``functools.partial`` over a module-level function.
    """
    override = _upstream_draft_hf_overrides(cls, spec)
    if cls.transformers_backend_hf_overrides(spec) is not None:
        return override
    return functools.partial(override_as_bailing_v3_vl, override)


def apply_ming3_audio_mtp_patch() -> None:
    """Install :func:`mtp_draft_hf_overrides` on the ``mtp`` speculator."""
    MTPSpeculatorConfig.draft_hf_overrides = classmethod(mtp_draft_hf_overrides)
