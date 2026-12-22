# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Defaults of the platform attention / ring hooks: a platform without its own kernels keeps main's behavior."""

import pytest
import torch

from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_attention_hook_defaults_keep_the_generic_paths():
    assert OmniPlatform.get_attn_backend_impl_path("SAGE_ATTN_3") is None
    assert OmniPlatform.supports_ring_attention_backend("sage_attn") is False
    assert OmniPlatform.get_ring_attention_impl(torch.zeros(1, 4, 2, 8), None, object(), 0) is None
    assert OmniPlatform.supports_padded_ring_attention() is False
    assert OmniPlatform.get_ring_kv_comm(object()) is None
    assert OmniPlatform.release_ring_kv_comms() is None
    assert OmniPlatform.eager_device_communicator_init() is False
