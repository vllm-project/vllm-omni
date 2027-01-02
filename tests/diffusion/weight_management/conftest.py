# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest


@pytest.fixture
def unified():
    from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        yield owner
    finally:
        clear_process_weight_backend(owner=owner)
