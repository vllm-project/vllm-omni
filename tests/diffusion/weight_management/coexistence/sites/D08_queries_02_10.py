# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

ROW = "D08"
PR = "02-10"
SITES = (
    "vllm_omni/diffusion/weight_management/components.py::catalog",
    "vllm_omni/diffusion/weight_management/components.py::component_paths",
    "vllm_omni/diffusion/weight_management/components.py::lora_target_paths",
    "vllm_omni/diffusion/weight_management/components.py::fully_resident",
    "vllm_omni/diffusion/registry.py::initialize_model",
    "vllm_omni/diffusion/registry.py::_apply_sequence_parallel_if_enabled",
)
