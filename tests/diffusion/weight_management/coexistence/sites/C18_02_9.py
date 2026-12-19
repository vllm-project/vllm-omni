# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

ROW = "C18"
PR = "02-9"
SITES = (
    "vllm_omni/diffusion/models/diffusers_adapter/pipeline_diffusers_adapter.py"
    "::DiffusersAdapterPipeline._raise_unsupported_features",
)
