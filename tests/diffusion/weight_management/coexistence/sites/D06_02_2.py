# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register both transformer eager-initialization gates for RFC02-2."""

from tests.diffusion.weight_management.coexistence.registry import CoexistenceRow

ROW = "D06"
PR = "02-2"
SITES = (
    "vllm_omni/diffusion/models/utils.py::create_transformers_model",
    "vllm_omni/diffusion/models/utils.py::create_transformers_model_with_vllm_linears",
)
NEW_ROW = CoexistenceRow(
    "D06", "Transformers structure-only eager-initialization gates", "02", "Retain construction-context dispatch"
)
