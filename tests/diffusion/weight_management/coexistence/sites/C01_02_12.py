# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

ROW = "C01"
PR = "02-12"
SITES = (
    "vllm_omni/diffusion/models/magi2/pipeline_magi2.py::_validate_native_topology",
    "vllm_omni/diffusion/models/magi2/pipeline_magi2.py::_Magi2StagedComponent.__init__",
)
NEW_ROW = None
