# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set(OMNI_FA_EXAMPLE "23_flash_attention_infer")
set(OMNI_FA_SOURCE "fai_kernel.cpp")
set(OMNI_ARCH_OPTIONS
    "SHELL:-mllvm -cce-aicore-record-overflow=true"
    "SHELL:-mllvm -cce-aicore-dcci-insert-for-scalar=false")
