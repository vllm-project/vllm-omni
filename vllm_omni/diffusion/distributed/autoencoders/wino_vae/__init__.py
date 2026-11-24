# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""WinoVae: a Wan VAE with fused norms, Winograd convolutions and frame buffers (bf16, CUDA).

:mod:`.entry` puts it behind a loaded diffusers ``AutoencoderKLWan`` as the ``wino`` VAE fast path.
"""
