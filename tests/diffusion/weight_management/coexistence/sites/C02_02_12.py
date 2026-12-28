# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

ROW = "C02"
PR = "02-12"
SITES = (
    "vllm_omni/diffusion/models/magi2/pipeline_magi2.py::Magi2Pipeline.__init__",
    "vllm_omni/diffusion/models/magi2/conditioning.py::Magi2Qwen35TextEncoder.__init__",
    "vllm_omni/diffusion/models/magi2/audio_decoder.py::Magi2AudioDecoder.__init__",
    "vllm_omni/diffusion/models/magi2/turbo_vae.py::Magi2TurboVAEDecoder.__init__",
    "vllm_omni/diffusion/models/magi2/modeling_magi2.py::Magi2PreviewTransformer.__init__",
    "vllm_omni/diffusion/models/magi2/layers/cuda/mh_moe.py::BF16Magi2MultiHeadMoE.__init__",
    "vllm_omni/diffusion/models/lance/pipeline_lance.py::LancePipeline.__init__",
    "vllm_omni/diffusion/models/lance/wan_vae.py::LanceWanVAE._ensure_built",
)
NEW_ROW = None
