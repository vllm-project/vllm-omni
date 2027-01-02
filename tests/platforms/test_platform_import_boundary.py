# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Import-boundary tests for the in-tree platform ownership rule (RFC #6691).

Two rules, checked statically over the ``vllm_omni`` source tree:

* **Neutral code stays neutral.** A module outside ``vllm_omni/platforms/<backend>/``
  never imports a concrete ``vllm_omni.platforms.<backend>`` module, at any nesting
  depth. Neutral code selects backend behavior through ``current_omni_platform``,
  a semantic capability, or a registry / qualified-name hook owned by the platform.
* **Platform classes import lazily.** Importing ``vllm_omni.platforms.<backend>`` or
  its ``platform`` module must not eagerly pull in model, layer, operator,
  attention, quantization, or connector implementation bodies, whether they live
  under the platform tree or with a consumer subsystem. A platform hook may still
  import such code inside a function when it registers or selects it.

Existing violations are recorded in exact, named allowlists below. An allowlist
can only shrink: a new violation fails the test, and so does an entry whose debt
has already been paid. Each entry names the migration that retires it, or
records that no RFC #6691 group covers it yet.

The subprocess test at the end covers the runtime side of the same contract:
the platform detector and neutral connector code import with every optional
hardware SDK blocked.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "vllm_omni"
PLATFORMS_ROOT = SRC_ROOT / "platforms"
PLATFORMS_PACKAGE = "vllm_omni.platforms"

# Backends are the directories under ``vllm_omni/platforms/`` that ship a ``platform.py``.
BACKENDS: tuple[str, ...] = tuple(
    sorted(entry.name for entry in PLATFORMS_ROOT.iterdir() if entry.is_dir() and (entry / "platform.py").is_file())
)

# Implementation trees under ``platforms/<backend>/`` that RFC #6691 R4 names as
# migration debt: model patches, layers, quantization, and connector bodies.
PLATFORM_IMPLEMENTATION_SUBTREES: tuple[str, ...] = ("models", "layers", "quant", "omni_connectors")

# Consumer-owned implementation subsystems a platform class must not import eagerly.
CONSUMER_IMPLEMENTATION_PREFIXES: tuple[str, ...] = (
    "vllm_omni.model_executor.models",
    "vllm_omni.model_executor.layers",
    "vllm_omni.diffusion.models",
    "vllm_omni.diffusion.layers",
    "vllm_omni.diffusion.attention.backends",
    "vllm_omni.quantization",
    "vllm_omni.diffusion.quantization",
    "vllm_omni.distributed.omni_connectors",
)

# Registries a platform class may import eagerly: they carry names, not implementations.
ACCEPTED_REGISTRY_MODULES: frozenset[str] = frozenset({"vllm_omni.diffusion.attention.backends.registry"})

# Rule A debt: (neutral module, concrete platform module it imports) -> the migration that
# retires it, or a note that no RFC #6691 group covers it yet.
NEUTRAL_IMPORT_ALLOWLIST: dict[tuple[str, str], str] = {
    (
        "vllm_omni.diffusion.attention.backends.flash_attn",
        "vllm_omni.platforms.npu.quant.kv_quant_npu",
    ): "NPU group 2: move kv_quant_npu (fused attention, not checkpoint quantization) to the NPU attention backend owner",
    (
        "vllm_omni.diffusion.distributed.parallel_state",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #10352): the Ulysses HCCL overlap check asks platforms.npu.is_a5 for the SoC; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.layers.fused_qk_norm_rope",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #12352): the MindIE-SD Eagle head-partition probe asks platforms.npu.is_a5 for the SoC; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.cosyvoice3_audio.cosyvoice3_dit",
        "vllm_omni.platforms.npu.models.cosyvoice3_graph",
    ): "NPU group 1 (new module from #9619): move the CosyVoice3 NPUGraph capture next to its CosyVoice3 consumers",
    (
        "vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_transformer",
        "vllm_omni.platforms.npu.platform",
    ): "Not covered by an RFC #6691 group (new in #11867): the HunyuanImage3 MoE gate calls platforms.npu.platform.get_modelslim_layer_quant_type to keep a W8A8_MXFP8 gate quantized; serve the ModelSlim per-layer lookup through a platform hook instead",
    (
        "vllm_omni.diffusion.models.magi2.layers.npu.mh_moe",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #13235): the MAGI-2 NPU multi-head MoE imports platforms.npu.is_a5 at module level; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.magi2.layers.npu.mhc",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #12777): the MAGI-2 NPU mHC path imports platforms.npu.is_a5 at module level; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.magi2.layers.npu.mhc_kernels",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #13235): the MAGI-2 NPU mHC Triton kernels import platforms.npu.is_a5 at module level; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.magi2.layers.npu.norm_rope",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #12328): the MAGI-2 NPU fused QKV post-processing imports platforms.npu.is_a5 at module level to gate its Triton path; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.magi2.layers.npu.turbo_vae_norm",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #13254): the MAGI-2 TurboVAE RMSNorm fast path imports platforms.npu.is_a5 at module level; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.magi2.pipeline",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #13235): the MAGI-2 RainFusion check asks platforms.npu.is_a5 for the SoC to validate the precision mode; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.minimax_h3.ops.vae",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #10297): the MiniMax H3 VAE operator install imports platforms.npu.is_a5 at module level; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image",
        "vllm_omni.platforms.npu._310p",
    ): "Not covered by an RFC #6691 group (new in #11379): the MiniMax-H3-Image pipeline asks platforms.npu._310p.is_310p for the SoC to skip the NPU attention on 310P; expose the 310P check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image",
        "vllm_omni.platforms.npu.models.minimax_h3_image_kernels",
    ): "NPU group 1 (new module from #11379): move the MiniMax-H3-Image NPU attention and DiT weight preparation out of platforms/npu/models to the minimax_h3 consumer package",
    (
        "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image",
        "vllm_omni.platforms.npu.models.minimax_h3_image_vae",
    ): "NPU group 1 (new module from #11379): move the MiniMax-H3-Image Triton VAE tile assembly out of platforms/npu/models to the minimax_h3 consumer package",
    (
        "vllm_omni.diffusion.models.minimax_h3.vae_mxfp8",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #10298): the MiniMax H3 VAE MXFP8 gate imports platforms.npu.is_a5 at module level; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.vidu_s3.kernels.fused",
        "vllm_omni.platforms.npu.models.vidu_s3",
    ): "NPU group 1 (consumer moved here by #12722, module from #11831): move the Vidu S3 Ascend kernel and layout adapters out of platforms/npu/models to the vidu_s3 consumer package",
    (
        "vllm_omni.diffusion.models.vidu_s3.kernels.gemm",
        "vllm_omni.platforms.npu.models.vidu_s3",
    ): "NPU group 1 (new module from #11831): move the Vidu S3 Ascend kernel and layout adapters out of platforms/npu/models to the vidu_s3 consumer package",
    (
        "vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm",
        "vllm_omni.platforms.npu.models.vidu_s3",
    ): "NPU group 1 (new module from #11831): move the Vidu S3 Ascend kernel and layout adapters out of platforms/npu/models to the vidu_s3 consumer package",
    (
        "vllm_omni.diffusion.models.vidu_s3.kernels.rope",
        "vllm_omni.platforms.npu.models.vidu_s3",
    ): "NPU group 1 (new module from #11831): move the Vidu S3 Ascend kernel and layout adapters out of platforms/npu/models to the vidu_s3 consumer package",
    (
        "vllm_omni.diffusion.models.vidu_s3.kernels.shuffle_weighted_sum",
        "vllm_omni.platforms.npu.models.vidu_s3",
    ): "NPU group 1 (new module from #11831): move the Vidu S3 Ascend kernel and layout adapters out of platforms/npu/models to the vidu_s3 consumer package",
    (
        "vllm_omni.diffusion.models.vidu_s3.layers",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #12043): the Vidu S3 online MXFP8 validation asks platforms.npu.is_a5 for the SoC; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.vidu_s3.layers",
        "vllm_omni.platforms.npu.models.vidu_s3",
    ): "NPU group 1 (new consumer from #12043, module from #11831): move the Vidu S3 Ascend kernel and layout adapters out of platforms/npu/models to the vidu_s3 consumer package",
    (
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3",
        "vllm_omni.platforms.npu",
    ): "Not covered by an RFC #6691 group (new in #12362): the Vidu S3 avatar audio loader asks platforms.npu.is_a5 whether to run DAC encoding on the NPU; expose the A5 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3",
        "vllm_omni.platforms.npu.models.vidu_s3",
    ): "NPU group 1 (new module from #11831): move the Vidu S3 Ascend kernel and layout adapters out of platforms/npu/models to the vidu_s3 consumer package",
    (
        "vllm_omni.distributed.omni_connectors",
        "vllm_omni.platforms.npu.omni_connectors.yuanrong_transfer_engine_connector",
    ): "NPU group 3 / rollout step 9: make distributed/omni_connectors the canonical Yuanrong connector home",
    (
        "vllm_omni.distributed.omni_connectors.connectors.yuanrong_transfer_engine_connector",
        "vllm_omni.platforms.npu.omni_connectors.yuanrong_transfer_engine_connector",
    ): "NPU group 3 / rollout step 9: this re-export points the wrong way (consumer path -> platform path)",
    (
        "vllm_omni.distributed.omni_connectors.factory",
        "vllm_omni.platforms.npu.omni_connectors",
    ): "NPU group 3 / rollout step 9: the connector factory should resolve the consumer-owned module",
    (
        "vllm_omni.model_executor.models.common.qwen3_code_predictor",
        "vllm_omni.platforms.npu.layers.predictor_rope_cache",
    ): "NPU group 2 (new module from #9068): move the code-predictor fused RoPE and KV-store kernel out of platforms/npu/layers to the owner of the shared Qwen3 code predictor",
    (
        "vllm_omni.model_executor.models.cosyvoice3.code2wav_core.cfm",
        "vllm_omni.platforms.npu.models.cosyvoice3_graph",
    ): "NPU group 1 (new module from #9619): move the CosyVoice3 NPUGraph capture next to its CosyVoice3 consumers",
    (
        "vllm_omni.model_executor.models.cosyvoice3.cosyvoice3_code2wav",
        "vllm_omni.platforms.npu.models.cosyvoice3_graph",
    ): "NPU group 1 (new module from #9619): move the CosyVoice3 NPUGraph capture next to its CosyVoice3 consumers",
    (
        "vllm_omni.model_executor.models.fish_omni.fish_omni_model",
        "vllm_omni.platforms.npu.models.fish_omni",
    ): "NPU group 1 (new consumer from #9106): move the Drama 3 NPU eager QK-RoPE install next to the fish_omni consumer package",
    (
        "vllm_omni.model_executor.models.fish_omni.model_state",
        "vllm_omni.platforms.npu.models.fish_omni_model_state",
    ): "NPU group 1 (new module from #9106): fish_omni_model_state is the Drama 3 single-consumer NPU model state the RFC moves to the fish_omni package",
    (
        "vllm_omni.model_executor.models.fish_omni.quantization",
        "vllm_omni.platforms.npu.quant.fish_omni",
    ): "Quant-provider follow-up (RFC step 9; new module from #9106): the Drama 3 NPU quant method belongs with the quantization provider work, not platforms/npu/quant",
    (
        "vllm_omni.model_executor.models.lfm3_omni.model",
        "vllm_omni.platforms.npu.graph_tools",
    ): "NPU group 1 (new consumer from #9827): graph_tools is now shared by MiniCPM-o, LFM3, MOSS-TTS and VoxCPM2, so it needs a neutral owner rather than one model package",
    (
        "vllm_omni.model_executor.models.minicpmo_4_5.code2wav.flow_encoder_graph",
        "vllm_omni.platforms.npu.graph_tools",
    ): "NPU group 1 (new consumers from #8515): graph_tools is now shared by MiniCPM-o, LFM3, MOSS-TTS and VoxCPM2, so it needs a neutral owner rather than one model package",
    (
        "vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs",
        "vllm_omni.platforms.npu.models.step_audio2_token2wav",
    ): "NPU group 1 (new consumer from #8735): move the StepAudio2/CosyVoice NPU adaptation next to the StepAudio2 consumer package",
    (
        "vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav",
        "vllm_omni.platforms.npu.graph_tools",
    ): "NPU group 1 (new consumer from #10595): graph_tools is now shared by MiniCPM-o, LFM3, MOSS-TTS and VoxCPM2, so it needs a neutral owner rather than one model package",
    (
        "vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav",
        "vllm_omni.platforms.npu.models.step_audio2_token2wav",
    ): "NPU group 1: move the StepAudio2/CosyVoice NPU adaptation next to the StepAudio2 consumer package",
    (
        "vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav",
        "vllm_omni.platforms.npu.models.cosyvoice2_dit_attn",
    ): "NPU group 1 (new import from #8908): move the CosyVoice2 DiT NPU attention mask helper next to its MiniCPM-o consumer",
    (
        "vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav",
        "vllm_omni.platforms.npu.models.minicpmo_fused",
    ): "NPU group 1 (new module from #8908): minicpmo_fused is the MiniCPM-o single-consumer fused CFM DiT body the RFC moves to the MiniCPM-o package",
    (
        "vllm_omni.model_executor.models.minicpmo_4_5.config",
        "vllm_omni.platforms.npu.ascend_warmup_patch",
    ): "Not covered by an RFC #6691 group (new in #11743): the MiniCPM-o duplex placement check reads the SoC name through the private _probe_soc_name in platforms/npu; expose the 910B1 check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.model_executor.models.minicpmo_4_5.encoder_graph",
        "vllm_omni.platforms.npu.graph_tools",
    ): "NPU group 1 (new consumers from #8515): graph_tools is now shared by MiniCPM-o, LFM3, MOSS-TTS and VoxCPM2, so it needs a neutral owner rather than one model package",
    (
        "vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni",
        "vllm_omni.platforms.npu.models.minicpmo_dspark_sampler",
    ): "NPU group 1 (new module from #11550): move the MiniCPM-o MRv2 DSpark NPU rejection sampler next to the MiniCPM-o consumer package",
    (
        "vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni",
        "vllm_omni.platforms.npu.models.minicpmo_visual_precision",
    ): "NPU group 1 (new module from #10595): move the MiniCPM-o Thinker BF16 visual-prefill linear method next to the MiniCPM-o consumer package",
    (
        "vllm_omni.model_executor.models.minicpmo_5_5.code2wav",
        "vllm_omni.platforms.npu.models.minicpmo_4_5_code2wav",
    ): "NPU group 1 (new consumer from #13228, module from #5604): move the MiniCPM-o Code2Wav NPUGraph runtime preparation next to the MiniCPM-o consumer packages",
    (
        "vllm_omni.model_executor.models.minicpmo_5_5.code2wav",
        "vllm_omni.platforms.npu.models.minicpmo_5_5_code2wav",
    ): "NPU group 1 (new module from #13228): move the MiniCPM-o 5.5 causal Flow NPUGraph replay next to the minicpmo_5_5 consumer package",
    (
        "vllm_omni.model_executor.models.minicpmo_5_5.thinker",
        "vllm_omni.platforms.npu.models.minicpmo_5_5_model_state",
    ): "NPU group 1 (new module from #13228): move the MiniCPM-o 5.5 NPU model state next to the minicpmo_5_5 consumer package",
    (
        "vllm_omni.model_executor.models.moss_tts.modeling_moss_tts_codec",
        "vllm_omni.platforms.npu.models.moss_tts_streaming_decode_wrapper",
    ): "NPU group 1 (added after the RFC inventory): move the MOSS-TTS NPU graph wrapper to the moss_tts package",
    (
        "vllm_omni.model_executor.models.moss_tts.modeling_moss_tts_talker",
        "vllm_omni.platforms.npu.models.moss_tts_local_model_state",
    ): "NPU group 1 (new module from #9953): move the MOSS-TTS-Local NPU model state next to the moss_tts consumer package",
    (
        "vllm_omni.model_executor.models.moss_tts.reference_encoder",
        "vllm_omni.platforms.npu.graph_tools",
    ): "NPU group 1 (new consumer from #9271): graph_tools is now shared by MiniCPM-o, LFM3, MOSS-TTS and VoxCPM2, so it needs a neutral owner rather than one model package",
    (
        "vllm_omni.model_executor.models.moss_tts.reference_encoder",
        "vllm_omni.platforms.npu.models.moss_tts_reference_encoder_graphs",
    ): "NPU group 1 (new module from #9271): move the MOSS-TTS reference-encoder ACLGraph capture to the moss_tts package",
    (
        "vllm_omni.model_executor.models.qwen3_omni.qwen3_omni",
        "vllm_omni.platforms.npu.models.code2wav_graph",
    ): "NPU group 1 (new module from #9910): move the Qwen3-Omni NPU Code2Wav graph next to the qwen3_omni consumer package",
    (
        "vllm_omni.model_executor.models.qwen3_omni.qwen3_omni",
        "vllm_omni.platforms.npu.models.qwen3_omni_model_state",
    ): "NPU group 1 (new module from #9910): move the Qwen3-Omni NPU model state next to the qwen3_omni consumer package",
    (
        "vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav",
        "vllm_omni.platforms.npu.models.code2wav_graph",
    ): "NPU group 1 (new module from #9910): move the Qwen3-Omni NPU Code2Wav graph next to the qwen3_omni consumer package",
    (
        "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code_predictor_vllm",
        "vllm_omni.platforms.npu.layers.code_predictor_sampling",
    ): "NPU group 2 (new module from #9068): move the fused top-k Gumbel sampling kernel out of platforms/npu/layers, next to the Qwen3-TTS code predictor's own code_predictor_sampling",
    (
        "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code_predictor_vllm",
        "vllm_omni.platforms.npu.layers.predictor_frame_graph",
    ): "NPU group 1 (new module from #9068, under platforms/npu/layers): move the Qwen3-TTS predictor frame NPUGraph capture to the Qwen3-TTS consumer package",
    (
        "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker",
        "vllm_omni.platforms.npu.layers.mimi_encoder_graph",
    ): "NPU group 1 (new module from #12480, under platforms/npu/layers): move the Mimi encoder NPUGraph capture next to the Qwen3-TTS package's own CUDA mimi_encoder_graph",
    (
        "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker",
        "vllm_omni.platforms.npu.models.qwen3_tts",
    ): "NPU group 1 (new consumer import from #10707): the Talker now applies the Qwen3-TTS NPU patches itself; move the patch bodies to the Qwen3-TTS consumer package",
    (
        "vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav",
        "vllm_omni.platforms.npu.models.step_audio2_token2wav",
    ): "NPU group 1: move the StepAudio2 token2wav NPU patch body to the StepAudio2 consumer package",
    (
        "vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker",
        "vllm_omni.platforms.npu.graph_tools",
    ): "NPU group 1 (new consumer from #8312): graph_tools is now shared by MiniCPM-o, LFM3, MOSS-TTS and VoxCPM2, so it needs a neutral owner rather than one model package",
    (
        "vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker",
        "vllm_omni.platforms.npu.models.voxcpm2_model_state",
    ): "NPU group 1 (new module from #9507): move the VoxCPM2 NPU model state next to the voxcpm2 consumer package",
    (
        "vllm_omni.platforms",
        "vllm_omni.platforms.xpu",
    ): "XPU housekeeping: the detector sets XPUOmniPlatform.dist_backend during detection instead of in the platform's own setup",
    (
        "vllm_omni.quantization.int8_config",
        "vllm_omni.platforms.npu._310p",
    ): "Not covered by an RFC #6691 group (new in #11063): the diffusion INT8 config asks platforms.npu._310p.is_310p for the SoC to select the 310P FP16 path; expose the 310P check as a semantic capability on the platform interface instead",
    (
        "vllm_omni.quantization.int8_config",
        "vllm_omni.platforms.npu.layers.moe.online_moe",
    ): "Quant-provider follow-up (RFC step 9; new module from #11496): the Ascend online MoE quant method belongs with the quantization provider work, not platforms/npu/layers/moe",
    (
        "vllm_omni.quantization.mxfp8_config",
        "vllm_omni.platforms.npu.layers.moe.online_moe",
    ): "Quant-provider follow-up (RFC step 9; new module from #11496): the Ascend online MoE quant method belongs with the quantization provider work, not platforms/npu/layers/moe",
    (
        "vllm_omni.quantization.npu_int",
        "vllm_omni.platforms.npu.quant.minimax_h3_int",
    ): "Quant-provider follow-up (RFC step 9; new module from #11991): the Ascend A3 native INT4/INT8 packing and QMM kernels belong with the quantization provider work, not platforms/npu/quant",
    (
        "vllm_omni.worker.model_states",
        "vllm_omni.platforms.npu.models.omni_model_state",
    ): "Not covered by an RFC #6691 group (new in #10062, moved from worker_v2 by #12877): the model-state factory picks NPUOmniModelState by device.type; select it through a platform hook instead",
}

# Rule B debt: (backend, importing module, eagerly imported implementation module) -> the
# migration that retires it, or a note that no RFC #6691 group covers it yet.
PLATFORM_EAGER_IMPORT_ALLOWLIST: dict[tuple[str, str, str], str] = {}


# ---------------------------------------------------------------------------
# Static import collection
# ---------------------------------------------------------------------------


_TRY_NODES: tuple[type[ast.Try], ...] = (ast.Try, getattr(ast, "TryStar", ast.Try))


@dataclass(frozen=True)
class ImportSite:
    module: str
    target: str
    lineno: int
    eager: bool  # executed when the module is imported (module/class level, not inside a function)


def _module_name(path: Path) -> tuple[str, bool]:
    relative = path.relative_to(REPO_ROOT).with_suffix("")
    parts = list(relative.parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    return ".".join(parts), is_package


def _module_path(module: str) -> Path | None:
    base = REPO_ROOT.joinpath(*module.split("."))
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    return None


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _resolve_from_import(node: ast.ImportFrom, module: str, is_package: bool) -> str:
    if node.level == 0:
        return node.module or ""
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    if node.level > 1:
        package_parts = package_parts[: len(package_parts) - (node.level - 1)]
    base = ".".join(package_parts)
    if node.module:
        return f"{base}.{node.module}" if base else node.module
    return base


def _walk_imports(body: list[ast.stmt], module: str, is_package: bool, eager: bool) -> Iterator[ImportSite]:
    for node in body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield ImportSite(module, alias.name, node.lineno, eager)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from_import(node, module, is_package)
            for alias in node.names:
                # ``from pkg import name`` addresses the submodule ``pkg.name`` when
                # one exists on disk, otherwise an attribute of ``pkg``.
                submodule = f"{base}.{alias.name}" if base else alias.name
                target = submodule if alias.name != "*" and _module_path(submodule) is not None else base
                yield ImportSite(module, target, node.lineno, eager)
        elif isinstance(node, ast.If):
            if not _is_type_checking_guard(node):
                yield from _walk_imports(node.body, module, is_package, eager)
            yield from _walk_imports(node.orelse, module, is_package, eager)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            yield from _walk_imports(node.body, module, is_package, eager)
            yield from _walk_imports(getattr(node, "orelse", []), module, is_package, eager)
        elif isinstance(node, _TRY_NODES):
            yield from _walk_imports(node.body, module, is_package, eager)
            for handler in node.handlers:
                yield from _walk_imports(handler.body, module, is_package, eager)
            yield from _walk_imports(node.orelse, module, is_package, eager)
            yield from _walk_imports(node.finalbody, module, is_package, eager)
        elif isinstance(node, ast.Match):
            for case in node.cases:
                yield from _walk_imports(case.body, module, is_package, eager)
        elif isinstance(node, ast.ClassDef):
            yield from _walk_imports(node.body, module, is_package, eager)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from _walk_imports(node.body, module, is_package, eager=False)


@cache
def _imports_of(path: Path) -> tuple[ImportSite, ...]:
    module, is_package = _module_name(path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return tuple(_walk_imports(tree.body, module, is_package, eager=True))


def _source_files() -> list[Path]:
    return sorted(path for path in SRC_ROOT.rglob("*.py") if "__pycache__" not in path.parts)


def _is_under(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _concrete_platform_module(target: str) -> str | None:
    """Return *target* when it addresses a concrete ``vllm_omni.platforms.<backend>`` module."""
    for backend in BACKENDS:
        if _is_under(target, f"{PLATFORMS_PACKAGE}.{backend}"):
            return target
    return None


def _is_neutral(path: Path) -> bool:
    """Everything outside ``vllm_omni/platforms/<backend>/`` is neutral, including the detector."""
    try:
        relative = path.relative_to(PLATFORMS_ROOT)
    except ValueError:
        return True
    return relative.parts[0] not in BACKENDS


def _is_platform_implementation(module: str) -> bool:
    for backend in BACKENDS:
        for subtree in PLATFORM_IMPLEMENTATION_SUBTREES:
            if _is_under(module, f"{PLATFORMS_PACKAGE}.{backend}.{subtree}"):
                return True
    return False


def _is_consumer_implementation(module: str) -> bool:
    if module in ACCEPTED_REGISTRY_MODULES:
        return False
    return any(_is_under(module, prefix) for prefix in CONSUMER_IMPLEMENTATION_PREFIXES)


def _format_sites(sites: list[tuple[ImportSite, str]]) -> str:
    return "\n".join(f"  {site.module} -> {target} (line {site.lineno})" for site, target in sites)


# ---------------------------------------------------------------------------
# Rule A: neutral code never imports a concrete platform module
# ---------------------------------------------------------------------------


def _neutral_violations() -> dict[tuple[str, str], list[ImportSite]]:
    found: dict[tuple[str, str], list[ImportSite]] = {}
    for path in _source_files():
        if not _is_neutral(path):
            continue
        for site in _imports_of(path):
            target = _concrete_platform_module(site.target)
            if target is None:
                continue
            # ``_walk_imports`` already resolved ``from pkg import name`` to the submodule
            # when it exists on disk, else to ``pkg`` itself; drop targets that are not
            # real modules so the report names a module.
            if _module_path(target) is None:
                continue
            found.setdefault((site.module, target), []).append(site)
    return found


def test_backends_are_discovered() -> None:
    assert "cuda" in BACKENDS, BACKENDS
    assert all((PLATFORMS_ROOT / backend / "__init__.py").is_file() for backend in BACKENDS)


_EXCEPT_STAR_SOURCE = """\
try:
    import eager_body
except* ValueError:
    import eager_handler
else:
    import eager_else
finally:
    import eager_final


def load():
    try:
        import lazy_body
    except* ValueError:
        import lazy_handler
    else:
        import lazy_else
    finally:
        import lazy_final
"""


def test_walk_imports_reads_except_star_suites() -> None:
    body = ast.parse(_EXCEPT_STAR_SOURCE).body
    sites = {(site.target, site.eager) for site in _walk_imports(body, "pkg.mod", is_package=False, eager=True)}
    assert sites == {
        ("eager_body", True),
        ("eager_handler", True),
        ("eager_else", True),
        ("eager_final", True),
        ("lazy_body", False),
        ("lazy_handler", False),
        ("lazy_else", False),
        ("lazy_final", False),
    }


def test_neutral_modules_do_not_import_concrete_platforms() -> None:
    found = _neutral_violations()
    unexpected = sorted(key for key in found if key not in NEUTRAL_IMPORT_ALLOWLIST)
    stale = sorted(key for key in NEUTRAL_IMPORT_ALLOWLIST if key not in found)

    problems: list[str] = []
    if unexpected:
        sites = [(site, target) for module, target in unexpected for site in found[(module, target)]]
        problems.append(
            "Neutral modules import concrete platform modules (RFC #6691 R2). Route the call "
            "through current_omni_platform, a semantic capability, or a platform-owned hook that "
            "returns a qualified name. Only tracked migration debt may be added to "
            "NEUTRAL_IMPORT_ALLOWLIST, with the migration that retires it or a note that no "
            "RFC #6691 group covers it yet:\n" + _format_sites(sites)
        )
    if stale:
        problems.append(
            "NEUTRAL_IMPORT_ALLOWLIST entries no longer match an import; remove them so the list keeps shrinking:\n"
            + "\n".join(f"  {module} -> {target}" for module, target in stale)
        )
    assert not problems, "\n\n".join(problems)


def test_neutral_import_allowlist_points_at_existing_modules() -> None:
    for module, target in NEUTRAL_IMPORT_ALLOWLIST:
        assert _module_path(module) is not None, module
        assert _module_path(target) is not None, target
        assert _concrete_platform_module(target) is not None, target


# ---------------------------------------------------------------------------
# Rule B: importing a platform class does not eagerly load implementation bodies
# ---------------------------------------------------------------------------


def _eager_platform_closure(backend: str) -> dict[tuple[str, str], list[ImportSite]]:
    """Implementation modules reached by eager imports from the backend package and its ``platform`` module.

    Eager edges into other ``vllm_omni.platforms`` modules are followed (thin
    hooks are platform-owned); edges into neutral modules are only inspected.
    """
    roots = [f"{PLATFORMS_PACKAGE}.{backend}", f"{PLATFORMS_PACKAGE}.{backend}.platform"]
    queue = [module for module in roots if _module_path(module) is not None]
    assert queue == roots, f"{backend} is missing __init__.py or platform.py"
    seen: set[str] = set()
    found: dict[tuple[str, str], list[ImportSite]] = {}
    while queue:
        module = queue.pop()
        if module in seen:
            continue
        seen.add(module)
        path = _module_path(module)
        if path is None:
            continue
        for site in _imports_of(path):
            if not site.eager:
                continue
            target = site.target
            if _is_platform_implementation(target) or _is_consumer_implementation(target):
                if _module_path(target) is None:
                    continue  # not a module file on disk; report only real modules
                found.setdefault((module, target), []).append(site)
            elif _is_under(target, PLATFORMS_PACKAGE) and _module_path(target) is not None:
                queue.append(target)
    return found


@pytest.mark.parametrize("backend", BACKENDS)
def test_platform_class_does_not_eagerly_import_implementation_bodies(backend: str) -> None:
    found = _eager_platform_closure(backend)
    unexpected = sorted(
        (backend, module, target)
        for module, target in found
        if (backend, module, target) not in PLATFORM_EAGER_IMPORT_ALLOWLIST
    )
    stale = sorted(
        key for key in PLATFORM_EAGER_IMPORT_ALLOWLIST if key[0] == backend and (key[1], key[2]) not in found
    )

    problems: list[str] = []
    if unexpected:
        sites = [(site, target) for _, module, target in unexpected for site in found[(module, target)]]
        problems.append(
            f"Importing the {backend} platform class eagerly loads implementation bodies (RFC #6691 R4). "
            "Import them inside the hook that registers or selects them, or move the body to its "
            "consumer owner. Only tracked migration debt may be added to PLATFORM_EAGER_IMPORT_ALLOWLIST:\n"
            + _format_sites(sites)
        )
    if stale:
        problems.append(
            "PLATFORM_EAGER_IMPORT_ALLOWLIST entries no longer match an import; remove them:\n"
            + "\n".join(f"  {module} -> {target}" for _, module, target in stale)
        )
    assert not problems, "\n\n".join(problems)


# ---------------------------------------------------------------------------
# Runtime side: detector and neutral code import with every optional SDK blocked
# ---------------------------------------------------------------------------

OPTIONAL_HARDWARE_SDKS: tuple[str, ...] = (
    "torch_npu",
    "vllm_ascend",
    "aiter",
    "yr",
    "torchada",
    "vllm_musa",
    "amdsmi",
)

NEUTRAL_IMPORT_PROBES: tuple[str, ...] = (
    "vllm_omni.platforms",
    "vllm_omni.platforms.interface",
    "vllm_omni.diffusion.attention.backends.registry",
    "vllm_omni.distributed.omni_connectors",
    "vllm_omni.distributed.omni_connectors.factory",
)

_SDK_ISOLATION_SCRIPT = """
import importlib
import sys

BLOCKED = {blocked!r}
PROBES = {probes!r}
BACKENDS = {backends!r}

for name in BLOCKED:
    sys.modules[name] = None  # ``import name`` now raises ImportError

for name in PROBES:
    importlib.import_module(name)

import vllm_omni.platforms as platforms

qualname = platforms.resolve_current_omni_platform_cls_qualname()
if not isinstance(qualname, str) or not qualname:
    raise SystemExit(f"detector returned {{qualname!r}}")

leaked = [name for name in BLOCKED if sys.modules.get(name) is not None]
if leaked:
    raise SystemExit(f"blocked SDKs were populated in sys.modules: {{leaked}}")

detected = next((b for b in BACKENDS if qualname.startswith(f"vllm_omni.platforms.{{b}}.")), None)
loaded = [
    f"vllm_omni.platforms.{{b}}.platform"
    for b in BACKENDS
    if b != detected and f"vllm_omni.platforms.{{b}}.platform" in sys.modules
]
if loaded:
    raise SystemExit(f"neutral imports loaded platform classes: {{loaded}}")
# vllm-omni logs its import-time patches to stdout, so mark the result line.
print("DETECTED", qualname)
"""


def test_detector_and_neutral_code_import_without_optional_sdks() -> None:
    script = _SDK_ISOLATION_SCRIPT.format(
        blocked=OPTIONAL_HARDWARE_SDKS,
        probes=NEUTRAL_IMPORT_PROBES,
        backends=BACKENDS,
    )
    env = os.environ.copy()
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr[-4000:]}"
    detected = [line for line in result.stdout.splitlines() if line.startswith("DETECTED ")]
    assert detected and detected[-1].split(" ", 1)[1].startswith("vllm_omni.platforms."), result.stdout
