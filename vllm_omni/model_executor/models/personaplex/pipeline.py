# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PersonaPlex pipeline: Talker (AR decode -> Mimi codebooks) -> Code2Wav (codebooks -> 24 kHz PCM).

PersonaPlex is a Moshi finetune (full-duplex speech-to-speech), served as a
2-stage vllm-omni audio->audio pipeline that reuses the Qwen3-TTS staged
topology (online: one resumable Stage 0 request per duplex session, see
``duplex/plugin.py``):

* Stage 0 (``personaplex``) is the AR talker: the Helium temporal transformer
  plus the depformer (both built by the lead). It emits the per-frame audio
  codebooks as latents.
* Stage 1 (``code2wav``) wraps the external Mimi codec and decodes the active
  codebooks (``cb 0..7``) into PCM.

The inter-stage input processors named below live in
``vllm_omni.model_executor.stage_input_processors.personaplex`` and are part of
the talker<->code2wav seam; they are built by the lead alongside the talker.
"""

from vllm_omni.config.live_session import LiveSessionConfig
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.serving_capabilities import (
    declare_capabilities,
)

# Talker<->Code2Wav input processors (built by lead; coupled to talker output).
_PROC = "vllm_omni.model_executor.stage_input_processors.personaplex"

PERSONAPLEX_PIPELINE = PipelineConfig(
    serving_capabilities=declare_capabilities(
        unsupported_reason="realtime_session_contract_only",
        sources=("vllm_omni/model_executor/models/personaplex/pipeline.py",),
    ),
    model_type="personaplex",
    # Pipeline-level default; the code2wav stage overrides per-stage below.
    model_arch="PersonaPlexTalkerForConditionalGeneration",
    default_deploy_config_name="personaplex.yaml",
    # Served full duplex over /v1/realtime?duplex=1 by the unified framework.
    duplex_plugin="vllm_omni.model_executor.models.personaplex.duplex.plugin.PersonaPlexDuplexPlugin",
    live_session_config=LiveSessionConfig(
        live_session_processor="vllm_omni.model_executor.models.personaplex.live.processor:PersonaPlexLiveSessionProcessor",
    ),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="personaplex",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            owns_tokenizer=True,
            # The per-frame text token reaches the API server: Live sessions
            # feed it back with the next frame (live/stage0.py).
            final_output=True,
            final_output_type="text",
            engine_output_type="latent",
            # built by lead: talker emits a 17-row Mimi token stack per frame;
            # these processors keep the PCM-bearing rows (cb 0..7) and flatten
            # them codebook-major for the Code2Wav stage.
            async_chunk_process_next_stage_input_func=(f"{_PROC}.talker2code2wav_async_chunk"),
            custom_process_next_stage_input_func=f"{_PROC}.talker2code2wav_full_payload",
            sampling_constraints={
                "detokenize": False,
            },
            # Each frame's base embedding carries the previous frame's temporal
            # hidden plus the text step; talker_mtp adds the agent codebook
            # (vllm-project/vllm-omni#6179).
            recompute_preemption="fail",
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="code2wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            model_arch="PersonaPlexCode2Wav",
            # Mimi keeps a streaming decoder row until the session finishes,
            # including while its request is parked waiting for the next chunk.
            retains_state_across_chunks=True,
            # In sync (non-async-chunk) mode the only pre-stage input proc is a
            # length-only placeholder; the bulk codec payload ships via the
            # worker connector from stage 0's full-payload producer.
            # built by lead.
            sync_process_input_func=f"{_PROC}.talker2code2wav_token_only",
            sampling_constraints={"detokenize": True},
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            requires_full_payload_input=True,
        ),
    ),
)
