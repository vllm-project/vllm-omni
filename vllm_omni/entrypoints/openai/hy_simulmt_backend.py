# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Adapt complete streaming snapshots to the existing speech model interface."""

import asyncio
from typing import TYPE_CHECKING

import numpy as np
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.entrypoints.hy_simulmt import InferenceRequest

if TYPE_CHECKING:
    from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing


class HySimulMTBackend:
    """Reuse model-owned prompt construction, rendering and output processing.

    No checkpoint tokens or language prompts belong in the transport. The
    model integration must implement SupportsTranscription and consume
    SpeechToTextParams.request_prompt as the supplied translation context.
    """

    def __init__(self, serving: "SpeechToTextBaseServing") -> None:
        self.serving = serving

    async def infer(self, request: InferenceRequest) -> str:
        serving = self.serving
        audio = np.frombuffer(request.pcm16, dtype="<i2").astype(np.float32) / 32768.0
        params = SpeechToTextParams(
            audio=audio,
            stt_config=serving.asr_config,
            model_config=serving.model_config,
            language=request.language,
            task_type="transcribe",
            request_prompt=request.context,
            to_language="en" if request.language == "zh" else "zh",
        )
        prompt = await asyncio.to_thread(serving.model_cls.get_generation_prompt, params)
        parsed = parse_model_prompt(serving.model_config, prompt)
        inputs = await serving.renderer.render_cmpl_async([parsed])
        if len(inputs) != 1:
            raise ValueError("Hy-SimulMT requires exactly one rendered segment")
        defaults = dict(serving.default_sampling_params)
        defaults.update(temperature=0.0, max_tokens=64, n=1, output_kind=RequestOutputKind.FINAL_ONLY)
        generator = serving.engine_client.generate(inputs[0], SamplingParams(**defaults), request.request_id)
        final = None
        try:
            async for output in generator:
                final = output
        finally:
            await generator.aclose()
        if final is None or not final.finished or len(final.outputs) != 1:
            raise RuntimeError("Hy-SimulMT inference ended without one completed hypothesis")
        if final.outputs[0].finish_reason not in ("stop", "length"):
            raise RuntimeError("Hy-SimulMT inference did not complete successfully")
        return serving.model_cls.post_process_output(final.outputs[0].text, serving.model_config)

    async def cancel(self, request_id: str) -> None:
        await self.serving.engine_client.abort(request_id)
