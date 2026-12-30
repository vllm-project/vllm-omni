# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GenerationModelRunner adapter for the native LLaDA Live streaming Talker."""

import re
from pathlib import Path

import torch
from torch import nn
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.utils.audio import float32_to_pcm16_bytes

from .instruct import select_instruct
from .speech_decode import SpeechDecoder


class LLaDA3LiveTalkerStage(nn.Module):
    input_modalities = "audio"
    requires_request_ids = True
    have_multimodal_outputs = True
    has_preprocess = False
    has_postprocess = False
    enable_update_additional_information = True
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.path = Path(vllm_config.model_config.model).resolve().parent / "talker"
        self.device = vllm_config.device_config.device
        self._graphs = vllm_config.additional_config.get("llada_cuda_graphs", False)
        self.owner = None
        self.stream = None
        self.pending = False

    def load_weights(self, weights):
        # The primary iterator belongs to thinker/. Read the sibling checkpoint
        # once and register all submodules on the worker for device lifecycle.
        with set_default_torch_dtype(torch.float32):
            self.model = SpeechDecoder(self.path, self.device)
        return set(self.state_dict())

    @torch.inference_mode()
    def capture_auxiliary_graphs(self):
        # As in Qwen3-TTS, wait until the worker restores the normal allocator
        # after load_weights. Warm both language prefixes before session one.
        from vllm_omni.platforms import current_omni_platform

        with set_default_torch_dtype(torch.float32):
            self.model.capture_graphs = self._graphs and self.model.freq.is_cuda and current_omni_platform.is_cuda()
            warmup = self.model.begin("chinese")
            warmup.append("你好。", True)
            warmup.step()
            self.model.begin("english")

    def release_auxiliary_graphs(self):
        self.model.capture_graphs = False
        self.model._graphs.clear()
        self.model._prefixes.clear()

    def embed_input_ids(self, input_ids, **kwargs):
        return torch.zeros((input_ids.shape[0], 1), device=input_ids.device)

    def compute_logits(self, *args, **kwargs):
        return None

    def make_omni_output(self, model_outputs, **kwargs):
        return model_outputs

    def get_pending_generation_request_ids(self):
        return {self.owner} if self.pending else set()

    def on_requests_finished(self, finished_req_ids):
        if self.owner in finished_req_ids:
            self.stream = self.owner = None
            self.pending = False

    def _step(self, unit):
        if not self.pending:
            self.epoch = unit["epoch"]
            self.ending = unit["end"]
            if unit["interrupt"]:
                self.stream = None
                return None
            text = unit["text"]
            if self.stream is None and text.strip():
                lang = "chinese" if re.search(r"[\u3400-\u9fff]", text) else "english"
                self.stream = self.model.begin(lang, select_instruct(unit["attributes"]))
            if self.stream is None:
                return None
            self.stream.append(text, self.ending)

        frame = self.stream.step()
        self.pending = frame is not None
        if frame is not None:
            pcm = float32_to_pcm16_bytes(frame.cpu().numpy())
            return torch.frombuffer(bytearray(pcm), dtype=torch.int16)
        if self.stream.finished:
            self.stream = None
        return None

    def forward(self, input_ids=None, positions=None, runtime_additional_information=None, request_ids=None, **kwargs):
        info = runtime_additional_information or kwargs.get("model_intermediate_buffer")
        unit = info[0].get("llada_speech") if info else None
        frame = None
        # Only admission carries the bridge payload. Pending generation polls
        # resume the same iterator without requiring a second copy of the text.
        active = self.pending or unit is not None
        if active:
            (request_id,) = request_ids
            if self.owner not in (None, request_id):
                raise RuntimeError("LLaDA Talker requires a single active session")
            self.owner = request_id
            frame = self._step(unit)
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={
                "model_outputs": [frame if frame is not None else torch.empty(0, dtype=torch.int16)],
                "sr": [torch.tensor(24000)],
                "meta.duplex_audio_cache_epoch": [torch.tensor(self.epoch if active else -1)],
                "meta.turn_end": [torch.tensor(bool(active and self.ending and not self.pending))],
            },
        )
