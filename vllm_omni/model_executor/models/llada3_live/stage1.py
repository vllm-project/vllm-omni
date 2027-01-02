# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GenerationModelRunner adapter for the native LLaDA Live streaming Talker."""

import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.utils.audio import float32_to_pcm16_bytes

from .graph_sizes import graph_sizes
from .instruct import select_instruct
from .speech_decode import SpeechDecoder, SpeechStream, step_batch


@dataclass
class _Request:
    stream: SpeechStream | None = None
    epoch: int = -1
    ending: bool = False
    pending: bool = False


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
        self._slots = vllm_config.additional_config.get("llada_talker_slots", False)
        self._fused_mtp = vllm_config.additional_config.get("llada_fused_mtp", False)
        self._streaming_wave = vllm_config.additional_config.get("llada_streaming_wave", False)
        self._codec_config = vllm_config if vllm_config.additional_config.get("llada_paged_codec", False) else None
        self._limit = vllm_config.scheduler_config.max_num_seqs
        self._slot_sizes = graph_sizes(self._limit, vllm_config.additional_config.get("llada_talker_graph_sizes"))
        if self._codec_config is not None:
            if not self._slots or self._limit < 1:
                raise ValueError("Paged codec requires fixed slots and a positive max_num_seqs")
            if torch.device(self.device).type != "cuda" or vllm_config.parallel_config.world_size != 1:
                raise ValueError("Paged codec requires a single CUDA worker")
        self.requests: dict[str, _Request] = {}

    def load_weights(self, weights):
        # The primary iterator belongs to thinker/. Read the sibling checkpoint
        # once and register all submodules on the worker for device lifecycle.
        with set_default_torch_dtype(torch.float32):
            self.model = SpeechDecoder(self.path, self.device, codec_config=self._codec_config)
        return set(self.state_dict())

    @torch.inference_mode()
    def capture_auxiliary_graphs(self):
        # As in Qwen3-TTS, wait until the worker restores the normal allocator
        # after load_weights. Warm both language prefixes before session one.
        from vllm_omni.platforms import current_omni_platform

        with set_default_torch_dtype(torch.float32):
            self.model.capture_graphs = self._graphs and self.model.freq.is_cuda and current_omni_platform.is_cuda()
            if self._slots:
                from .speech_slots import SpeechSlots
                from .speech_weights import Checkpoint

                count = self._limit
                cuda = self.model.freq.is_cuda and current_omni_platform.is_cuda()
                wave = None
                if cuda and self._streaming_wave:
                    wave = Checkpoint(self.path).streaming_wave(self.device, count)
                self.model.slots = SpeechSlots(
                    self.model.freq,
                    count,
                    fused_mtp=cuda and self._fused_mtp,
                    streaming_wave=wave,
                    paged=self.model.backbone if self._codec_config is not None else None,
                )
                if self.model.capture_graphs and self._slot_sizes:
                    self.model.slots.capture(self.model, self._slot_sizes)
            warmup = self.model.begin("chinese")
            warmup.append("你好。", True)
            warmup.step()
            if not self._slots:
                self.model.warm_batches(self._limit)
            self.model.begin("english")

    def release_auxiliary_graphs(self):
        self.model.capture_graphs = False
        if self._codec_config is not None:
            self.model.backbone.unbind()
        self.model.slots = None
        self.model._graphs.clear()
        self.model._prefixes.clear()

    def embed_input_ids(self, input_ids, **kwargs):
        return torch.zeros((input_ids.shape[0], 1), device=input_ids.device)

    def compute_logits(self, *args, **kwargs):
        return None

    def make_omni_output(self, model_outputs, **kwargs):
        return model_outputs

    def get_pending_generation_request_ids(self):
        return {key for key, req in self.requests.items() if req.pending}

    def on_requests_finished(self, finished_req_ids):
        for key in finished_req_ids:
            self.requests.pop(key, None)

    def _admit(self, req, unit):
        req.epoch = unit["epoch"]
        req.ending = unit["end"]
        if unit["interrupt"]:
            req.stream = None
            req.pending = False
            return
        text = unit["text"]
        if req.stream is None and text.strip():
            lang = "chinese" if re.search(r"[\u3400-\u9fff]", text) else "english"
            req.stream = self.model.begin(lang, select_instruct(unit["attributes"]))
        if req.stream is not None:
            req.stream.append(text, req.ending)

    def forward(self, input_ids=None, positions=None, runtime_additional_information=None, request_ids=None, **kwargs):
        info = runtime_additional_information or kwargs.get("model_intermediate_buffer") or []
        rows, ready = [], []
        for i, key in enumerate(request_ids or [None]):
            unit = info[i].get("llada_speech") if i < len(info) and info[i] else None
            req = self.requests.get(key)
            if unit is not None and key is not None:
                if req is None:
                    req = self.requests[key] = _Request()
                # A poll can carry the last admission again. Never append twice.
                if not req.pending or unit["interrupt"]:
                    self._admit(req, unit)
            elif req is None or not req.pending:
                req = _Request()
            rows.append(req)
            if req.stream is not None:
                ready.append(i)

        frames = [torch.empty(0, dtype=torch.int16) for _ in rows]
        decoded = step_batch([rows[i].stream for i in ready])
        for i, frame in zip(ready, decoded, strict=True):
            req = rows[i]
            req.pending = frame is not None
            if frame is not None:
                pcm = float32_to_pcm16_bytes(frame.cpu().numpy())
                frames[i] = torch.frombuffer(bytearray(pcm), dtype=torch.int16)
            elif req.stream.finished:
                req.stream = None
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={
                "model_outputs": frames,
                "sr": [torch.tensor(24000) for _ in rows],
                "meta.duplex_audio_cache_epoch": [torch.tensor(req.epoch) for req in rows],
                "meta.turn_end": [torch.tensor(req.ending and not req.pending) for req in rows],
            },
        )
