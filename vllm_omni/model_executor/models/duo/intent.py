# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native Intent decoder, Model Runner V2 state, H50 scheduled metadata, and logits constraints."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

from vllm_omni.diffusion.models.duo.bundle import DUO_1_2_INTENT_C2_SHA256, sha256_file
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.worker.model_states.omni_model_state import OmniModelState

H50_KEY, IDS_KEY, POSITIONS_KEY = "hidden_states.layer_50", "realization_token_ids", "realization_positions"
H50_SIDECAR_KEYS = (H50_KEY, IDS_KEY, POSITIONS_KEY)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def attach_scheduled_metadata(
    payload: dict[str, Any], token_ids: torch.Tensor | None, positions: torch.Tensor, valid_rows: int
) -> dict[str, Any]:
    """Attach owned int64 scheduled token/MRoPE identities outside any captured graph."""
    _req(token_ids is not None and type(valid_rows) is int and valid_rows >= 1, "H50 requires scheduled IDs")
    assert token_ids is not None
    ids_s, pos_s = token_ids[:valid_rows].detach(), positions[..., :valid_rows].detach()
    ok_p = pos_s.ndim in (1, 2) and (pos_s.ndim == 1 or pos_s.shape[0] == 3) and pos_s.shape[-1] == valid_rows
    _req(ids_s.shape == (valid_rows,) and ok_p, "Invalid scheduled Intent token/MRoPE geometry")
    pv = pos_s[:, None] if pos_s.ndim == 1 else pos_s.T
    return {
        **payload,
        IDS_KEY: ids_s.to(dtype=torch.long, copy=True),
        POSITIONS_KEY: pv.to(dtype=torch.long, copy=True),
    }


def apply_forbidden_mask(logits: torch.Tensor | None, indices: torch.Tensor, vocab_size: int) -> torch.Tensor | None:
    if logits is None:
        return None
    _req(logits.shape[-1] >= vocab_size and indices.device == logits.device, "Forbidden mask device/vocab mismatch")
    logits.index_fill_(-1, indices, -float("inf"))
    logits[..., vocab_size:] = -float("inf")
    return logits


def normalize_action_logits(
    logits: torch.Tensor,
    last_tokens: torch.Tensor,
    config: torch.Tensor,
    *,
    speak_bias: torch.Tensor | None = None,
    vocab_size: int | None = None,
) -> None:
    """Commit the reference greedy action without generating discarded tails."""
    v = logits.shape[-1] if vocab_size is None else vocab_size
    count, limit, wait, speak, eos = config.unbind(-1)
    if (act := count >= 0).any():
        w, s, e = wait[act], speak[act], eos[act]
        _req(all(not ((x < 0).any() or (x >= v).any()) for x in (w, s, e)), "Action ID out of vocab")
        _req(not ((w == s) | (w == e) | (s == e)).any(), "Action IDs must be distinct")
        _req(bool(torch.isfinite(logits[act, :v]).any(dim=-1).all()), "Intent logits have empty finite support")
    first, rows = count == 0, torch.arange(logits.shape[0], device=logits.device)
    if speak_bias is not None:
        ok_b = bool(torch.isfinite(speak_bias).all()) and not ((speak_bias < 0).any() or (speak_bias > 1e6).any())
        _req(ok_b, "Invalid speak_bias")
        logits[rows, speak] += torch.where(first, speak_bias, 0.0).to(logits.dtype)
    best = logits.argmax(-1)
    fallback = first & (best != wait) & (best != speak)
    forced = fallback | ((count == 1) & (last_tokens == wait)) | ((count >= limit) & (count > 0))
    logits.masked_fill_(forced[:, None], -float("inf"))
    chosen = torch.where(fallback, wait, eos)
    logits[rows, chosen] = torch.where(forced, 0.0, logits[rows, chosen])
    _req(bool(torch.isfinite(logits[..., :v]).any(dim=-1).all()), "Normalized Intent logits have empty finite support")


class DuoIntentModelState(OmniModelState):
    def prepare_inputs(self, input_batch: Any, req_states: Any) -> dict[str, Any]:
        inputs = super().prepare_inputs(input_batch, req_states)
        n = input_batch.num_reqs
        sizes = np.asarray(input_batch.num_scheduled_tokens[:n], dtype=np.int64)
        comp = [int(input_batch.num_computed_tokens_np[i]) for i in range(n)]
        pos = inputs.get("positions", input_batch.positions)
        self._scheduled_metadata = attach_scheduled_metadata({}, input_batch.input_ids, pos, int(sizes.sum()))
        extras, rows, bias, has_act, vocab = [], [], [], False, getattr(self.model, "_duplex_mask_vocab", None)
        for done, size, buf in zip(comp, sizes, inputs["model_intermediate_buffer"][:n], strict=True):
            sp = buf.get("sampling_params")
            ex = (sp.extra_args or {}) if sp is not None else {}
            extras.append(ex)
            if (c := ex.get("realization_action")) is None:
                rows.append((-1, 0, 0, 0, 0))
                bias.append(0.0)
                continue
            has_act = True
            ok_k = all(type(c.get(k)) is int and c[k] >= 0 for k in ("start", "limit", "wait", "speak", "eos"))
            _req(ok_k and (vocab is None or all(c[k] < vocab for k in ("wait", "speak", "eos"))), "Bad action config")
            step, b = int(done + size) - c["start"], c.get("speak_bias", 0.0)
            _req(
                not isinstance(b, bool) and isinstance(b, (int, float)) and math.isfinite(b) and 0 <= b <= 1e6,
                "Bad bias",
            )
            rows.append((step, c["limit"], c["wait"], c["speak"], c["eos"]))
            bias.append(float(b) if step == 0 else 0.0)
        if (c2 := getattr(self.model, "c2_mask", None)) is not None:
            c2.prepare(comp, sizes, extras)
        self.model._realization_action_rows = self.model._realization_speak_bias = None
        if has_act:
            dev = input_batch.input_ids.device
            last = torch.as_tensor(np.cumsum(sizes) - 1, dtype=torch.long, device=dev)
            self.model._realization_action_rows = (
                input_batch.input_ids[last],
                torch.tensor(rows, dtype=torch.long, device=dev),
            )
            if any(bias):
                self.model._realization_speak_bias = torch.tensor(bias, dtype=torch.float32, device=dev)
        return inputs

    def _clear_scratch(self) -> None:
        self.model._realization_action_rows = self.model._realization_speak_bias = None
        self._scheduled_metadata = {}
        if callable(fn := getattr(self.model, "_clear_deepstack_input_embeds", None)):
            fn(None)

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        self._clear_scratch()
        if (c2 := getattr(self.model, "c2_mask", None)) is not None:
            c2.enabled.zero_()
        return inputs

    def postprocess_model_output(self, model_output: Any, input_batch: Any, req_states: Any):
        self.model.deepstack_input_embeds_num_tokens = 0
        hidden, mm = super().postprocess_model_output(model_output, input_batch, req_states)
        return hidden, {**mm, **self._scheduled_metadata}

    def on_requests_finished(self, req_ids: set[str]) -> None:
        super().on_requests_finished(req_ids)
        self._clear_scratch()

    def on_request_preempted(self, req_id: str, req_index: int) -> None:
        super().on_request_preempted(req_id, req_index)
        self._clear_scratch()


class DuoIntentProcessingInfo(Qwen3VLProcessingInfo):
    """Frame-v5 observes each temporal patch at its LAST frame, not midpoint."""

    def _calculate_timestamps(self, indices, video_fps, merge_size):
        indices = indices if isinstance(indices, list) else indices.tolist()
        _req(bool(indices) and video_fps > 0 and merge_size >= 1, "Invalid frame-v5 temporal clock")
        if len(indices) % merge_size:
            indices = indices + [indices[-1]] * (merge_size - len(indices) % merge_size)
        return [indices[i] / video_fps for i in range(merge_size - 1, len(indices), merge_size)]


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor, info=DuoIntentProcessingInfo, dummy_inputs=Qwen3VLDummyInputsBuilder
)
class DuoIntentForConditionalGeneration(Qwen3VLForConditionalGeneration):
    """Export layer-50 residual-summed rows without altering final logits."""

    have_multimodal_outputs, supports_eagle, supports_eagle3, H50_LAYER = True, False, False, 50
    omni_pooler_payload_include_hidden = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        hf = vllm_config.model_config.hf_config
        tc, pc = hf.text_config, vllm_config.parallel_config
        self._duplex_adapter_path = getattr(hf, "intent_adapter_path", None)
        self._duplex_intent_tp = getattr(hf, "duo_intent_tp", False)
        self._duplex_profile = getattr(hf, "intent_profile", None)
        self._duplex_expected_adapter_sha = getattr(hf, "expected_adapter_model_sha256", None)
        self._duplex_forbidden_ids = getattr(hf, "duo_forbidden_token_ids", None)
        self._realization_action_rows = self._realization_speak_bias = None
        c2_path = getattr(hf, "intent_c2_clock_off", None)
        apc = getattr(getattr(vllm_config, "cache_config", None), "enable_prefix_caching", False)
        ok_cfg = (
            vllm_config.speculative_config is None
            and pc.pipeline_parallel_size == 1
            and vllm_config.quant_config is None
            and not apc
            and tc.num_hidden_layers >= self.H50_LAYER
        )
        _req(ok_cfg, "Duo H50 requires PP=1, >=50 layers, and no speculative/quant/APC")
        _req(
            not (self._duplex_adapter_path and pc.tensor_parallel_size != 1 and not self._duplex_intent_tp), "TP opt-in"
        )
        _req(
            not (self._duplex_adapter_path and vllm_config.lora_config is not None),
            "No dynamic LoRA with fixed adapter",
        )
        _req(self._duplex_profile in (None, "1.0", "1.2"), f"Unsupported Intent profile: {self._duplex_profile!r}")
        ok_c2 = not (self._duplex_profile == "1.2" and not c2_path) and not (
            self._duplex_profile == "1.0" and c2_path is not None
        )
        _req(ok_c2, "Invalid intent_c2_clock_off for Intent profile")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.c2_mask = None
        if c2_path is not None:
            from .intent_c2 import install_c2

            c2_f = Path(c2_path)
            _req(
                bool(self._duplex_adapter_path) and c2_f.is_file() and sha256_file(c2_f) == DUO_1_2_INTENT_C2_SHA256,
                "Bad C2",
            )
            self.c2_mask = install_c2(self.language_model.model, vllm_config, c2_f)
        if (fids := self._duplex_forbidden_ids) is not None:
            v = tc.vocab_size
            _req(
                isinstance(fids, list) and all(type(i) is int and 0 <= i < v for i in fids) and len(set(fids)) < v,
                "Bad mask",
            )
            dev = self.language_model.lm_head.weight.device
            self.register_buffer(
                "_duplex_mask_indices", torch.tensor(fids, dtype=torch.long, device=dev), persistent=False
            )
            self._duplex_mask_vocab = v
        _req(not self.is_multimodal_pruning_enabled, "Duo H50 requires unpruned multimodal row order")
        self.language_model.model._set_aux_hidden_state_layers((self.H50_LAYER,))

    def _clear_deepstack_input_embeds(self, num_tokens: int | None) -> None:
        for buf in getattr(self, "deepstack_input_embeds", ()) or ():
            buf[:num_tokens].zero_()
        self.deepstack_input_embeds_num_tokens = 0

    def on_requests_finished(self, finished_req_ids: set[str]) -> None:
        del finished_req_ids
        self._clear_deepstack_input_embeds(None)

    def create_omni_model_state(self, vllm_config, encoder_cache, device):
        return DuoIntentModelState(vllm_config, self, encoder_cache, device)

    def compute_logits(self, hidden_states):
        logits = super().compute_logits(hidden_states)
        vocab = getattr(self, "_duplex_mask_vocab", None)
        if self._duplex_forbidden_ids is not None and vocab is not None:
            logits = apply_forbidden_mask(logits, self._duplex_mask_indices, int(vocab))
        if (act := getattr(self, "_realization_action_rows", None)) is not None and logits is not None:
            bias = getattr(self, "_realization_speak_bias", None)
            normalize_action_logits(logits, *act, speak_bias=bias, vocab_size=vocab)
        return logits

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> OmniOutput:
        out = super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        if not isinstance(out, tuple) or len(out) != 2 or not isinstance(out[1], list) or len(out[1]) != 1:
            raise RuntimeError("Intent backbone did not return exactly one auxiliary H50 tensor")
        final_hidden, h50 = out[0], out[1][0]
        if not isinstance(final_hidden, torch.Tensor) or not isinstance(h50, torch.Tensor):
            raise TypeError("Intent final hidden states and H50 must be tensors")
        if h50.shape != final_hidden.shape:
            raise RuntimeError("Intent H50 geometry differs from final hidden states")
        return OmniOutput(
            text_hidden_states=final_hidden, multimodal_outputs={"hidden_states": {"layers": {self.H50_LAYER: h50}}}
        )

    def load_weights(self, weights):
        if not self._duplex_adapter_path:
            return super().load_weights(weights)
        from .intent_adapter import install_fixed_intent_adapter, load_intent_adapter

        cfg = self.config.text_config.to_dict()
        ad = load_intent_adapter(
            Path(self._duplex_adapter_path),
            cfg,
            profile=self._duplex_profile,
            expected_weights_sha256=self._duplex_expected_adapter_sha,
        )
        _req(cfg["vocab_size"] == ad.effective_vocab_size, "Set text_config.vocab_size to adapter tokenizer length")

        def _resized():
            for name, val in weights:
                if name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
                    _req(val.shape[0] >= ad.effective_vocab_size, "Base vocab expansion requires explicit init parity")
                    val = val[: ad.effective_vocab_size]
                yield name, val

        loaded = super().load_weights(_resized())
        install_fixed_intent_adapter(self, ad, experimental_tp=self._duplex_intent_tp)
        return loaded
