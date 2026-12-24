# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Translate committed Qwen4 output to the native Omni Talker payload."""

from functools import lru_cache
from pathlib import Path

import regex as re
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import Qwen2TokenizerFast

from vllm_omni.data_entry_keys import EmbeddingsStruct, IdsStruct, MetaStruct, OmniPayloadStruct, to_dict
from vllm_omni.model_executor.models.sherry_omni.speech import SpeechPrefix
from vllm_omni.model_executor.stage_input_processors.tts_utils import extract_speaker_from_request
from vllm_omni.transformers_utils.repo_utils import hf_api


def _has_tools(prompt: str) -> bool:
    return "\n\n# Tools\n" in prompt.partition("<|im_end|>")[0]


def answer_text(prompt: str, generated: str, *, final: bool = True) -> str:
    # The speech stage receives raw tokens before HTTP tool parsing. Hold
    # even a natural-language preamble until we know this is not a call.
    tools = _has_tools(prompt)
    if tools and not final:
        return ""
    if prompt.rsplit("<|im_start|>assistant", 1)[-1].rstrip().endswith("<think>"):
        generated = "<think>" + generated
    generated = generated.partition("<|im_end|>")[0].partition("<|endoftext|>")[0].rstrip("\ufffd")
    visible = generated.rpartition("</think>")[-1].lstrip()
    # Forced choices can return JSON. Reject incomplete XML tags too, but
    # allow natural comparisons such as "2 < 3".
    if tools and (visible.startswith(("{", "[")) or re.search(r"</?[a-zA-Z]|<$", visible)):
        return ""
    return generated


@lru_cache(maxsize=1)
def _vocabularies(model, revision):
    root = Path(model)
    if not root.is_dir():
        root = Path(
            hf_api().snapshot_download(
                repo_id=model,
                revision=revision,
                allow_patterns=[
                    "tokenizer.json",
                    "speech_tokenizer/*",
                    "speech.safetensors",
                ],
            )
        )
    language = Tokenizer.from_file(str(root / "tokenizer.json"))
    voice = Qwen2TokenizerFast.from_pretrained(root / "speech_tokenizer", local_files_only=True)
    with safe_open(root / "speech.safetensors", framework="pt", device="cpu") as f:
        embedding = f.get_tensor("speech_embedding.weight")
    return language, voice, embedding


def _handoff(manager, request, final, prefix, *, streaming=True):
    model = manager._get_model_config()
    config = model.hf_config
    language, voice, embedding = _vocabularies(model.model, model.revision)
    prompt = language.decode(list(request.prompt_token_ids), skip_special_tokens=False)
    generated = language.decode(list(request.output_token_ids), skip_special_tokens=False)

    def encode(text):
        return voice.encode(text, add_special_tokens=False)

    first = not prefix.tokens
    answer = answer_text(prompt, generated, final=final)
    delta = prefix.commit(answer, encode, final=final)
    if not delta and not final:
        return None
    meta = MetaStruct(finished=torch.tensor(final, dtype=torch.bool))
    if first and final and not answer and _has_tools(prompt):
        # No speech was scheduled while waiting for the tool decision.
        meta.skip_generation = True
        return OmniPayloadStruct(meta=meta)
    speaker = extract_speaker_from_request(request) or "dave"
    if not first:
        return OmniPayloadStruct(embed=EmbeddingsStruct(decode=embedding[delta]), meta=meta, speaker=speaker)
    if not delta:
        # A prewarmed AR stage needs a scheduled row to sample its stop token.
        meta.next_stage_prompt_len = 2
        meta.no_speech = True
        return OmniPayloadStruct(meta=meta)
    # Use the caller text only. Never project prior messages or reasoning into the voice prompt.
    question = prompt.rsplit("<|im_start|>user\n", 1)[-1].partition("<|im_end|>")[0]
    if "<|" in question or "<|im_start|>user\n" not in prompt:
        question = ""
    # Leave room for 4096 codec steps, five user controls and nine
    # assistant rows. The Thinker's original 32K context is unaffected.
    budget = getattr(config, "speech_context_length", 8192) - 4096 - 5 - 9
    if budget < 0:
        raise ValueError("Insufficient Talker context for speech controls")
    context = encode(question)
    ids = [
        config.im_start_token_id,
        config.user_token_id,
        198,
        *context[max(0, len(context) - budget) :],
        config.im_end_token_id,
        198,
        config.im_start_token_id,
        config.assistant_token_id,
        198,
    ]
    meta.prefill_holds_accept_hidden = True
    # The Talker replaces the three assistant header tokens with nine rows
    # including the selected speaker. Qwen4 prompt lengths cannot size this.
    meta.next_stage_prompt_len = len(ids) - 3 + 9
    # Async Qwen3 consumes exactly one text row at prefill. The rest of
    # the first BPE word belongs in the decode queue, not trailing_text.
    initial = delta[:1] if streaming else delta
    return OmniPayloadStruct(
        embed=EmbeddingsStruct(
            prefill=embedding[ids + initial],
            decode=embedding[delta[1:]] if streaming else None,
            # Qwen3-Omni projects [batch, token, hidden] controls to [1, hidden].
            tts_bos=embedding[config.tts_bos_token_id].view(1, 1, -1),
            tts_eos=embedding[config.tts_eos_token_id].view(1, 1, -1),
            tts_pad=embedding[config.tts_pad_token_id].view(1, 1, -1),
        ),
        ids=IdsStruct(all=ids + initial, prompt=ids),
        meta=meta,
        speaker=speaker,
    )


def thinker2talker_async_chunk(transfer_manager, multimodal_output, request, is_finished=False, new_token_ids=None):
    rid = request.external_req_id
    state = transfer_manager.request_payload.setdefault(rid, {})
    prefix = state.setdefault("sherry_prefix", SpeechPrefix())
    try:
        return _handoff(transfer_manager, request, is_finished, prefix)
    finally:
        if is_finished:
            transfer_manager.request_payload.pop(rid, None)


# MRV2 must dispatch every sampled step, including steps without hidden-state
# payloads, and keep the prompt and answer IDs after the first voice chunk.
setattr(thinker2talker_async_chunk, "_requires_full_token_history", True)


def thinker2talker_full_payload(transfer_manager, pooling_output, request):
    return to_dict(_handoff(transfer_manager, request, True, SpeechPrefix(), streaming=False))
