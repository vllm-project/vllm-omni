# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Translate committed Qwen4 output to the native Omni Talker payload."""

import json
from functools import lru_cache
from pathlib import Path

import regex as re
import torch
from huggingface_hub.errors import LocalEntryNotFoundError
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import Qwen2TokenizerFast

from vllm_omni.data_entry_keys import EmbeddingsStruct, IdsStruct, MetaStruct, OmniPayloadStruct, to_dict
from vllm_omni.model_executor.models.sherry_omni.speech import SpeechPrefix, visible_answer
from vllm_omni.model_executor.stage_input_processors.tts_utils import extract_speaker_from_request
from vllm_omni.transformers_utils.repo_utils import hf_api


def _has_tools(prompt: str) -> bool:
    system = prompt.partition("<|im_end|>")[0]
    return "\n\n# Tools\n" in system or "<tools>" in system


def _contains_json_call(text: str) -> bool:
    if not text.startswith(("[", "{")):
        return False
    try:
        payload = json.loads(text)
    except (ValueError, RecursionError):
        return bool(re.search(r'"(?:arguments|parameters|function|tool_calls)"\s*:', text))
    if isinstance(payload, dict):
        payload = payload.get("tool_calls", payload)
    for item in payload if isinstance(payload, list) else [payload]:
        if not isinstance(item, dict):
            continue
        fn = item.get("function", item)
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            if isinstance(fn.get("arguments", fn.get("parameters")), (dict, str)):
                return True
    return False


def answer_text(prompt: str, generated: str, *, final: bool = True, tools: bool | None = None) -> str:
    if tools is None:
        tools = _has_tools(prompt)
    if tools and not final:
        return ""
    if prompt.rsplit("<|im_start|>assistant", 1)[-1].rstrip().endswith("<think>"):
        generated = "<think>" + generated
    generated = generated.partition("<|im_end|>")[0].partition("<|endoftext|>")[0].rstrip("\ufffd")
    visible = (visible_answer(generated) or "").lstrip()
    if re.search(r"</?(?:tool_call|tool_response|function|parameter)\b", visible):
        return ""
    if tools:
        last_tag = visible.rfind("<")
        if last_tag >= 0 and "<tool_call>".startswith(visible[last_tag:]):
            return ""
        if _contains_json_call(visible):
            return ""
    return generated


def _speech_weight_shard(root: Path) -> str:
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        return "speech.safetensors"
    shard = json.loads(index.read_text())["weight_map"]["speech_embedding.weight"]
    if not shard or Path(shard).name != shard or not shard.endswith(".safetensors"):
        raise ValueError("Invalid SherryOmni speech embedding shard name")
    return shard


@lru_cache(maxsize=1)
def _vocabularies(model: str, revision: str | None, hf_token: bool | str | None = None):
    root = Path(model)
    if not root.is_dir():
        api = hf_api()
        options = {
            "repo_id": model,
            "revision": revision,
            "token": hf_token,
            "allow_patterns": ["tokenizer.json", "speech_tokenizer/*", "model.safetensors.index.json"],
        }
        try:
            cached = Path(api.snapshot_download(**options, local_files_only=True))
        except LocalEntryNotFoundError:
            cached = None
        if (
            cached is not None
            and (cached / "tokenizer.json").is_file()
            and (cached / "speech_tokenizer").is_dir()
            and ((cached / "model.safetensors.index.json").is_file() or (cached / "speech.safetensors").is_file())
        ):
            root = cached
        else:
            root = Path(api.snapshot_download(**options))
        shard = root / _speech_weight_shard(root)
        if not shard.is_file():
            shard = Path(api.hf_hub_download(model, shard.name, revision=root.name, token=hf_token))
    else:
        shard = root / _speech_weight_shard(root)
    language = Tokenizer.from_file(str(root / "tokenizer.json"))
    voice = Qwen2TokenizerFast.from_pretrained(root / "speech_tokenizer", local_files_only=True)
    with safe_open(shard, framework="pt", device="cpu") as f:
        embedding = f.get_tensor("speech_embedding.weight")
    return language, voice, embedding


def _handoff(manager, request, final, prefix, *, streaming=True):
    model = manager._get_model_config()
    config = model.hf_config
    language, voice, embedding = _vocabularies(model.model, model.revision, getattr(model, "hf_token", None))
    prompt = language.decode(list(request.prompt_token_ids), skip_special_tokens=False)
    generated = language.decode(list(request.output_token_ids), skip_special_tokens=False)

    def encode(text):
        return voice.encode(text, add_special_tokens=False)

    entries = getattr(getattr(request, "additional_information", None), "entries", {})
    tools = getattr(entries.get("sherry_tools_enabled"), "scalar_data", None)
    first = not prefix.tokens
    answer = answer_text(prompt, generated, final=final, tools=tools)
    delta = prefix.commit(answer, encode, final=final)
    if not delta and not final:
        return None
    meta = MetaStruct(finished=torch.tensor(final, dtype=torch.bool))
    if first and final and not delta:
        meta.skip_generation = True
        return OmniPayloadStruct(meta=meta)
    speaker = extract_speaker_from_request(request) or getattr(config, "sherry_speaker", None) or "dave"
    if not first:
        return OmniPayloadStruct(embed=EmbeddingsStruct(decode=embedding[delta]), meta=meta, speaker=speaker)
    question = prompt.rsplit("<|im_start|>user\n", 1)[-1].partition("<|im_end|>")[0]
    if "<|" in question or "<|im_start|>user\n" not in prompt:
        question = ""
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
    meta.next_stage_prompt_len = len(ids) - 3 + 9
    initial = delta[:1] if streaming else delta
    return OmniPayloadStruct(
        embed=EmbeddingsStruct(
            prefill=embedding[ids + initial],
            decode=embedding[delta[1:]] if streaming else None,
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
    if getattr(request, "aborted", False):
        transfer_manager.request_payload.pop(rid, None)
        return None
    state = transfer_manager.request_payload.setdefault(rid, {})
    prefix = state.setdefault("sherry_prefix", SpeechPrefix())
    try:
        return _handoff(transfer_manager, request, is_finished, prefix)
    finally:
        if is_finished:
            transfer_manager.request_payload.pop(rid, None)


setattr(thinker2talker_async_chunk, "_requires_full_token_history", True)


def thinker2talker_full_payload(transfer_manager, pooling_output, request):
    if getattr(request, "aborted", False):
        return None
    return to_dict(_handoff(transfer_manager, request, True, SpeechPrefix(), streaming=False))
