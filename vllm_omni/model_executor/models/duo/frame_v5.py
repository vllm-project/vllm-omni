# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Causal frame-v5 prompts, Intent protocol binding, and host-side turn-policy helpers."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import regex as re

from vllm_omni.diffusion.models.duo import bundle as _b
from vllm_omni.diffusion.models.duo.bundle import parse_json_strict, sha256_file

FIELDS = ("appearance", "environment", "voice", "initial_pose")
_CTRL = ("<|", "<chunk_", "<wait>", "<speak>", "<blank>")
SPEECH_CUE = "In this chunk, the assistant should say:"
EXPECTED_SPECIAL_TOKENS = {"wait": ("<wait>", 151676), "blank": ("<blank>", 151677), "speak": ("<speak>", 151680)}
EXPECTED_CHUNK_708 = ("<chunk_708>", 151679)
EXPECTED_TRAINABLE_TOKEN_IDS = [151676, 151677, 151679, 151680]
_ADAPTER_TARGETS = frozenset("q_proj k_proj v_proj o_proj lm_head".split())
_PROFILES = {
    "1.0": (_b.DUO_1_0_PROTOCOL_MANIFEST_SHA256, _b.DUO_1_0_INTENT_ADAPTER_SHA256, None, None),
    "1.2": (
        _b.DUO_1_2_PROTOCOL_MANIFEST_SHA256,
        _b.DUO_1_2_INTENT_ADAPTER_SHA256,
        _b.DUO_1_2_INTENT_C2_FILENAME,
        _b.DUO_1_2_INTENT_C2_SHA256,
    ),
}
_OVERLAP = (
    "training_protocol h50_layer chunk_tokens special_tokens trainable_token_ids "
    "chat_template_sha256 adapter_model_sha256 adapter_config_sha256"
).split()
_ARTIFACTS = (
    ("tokenizer.json", "tokenizer_json_sha256"),
    ("chat_template.jinja", "chat_template_sha256"),
    ("adapter_model.safetensors", "adapter_model_sha256"),
    ("adapter_config.json", "adapter_config_sha256"),
)
_CLOCK = {"fps": 24, "frames": [17]}
_PROTO = {
    "training_protocol": "strict_causal_chunk_prediction_v1",
    "h50_layer": 50,
    "trainable_token_ids": EXPECTED_TRAINABLE_TOKEN_IDS,
}
_ADAPTER = {"r": 8, "lora_alpha": 16, "trainable_token_indices": EXPECTED_TRAINABLE_TOKEN_IDS}

LEGACY_PREFIX = (
    "<chunk_708> You are the assistant in a real-time full-duplex video call.\n"
    "The assistant's visual appearance and scene are described as follows:\n"
)
LEGACY_SUFFIX = (
    "\nBegin every speaking chunk with <speak>. Output <wait> "
    "if the assistant is waiting or continuing an unfinished utterance.\n"
    "In this chunk, the assistant should say:"
)
V2_PREFIX = (
    "<chunk_708> You are the assistant in a real-time full-duplex video call.\n"
    "The video frames supplied with each chunk come from the USER camera. They show the user and the "
    "user's surroundings, not you. When answering about the user's location, appearance, actions, or "
    "surroundings, rely on those frames.\n"
    "The assistant facts configured by the user before the call are:\n"
)
V2_SUFFIX = (
    "\nReply in the language of the user's current question or request unless the user has explicitly "
    "specified a reply language.\n"
    "Begin every speaking chunk with <speak>, including when continuing your own reply. Follow <speak> "
    "with the words to say in that chunk.\n"
    "When silent or listening, output only <wait>. <wait> means you are silent in this chunk.\n"
    "While the user is still speaking, output <wait> in every chunk. If the user only gives a brief "
    "acknowledgment during your ongoing reply, you may continue that reply.\n"
    "If the user explicitly asks you to stop speaking, stop your current reply immediately. Output <wait>"
    " in every chunk until the user finishes asking a new question, including during pauses and while the"
    " new question is still in progress.\n"
    "Respond promptly when the user finishes asking a question. In ordinary conversation, respond "
    "promptly to a completed greeting as well."
)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _match(obj: Any, spec: dict[str, Any], msg: str) -> None:
    _req(isinstance(obj, dict), msg)
    for k, exp in spec.items():
        v = obj.get(k)
        ok = (
            (isinstance(v, list) and len(v) == len(exp) and all(type(a) is int and a == b for a, b in zip(v, exp)))
            if isinstance(exp, list)
            else (type(v) is type(exp) and v == exp)
        )
        _req(ok, msg)


@dataclass(frozen=True)
class IntentPrompt:
    text: str
    shared_span: tuple[int, int]
    version: str = "v2"


@dataclass(frozen=True)
class IntentReleaseSpec:
    profile: str
    adapter_model_sha256: str
    adapter_config_sha256: str
    tokenizer_json_sha256: str
    trainable_token_ids: tuple[int, ...]
    c2_sha256: str | None


def normalize_description(value: str | dict) -> str:
    if isinstance(value, dict):
        value = "\n".join(s for k in FIELDS if isinstance(s := value.get(k), str) and s.strip())
    _req(isinstance(value, str) and bool(value.strip()) and not any(t in value for t in _CTRL), "Invalid description")
    return value


def render_prompt(value: str | dict, version: str, *, explicit_speak: bool = True) -> IntentPrompt:
    _req(explicit_speak is True and version in ("legacy", "v2"), f"Invalid prompt config: {version}")
    body = normalize_description(value)
    if version == "legacy":
        prefix, suffix = LEGACY_PREFIX, LEGACY_SUFFIX
    else:
        prefix, suffix, body = V2_PREFIX + "Identity and appearance: ", V2_SUFFIX, re.sub(r"\r\n?|\n", " ", body)
    return IntentPrompt(f'{prefix}"{body}"{suffix}', (len(prefix), len(prefix) + 1 + len(body)), version)


def parse_prompt(text: str) -> IntentPrompt:
    """Parse an explicitly supplied full system message, keeping edited instructions intact."""
    _req(isinstance(text, str), "System message must be a string")
    text = re.sub(r"^<\|im_start\|>system\r?\n", "", text.strip()).removesuffix("<|im_end|>").rstrip()
    _req(text.startswith("<chunk_708>") and "<|" not in text and "<chunk_" not in text[11:], "Bad <chunk_708> header")
    hdr = re.search(r'described as follows:\s*(?=")|^Identity and appearance: (?=")', text, re.MULTILINE)
    labels = ("Identity and appearance", "Initial scene", "Voice and speaking style", "Initial pose")
    old_v2 = text.startswith(V2_PREFIX) and text[len(V2_PREFIX) :].partition("\n")[2].partition(":")[0] in labels[1:]
    if hdr and not old_v2:
        start = hdr.end()
        if hdr[0].startswith("Identity"):
            end, ver = start + len(text[start:].partition("\n")[0].removesuffix("\r")) - 1, "v2"
        else:
            ver, marker = "legacy", '"' + LEGACY_SUFFIX
            if text.endswith(marker) and len(text) - len(marker) > start:
                end = len(text) - len(marker)
            else:
                body = text[start + 1 :]
                ms = list(re.finditer(r'"\r?\n(?:Begin every speaking chunk|In this chunk,)', body))
                cl = ms[-1] if ms else re.search(r'"(?:\r?\n|$)', body)
                end = start + 1 + cl.start() if cl else -1
        _req(end > start and text[end] == '"', "System message must preserve opening and closing quotes")
        normalize_description(text[start + 1 : end])
        return IntentPrompt(text, (start, end), ver)
    if text.startswith(V2_PREFIX):
        facts, marker, tail = text[len(V2_PREFIX) :].partition("\n" + V2_SUFFIX.splitlines()[1])
        _req(bool(marker), "Legacy four-field v2 message must preserve language instruction")
        names, fields = dict(zip(labels, FIELDS, strict=True)), {}
        for line in (ln for ln in facts.splitlines() if ln.strip()):
            label, _, val = line.partition(":")
            key = names.get(label.strip())
            _req(bool(key) and key not in fields, "Legacy four-field v2 message has invalid persona field")
            fields[key] = val.removeprefix(" ")
        p = render_prompt(fields, "v2")
        return IntentPrompt(p.text.removesuffix(V2_SUFFIX) + marker + tail, p.shared_span, "v2")
    raise ValueError("Full system message must preserve persona description header and quotes")


def forbidden_token_ids(tokenizer: Any) -> list[int]:
    allowed = {tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<wait>")}
    allowed.update(tokenizer.convert_tokens_to_ids(t) for t in tokenizer.all_special_tokens if t.startswith("<emo_"))
    if getattr(tokenizer, "duplex_protocol_manifest", {}).get("training_options", {}).get("explicit_speak_token"):
        allowed.add(tokenizer.convert_tokens_to_ids("<speak>"))
    ids = sorted(set(tokenizer.all_special_ids) - allowed)
    _req(all(type(i) is int and 0 <= i < len(tokenizer) for i in ids), "Invalid forbidden token vocabulary")
    return ids


def question_speak_bias(chunk_text: object, strength: Any) -> float:
    ok = not isinstance(strength, bool) and isinstance(strength, (int, float)) and math.isfinite(strength)
    _req(ok and 0 <= strength <= 1e6, "intent_question_speak_bias must be finite and in [0, 1e6]")
    return float(strength) if isinstance(chunk_text, str) and chunk_text.rstrip().endswith(("?", "？")) else 0.0


def validate_completed_action(
    generated: Sequence[int], *, prefilled_wait: bool, wait_id: int, speak_id: int, eos_id: int, max_body_tokens: int
) -> tuple[bool, list[int]]:
    """Enforce grammar: forced WAIT->[EOS], WAIT->[WAIT,EOS], SPEAK->[SPEAK,...,EOS]."""
    seq = list(generated)
    _req(all(type(t) is int for t in seq), "Generated Intent token IDs must be integers")
    if prefilled_wait:
        _req(seq == [eos_id], "Prefilled wait must end immediately with EOS")
        return True, [wait_id]
    _req(len(seq) >= 2 and seq[-1] == eos_id and len(seq) - 1 <= max_body_tokens, "Invalid Intent body/EOS")
    body = seq[:-1]
    if body == [wait_id]:
        return True, body
    _req(body[0] == speak_id and not any(t in (wait_id, speak_id, eos_id) for t in body[1:]), "Malformed action")
    return False, body


def _json_obj(path: Path) -> dict[str, Any]:
    data = parse_json_strict(path)
    _req(isinstance(data, dict), f"Expected JSON object in {path}")
    return data


def _check_token(tok: Any, text: str, tid: int) -> None:
    _req(0 <= tid < len(tok) and tok.encode(text, add_special_tokens=False) == [tid], f"Token {text!r} mismatch")
    if hasattr(tok, "convert_tokens_to_ids"):
        v = tok.convert_tokens_to_ids(text)
        _req(type(v) is int and v == tid, f"Token {text!r} ID mismatch")
    if hasattr(tok, "convert_ids_to_tokens"):
        _req(tok.convert_ids_to_tokens(tid) == text, f"Token {tid} rev mismatch")


def bind_intent_protocol(
    tokenizer: Any,
    directory: str | Path,
    manifest_path: str | Path,
    *,
    protocol_manifest_path: str | Path | None = None,
    expected_protocol_manifest_sha256: str | None = None,
    expected_adapter_model_sha256: str | None = None,
    c2_path: str | Path | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """Bind a Duo 1.0 or 1.2 Intent receipt to pinned release hashes, tokenizer, adapter, and C2."""
    root, receipt = Path(directory), Path(manifest_path)
    m = _json_obj(receipt)
    is12 = (
        m.get("intent_version") == "2.1.3"
        or expected_protocol_manifest_sha256 == _b.DUO_1_2_PROTOCOL_MANIFEST_SHA256
        or c2_path is not None
        or "intent_c2_clock_off" in m
    )
    prof = profile if profile is not None else ("1.2" if is12 else "1.0")
    _req(prof in _PROFILES, f"Unsupported Intent protocol profile: {prof!r}")
    pin_pm, pin_ad, pin_c2_name, pin_c2_sha = _PROFILES[prof]
    _req(
        expected_protocol_manifest_sha256 in (None, pin_pm) and expected_adapter_model_sha256 in (None, pin_ad),
        "SHA mismatch",
    )

    schemas = (
        ("duplex_qwenvl_checkpoint_v1", "duo_intent_protocol_v1") if prof == "1.0" else ("duplex_qwenvl_checkpoint_v1",)
    )
    _req(m.get("schema") in schemas, "Intent protocol schema invalid")
    top_clk = {k: v for k, v in (("fps", 24), ("frames_per_block", 17)) if k in m}
    for obj, spec in (
        (m, {**_PROTO, **top_clk}),
        (m.get("training_options"), {"explicit_speak_token": True}),
        (m.get("chunk_clock"), _CLOCK),
    ):
        _match(obj, spec, "Intent protocol metadata or clock invalid")

    cand_pm = root / "protocol_manifest.json"
    pm = Path(protocol_manifest_path) if protocol_manifest_path else (cand_pm if cand_pm.is_file() else receipt)
    _req(pm.is_file() and sha256_file(pm) == pin_pm, "Intent protocol_manifest.json missing or SHA-256 mismatch")
    if pm.resolve() != receipt.resolve():
        tr_m = _json_obj(pm)
        _req(all(tr_m[k] == m[k] for k in _OVERLAP if k in tr_m and k in m), "Training manifest disagrees with receipt")
        if "chunk_clock" in tr_m:
            _match(tr_m["chunk_clock"], _CLOCK, "Training manifest clock mismatch")
        t_tok, s_tok = tr_m.get("tokenizer_json_sha256"), m.get("tokenizer_json_sha256")
        if t_tok is not None and s_tok is not None and t_tok != s_tok:
            _match(
                m.get("tokenizer_transition"), {"old_sha256": t_tok, "actual_sha256": s_tok}, "Tok transition mismatch"
            )

    c2_file: Path | None = None
    if prof == "1.0":
        ok10 = c2_path is None and "intent_c2_clock_off" not in m and "intent_c2_sha256" not in m
        _req(ok10 and m.get("intent_version") != "2.1.3", "Duo 1.0 Intent rejects v2.1.3 / C2 clock_off")
    else:
        _match(
            m,
            {"intent_version": "2.1.3", "intent_c2_clock_off": pin_c2_name, "intent_c2_sha256": pin_c2_sha},
            "Bad C2 meta",
        )
        c2_file = Path(c2_path) if c2_path is not None else root / str(pin_c2_name)
        _req(c2_file.is_file() and sha256_file(c2_file) == pin_c2_sha, "Missing or mismatched Duo 1.2 C2")

    for fname, field in _ARTIFACTS:
        exp, fp = m.get(field), root / fname
        _req(isinstance(exp, str) and fp.is_file() and sha256_file(fp) == exp, f"Intent hash mismatch: {fname}")
    _req(m["adapter_model_sha256"] == pin_ad, "Intent adapter_model.safetensors SHA-256 differs from release")
    if "tokenizer_transition" in m:
        _match(
            m["tokenizer_transition"], {"actual_sha256": m["tokenizer_json_sha256"]}, "tokenizer_transition mismatch"
        )

    cfg = _json_obj(root / "adapter_config.json")
    _match(cfg, _ADAPTER, "Intent adapter_config.json invalid")
    _req(isinstance(cfg.get("target_modules"), list) and set(cfg["target_modules"]) == _ADAPTER_TARGETS, "Bad targets")

    chunk = m.get("chunk_tokens", {}).get("708") if isinstance(m.get("chunk_tokens"), dict) else None
    special = m.get("special_tokens")
    _req(isinstance(special, dict), "Intent protocol missing special_tokens")
    assert isinstance(special, dict)
    for label, entry, (txt, tid) in [
        ("chunk_708", chunk, EXPECTED_CHUNK_708),
        *((n, special.get(n), p) for n, p in EXPECTED_SPECIAL_TOKENS.items()),
    ]:
        _match(entry, {"text": txt, "id": tid}, f"Token {label!r} invalid")
        _check_token(tokenizer, txt, tid)
    assert isinstance(chunk, dict)

    eos = tokenizer.convert_tokens_to_ids("<|im_end|>") if hasattr(tokenizer, "convert_tokens_to_ids") else None
    _req(type(eos) is int and 0 <= eos < len(tokenizer) and eos not in EXPECTED_TRAINABLE_TOKEN_IDS, "Bad EOS ID")
    _check_token(tokenizer, "<|im_end|>", eos)

    tokenizer.duplex_chunk_token, tokenizer.duplex_protocol_manifest = chunk["text"], m
    tokenizer.duplex_intent_profile, tokenizer.duplex_prompt_version = prof, "legacy" if prof == "1.0" else "v2"
    tokenizer.duplex_c2_path = str(c2_file) if c2_file is not None else None
    tids = tuple(EXPECTED_TRAINABLE_TOKEN_IDS)
    tokenizer.duplex_release_spec = IntentReleaseSpec(
        prof, m["adapter_model_sha256"], m["adapter_config_sha256"], m["tokenizer_json_sha256"], tids, pin_c2_sha
    )
    return m


def _video_max_pixels(manifest: dict[str, Any]) -> int:
    opts = manifest.get("training_options", {})
    if "video_cache_contract" not in opts:
        return 16384
    c = opts["video_cache_contract"]
    v = c.get("max_pixels") if isinstance(c, dict) else None
    v = v[0] if isinstance(v, list) and len(v) == 1 else v
    _req(type(v) is int and v >= 56 * 56, "Intent video_cache_contract.max_pixels invalid")
    assert type(v) is int
    return v


@dataclass(frozen=True)
class FrameV5Fragment:
    prompt: dict
    expected_token_ids: list[int]
    shared_offsets: tuple[int, ...] | None
    shared_token_ids: tuple[int, ...] | None
    shared_lengths: tuple[int, int]


class NativeFrameV5Serializer:
    def __init__(
        self,
        tokenizer: Any,
        processor: Any,
        *,
        assistant_description: str | dict,
        total_frames: int,
        max_pixels: int | None = None,
        fps: int = 24,
        system_message: str | None = None,
        prompt_version: str | None = None,
    ) -> None:
        manifest = getattr(tokenizer, "duplex_protocol_manifest", {})
        mp = _video_max_pixels(manifest) if max_pixels is None else max_pixels
        ok_geo = type(mp) is int and mp >= 56 * 56 and type(total_frames) is int and total_frames >= 17 and fps == 24
        _req(ok_geo, "Invalid frame-v5 max_pixels or media geometry/clock")
        self.tokenizer, self.processor, self.total_frames, self.fps = tokenizer, processor, total_frames, fps
        self.video_processor, self.size = (
            copy.copy(processor.video_processor),
            {"shortest_edge": 1024, "longest_edge": mp},
        )
        self.video_processor.size = dict(self.size)

        if system_message is not None:
            prompt = parse_prompt(system_message)
            _req(
                prompt_version in (None, prompt.version),
                f"prompt_version={prompt_version!r} disagrees with {prompt.version!r}",
            )
            ver = prompt.version
        else:
            fb = "v2" if manifest.get("intent_version") == "2.1.3" else "legacy"
            ver = str(prompt_version or getattr(tokenizer, "duplex_prompt_version", fb))
            prompt = render_prompt(assistant_description, ver, explicit_speak=True)
        self.prompt_version = ver

        msgs = [{"role": "system", "content": prompt.text}, {"role": "assistant", "content": "<wait>"}]
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        self.prefix, self.first_user_offset = list(enc["input_ids"]), len(enc["input_ids"])
        offs, base, (start, end) = enc["offset_mapping"], rendered.index(prompt.text), prompt.shared_span
        if ver == "v2":
            self.shared_offsets = [i for i, (_, stop) in enumerate(offs) if base + start < stop <= base + end]
            self.shared_lengths = (len(self.shared_offsets), 0)
        else:
            _req(SPEECH_CUE in prompt.text, "Legacy system message must include the speech cue")
            spans = ((prompt.text[start + 1 : end], start + 1), (SPEECH_CUE, prompt.text.rindex(SPEECH_CUE)))
            gs = [[i for i, (a, b) in enumerate(offs) if a < base + sp + len(v) and b > base + sp] for v, sp in spans]
            self.shared_offsets, self.shared_lengths = [i for g in gs for i in g], (len(gs[0]), len(gs[1]))
        _req(bool(self.shared_offsets), "Prompt produced empty shared offsets")
        self.separator = self.encode("<|im_end|>\n")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def fragment(self, rgb: np.ndarray, *, frame_start: int, user_token_ids: Sequence[int] = ()) -> FrameV5Fragment:
        """Pure/idempotent fragment builder using only committed user IDs."""
        ok_rgb = isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 4
        ok_s = ok_rgb and rgb.shape[0] == 17 and rgb.shape[1] >= 1 and rgb.shape[2] >= 1 and rgb.shape[3] == 3
        _req(ok_s and type(frame_start) is int and 0 <= frame_start <= self.total_frames - 17, "Bad RGB observation")
        ids, forb = list(user_token_ids), set(self.tokenizer.all_special_ids)
        _req(all(type(i) is int and 0 <= i < len(self.tokenizer) and i not in forb for i in ids), "Bad user token IDs")
        body = ids or self.encode("<blank>")
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor, smart_resize
        from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor

        vp = self.video_processor
        _req(type(vp) is Qwen3VLVideoProcessor and vp.do_resize and vp.temporal_patch_size == 2, "Bad video processor")
        lo, hi = self.size["shortest_edge"], self.size["longest_edge"]
        h_px, w_px = smart_resize(
            18,
            rgb.shape[1],
            rgb.shape[2],
            temporal_factor=2,
            factor=vp.patch_size * vp.merge_size,
            min_pixels=lo,
            max_pixels=hi,
        )
        h, w, merge = h_px // vp.patch_size, w_px // vp.patch_size, int(vp.merge_size)
        count = h * w // merge**2
        _req(count >= 1 and h * w % merge**2 == 0, "Invalid independent frame-v5 visual grid")
        pads = f"<|vision_start|>{'<|video_pad|>' * count}<|vision_end|>"
        video = "".join(
            f"<{min(frame_start + 2 * j + 1, frame_start + 16) / self.fps:.1f} seconds>{pads}" for j in range(9)
        )
        prefix, suffix = (
            (self.prefix if frame_start == 0 else self.separator),
            body + self.encode("<|im_end|>\n<|im_start|>assistant\n"),
        )
        expected = list(prefix) + self.encode("<|im_start|>user\n" + video) + suffix
        exp_fn = Qwen3VLMultiModalProcessor._expands_only_video_token
        ph = (
            "<|video_pad|>"
            if (exp_fn(self.processor) if callable(exp_fn) else exp_fn)
            else "<|vision_start|><|video_pad|><|vision_end|>"
        )
        meta = dict(
            fps=float(self.fps),
            total_num_frames=self.total_frames,
            frames_indices=list(range(frame_start, frame_start + 17)),
            do_sample_frames=False,
        )
        prompt = dict(
            prompt_token_ids=list(prefix) + self.encode("<|im_start|>user\n" + ph) + suffix,
            multi_modal_data={"video": (rgb, meta)},
            mm_processor_kwargs={"do_sample_frames": False, "size": dict(self.size)},
        )
        offs = tuple(self.shared_offsets) if frame_start == 0 else None
        stoks = tuple(expected[i] for i in offs) if offs else None
        return FrameV5Fragment(prompt, expected, offs, stoks, self.shared_lengths)
