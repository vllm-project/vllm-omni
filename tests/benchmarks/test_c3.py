# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deterministic L1 CPU unit and MockTransport integration tests for benchmarks/c3."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile
from pydantic import JsonValue

from benchmarks.c3 import C3_DATASET_ID, C3_DATASET_REVISION, C3EvalConfig, main, run_c3_evaluation
from benchmarks.c3.client import (
    C3JudgeEndpointConfig,
    build_model_chat_template_kwargs,
    encode_audio_file_part,
    load_c3_judge_configs,
    resolve_effective_model_profile,
    resolve_openai_api_url,
    sanitize_endpoint_origin,
    validate_http_endpoint_url,
)
from benchmarks.c3.dataset import (
    C3_SUBTASK_SPECS,
    load_c3_instances,
    load_pinned_c3_inventory,
    resolve_safe_dataset_file,
    resolve_safe_output_path,
    select_subtask_specs,
    validate_safe_task_key,
    verify_c3_dataset_against_inventory,
    write_bytes_atomic,
    write_json_atomic,
)
from benchmarks.c3.evaluate import exclusive_output_dir_lock, sanitize_launch_command
from benchmarks.c3.metrics import compute_language_c3_metrics
from benchmarks.c3.prompts import (
    C3_PINNED_PROMPT_BUNDLE_SHA256,
    build_c3_judge_messages,
    compute_c3_prompt_bundle_sha256,
    extract_visible_assistant_text,
    parse_c3_judge_verdict,
    strip_reasoning_tags_strict,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_wav_bytes(sample_rate_hz: int = 24000, duration_s: float = 0.1) -> bytes:
    samples = np.zeros(int(sample_rate_hz * duration_s), dtype=np.int16)
    buf = io.BytesIO()
    soundfile.write(buf, samples, sample_rate_hz, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def create_synthetic_c3_dataset(root: Path, *, per_subtask_count: int = 2) -> Path:
    """Create a complete synthetic C3 directory covering all 25 subtasks with valid audio files."""
    wav_bytes = _make_wav_bytes()
    written_jsons: set[str] = set()

    for spec in C3_SUBTASK_SPECS:
        json_path = root / spec.source_json_relpath
        if spec.source_json_relpath not in written_jsons:
            rows: list[JsonValue] = []
            for idx in range(per_subtask_count):
                if spec.is_multiturn and spec.language == "english":
                    rows.append([f"EN question {idx} turn 0?", f"EN follow-up {idx}?", f"EN repeat question {idx}?"])
                elif spec.is_multiturn and spec.language == "chinese":
                    rows.append(
                        {
                            "history": [f"中文第{idx}题首轮提问？", f"中文第{idx}题中间追问？"],
                            "question": f"中文第{idx}题首轮提问？如果之前出现过该问题，则直接给出之前的答案。",
                        }
                    )
                elif spec.language == "chinese" and spec.phenomenon in ("omission", "coreference"):
                    rows.append(
                        {
                            "history": [f"前文对话A_{idx}", f"前文对话B_{idx}", f"含指代或省略末句_{idx}"],
                            "omission_complete": f"补全省略后的完整句_{idx}",
                            "coreference_complete": f"替换代词后的完整句_{idx}",
                        }
                    )
                elif spec.language == "chinese":
                    rows.append(
                        {
                            "content": f"中文测试原句_{spec.category}_{idx}",
                            "annotation": f"中文标准解析_{idx}",
                        }
                    )
                elif spec.category == "/ambiguity/semantic/syntactic":
                    rows.append(
                        {
                            "content": f"Ambiguous syntactic sentence {idx}.",
                            "notation": {
                                "ambiguity": "Attachment ambiguity.",
                                "interpretations": [f"Meaning A {idx}.", f"Meaning B {idx}."],
                            },
                        }
                    )
                elif spec.category == "/ambiguity/phonological/heterograph":
                    rows.append(
                        {
                            "content": f"Homophone sentence {idx}.",
                            "problem": f"Which word is meant in {idx}?",
                            "notation": f"Standard homophone answer {idx}.",
                        }
                    )
                elif spec.phenomenon == "coreference":
                    rows.append(
                        {
                            "content": f"Coreference sentence {idx}.",
                            "problem": f"Who does 'they' refer to in {idx}?",
                            "answer": f"Entity {idx}",
                        }
                    )
                else:
                    rows.append(
                        {
                            "content": f"English test sentence {spec.category} {idx}.",
                            "notation": f"Standard interpretation {idx}.",
                        }
                    )
            write_json_atomic(json_path, rows)
            written_jsons.add(spec.source_json_relpath)

        for idx in range(per_subtask_count):
            if spec.is_multiturn:
                for turn_idx in range(3):
                    mp3_path = root / f"{spec.speech_dir_relpath}/{idx}/{turn_idx}.mp3"
                    mp3_path.parent.mkdir(parents=True, exist_ok=True)
                    mp3_path.write_bytes(wav_bytes)
            else:
                mp3_path = root / f"{spec.speech_dir_relpath}/{idx}.mp3"
                mp3_path.parent.mkdir(parents=True, exist_ok=True)
                mp3_path.write_bytes(wav_bytes)

    return root


def test_pinned_c3_inventory_and_subtask_bijection() -> None:
    pinned = load_pinned_c3_inventory()
    assert pinned.dataset_id == C3_DATASET_ID == "ChengqianMa/C3"
    assert pinned.dataset_revision == C3_DATASET_REVISION == "451b53144ab4276a6a020609c16e324bf91e8410"
    assert len(pinned.json_sha256) == 21
    assert len(pinned.audio_files) == 1586

    auto_specs = select_subtask_specs(language="all", scope="automatic")
    full_specs = select_subtask_specs(language="all", scope="full")
    single_specs = select_subtask_specs(language="all", scope="single_turn")
    assert len(auto_specs) == 21
    assert len(full_specs) == 25
    assert len(single_specs) == 19
    assert sum(s.expected_count for s in auto_specs) == 1045
    assert sum(s.expected_count for s in full_specs) == 1079
    assert sum(s.expected_count for s in single_specs) == 973

    # Verify exact bijection: every pinned JSON path matches declared specs, and every pinned MP3 path
    # maps uniquely onto exactly one declared subtask's speech_dir_relpath without orphans!
    declared_json_paths = {s.source_json_relpath for s in C3_SUBTASK_SPECS}
    assert set(pinned.json_sha256.keys()) == declared_json_paths
    matched_specs_per_audio: list[str] = []
    for audio_rel in pinned.audio_files:
        owners = [s.category for s in C3_SUBTASK_SPECS if audio_rel.startswith(f"{s.speech_dir_relpath}/")]
        assert len(owners) == 1, f"Audio {audio_rel!r} matched {owners}"
        matched_specs_per_audio.append(f"{audio_rel.split('/', 1)[0]}:{owners[0]}")
    assert len(set(matched_specs_per_audio)) == len(C3_SUBTASK_SPECS) == 25
    for s in C3_SUBTASK_SPECS:
        sub_audios = [a for a in pinned.audio_files if a.startswith(f"{s.speech_dir_relpath}/")]
        if not s.is_multiturn:
            assert len(sub_audios) == s.expected_count


def test_input_and_output_path_traversal_and_symlink_guards(tmp_path: Path) -> None:
    ds_root = create_synthetic_c3_dataset(tmp_path / "c3_ds", per_subtask_count=1)
    outside = tmp_path / "outside_secret.mp3"
    outside.write_bytes(_make_wav_bytes())

    with pytest.raises(ValueError, match="Path traversal"):
        resolve_safe_dataset_file(ds_root, "../outside_secret.mp3")
    with pytest.raises(ValueError, match="Invalid relative"):
        resolve_safe_dataset_file(ds_root, "/etc/passwd")
    with pytest.raises(ValueError, match="Unsafe or malformed"):
        validate_safe_task_key("english/../evil")

    symlink_target = ds_root / "english/speech/ambiguity/phonological/pause/0.mp3"
    symlink_target.unlink()
    symlink_target.symlink_to(outside)
    with pytest.raises(ValueError, match="Symlink path rejected"):
        resolve_safe_dataset_file(ds_root, "english/speech/ambiguity/phonological/pause/0.mp3", must_exist=True)

    # Output tree symlink guards (Finding #4): reject symlinked output_dir, parent dir, or leaf file!
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    outside_md = tmp_path / "victim.md"
    outside_md.write_text("protected", encoding="utf-8")
    (out_dir / "RESULTS.md").symlink_to(outside_md)
    with pytest.raises(ValueError, match="Symlink component rejected"):
        resolve_safe_output_path(out_dir, "RESULTS.md")
    with pytest.raises(ValueError, match="Symlink component rejected"):
        write_bytes_atomic(out_dir, "RESULTS.md", b"overwritten")
    assert outside_md.read_text(encoding="utf-8") == "protected"

    sub_link = out_dir / "generated_audio"
    sub_link.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Symlink component rejected"):
        write_bytes_atomic(out_dir, "generated_audio/english/turn_0.wav", b"abc")


def test_judge_verdict_parsing_and_balanced_think_tag_stripping() -> None:
    assert parse_c3_judge_verdict("Analysis complete.\nThe answer is: yes.", "english") is True
    assert parse_c3_judge_verdict("<think>Let me check homophones...</think>\nThe answer is: NO!", "english") is False
    assert (
        parse_c3_judge_verdict("<think>第一段</think>中间<think>第二段</think>\n综上所述，最终答案为：是。", "chinese")
        is True
    )
    assert parse_c3_judge_verdict("分析完毕。\n最终答案为: 否.", "chinese") is False

    # Balanced visible answer extraction for evaluated model outputs (Finding #11)
    assert (
        extract_visible_assistant_text("<think>tentative wrong guess</think>\nActual final answer.")
        == "Actual final answer."
    )

    # Reject mixed/unbalanced <think> tags (Finding #12), prefix collisions, and trailing text!
    for invalid_en in (
        "",
        "The answer is: yesterday.",
        "The answer is: no.\nWait actually yes",
        "<think>truncated reasoning The answer is: yes.",
        "<think>block1</think>\n<think>unclosed\nThe answer is: yes.",
        "The answer is: yes.\n<think>unfinished",
        "stray close </think>\nThe answer is: yes.",
        "<think>nested <think>inner</think></think>\nThe answer is: yes.",
    ):
        with pytest.raises(ValueError):
            parse_c3_judge_verdict(invalid_en, "english")

    with pytest.raises(ValueError, match="Unclosed <think>"):
        strip_reasoning_tags_strict("<think>ok</think><think>dangling")

    # Hybrid-thinking evaluated model outputs (prefilled `<think>` or duplicated `<think>\n<think>`)
    assert extract_visible_assistant_text("<think>\n<think>\n\n</think>\nFinal answer.") == "Final answer."
    assert (
        extract_visible_assistant_text("Reasoning prefilled in prompt\n</think>\n\nVisible reply.") == "Visible reply."
    )
    with pytest.raises(ValueError, match="Unclosed <think>"):
        extract_visible_assistant_text("Visible start <think>unfinished reasoning")


def test_prompt_templates_and_curly_brace_safety(tmp_path: Path) -> None:
    ds_root = create_synthetic_c3_dataset(tmp_path / "c3_prompts", per_subtask_count=1)
    instances = load_c3_instances(ds_root, language="all", scope="automatic")
    assert len(instances) == 21

    for inst in instances:
        # Include literal `{braces}` in model output to verify str.format does NOT re-parse answer values!
        dummy_turns = [f"Model response {{json_key: {i}}}" for i in range(len(inst.user_turn_texts))]
        messages, digest = build_c3_judge_messages(inst, dummy_turns)
        assert len(messages) == 2
        assert "{json_key: 0}" in messages[1]["content"]
        assert len(digest) == 64

    full_instances = load_c3_instances(ds_root, language="all", scope="full")
    manual_only = [x for x in full_instances if x.requires_manual_audio_judgment]
    assert len(manual_only) == 4
    with pytest.raises(ValueError, match="manual audio judgment"):
        build_c3_judge_messages(manual_only[0], ["spoken output"])


def test_branch_weighted_macro_and_independent_judge_completeness(tmp_path: Path) -> None:
    ds_root = create_synthetic_c3_dataset(tmp_path / "c3_metrics", per_subtask_count=2)
    en_instances = load_c3_instances(ds_root, language="english", scope="automatic", mini=True)
    assert len(en_instances) == 22

    # Judge j1 is 100% complete; judge j2 is missing 1 instance -> j1 macro MUST still be reported (Finding #19)!
    verdicts: dict[str, dict[str, bool]] = {}
    for i, inst in enumerate(en_instances):
        if inst.category == "/context-dependency/omission-detection":
            verdicts[inst.key] = {"j1": True, "j2": True}
        elif inst.category == "/context-dependency/omission-completion":
            verdicts[inst.key] = {"j1": False, "j2": True}
        else:
            verdicts[inst.key] = {"j1": True} if i == 0 else {"j1": True, "j2": False}

    summary = compute_language_c3_metrics(
        language="english",
        selected_instances=en_instances,
        verdicts_by_key=verdicts,
        judge_names=("j1", "j2"),
        scope="partial",
    )
    macro_blk = summary["macro_accuracy"]
    assert isinstance(macro_blk, dict)
    by_j_macro = macro_blk["by_judge"]
    assert isinstance(by_j_macro, dict)
    assert isinstance(by_j_macro["j1"], float)
    assert by_j_macro["j2"] is None
    assert macro_blk["mean_accuracy"] is None

    # Verify unequal-branch `mean_of_branches` vs pooled micro:
    # Construct 4 `omission-detection` instances (all True -> 1.0) and 1 `omission-completion` instance (False -> 0.0).
    # Pooled micro is 4/5 = 0.8000, whereas C3 `mean_of_branches` MUST be (1.0 + 0.0) / 2 = 0.5000!
    det_base = next(x for x in en_instances if x.category == "/context-dependency/omission-detection")
    comp_base = next(x for x in en_instances if x.category == "/context-dependency/omission-completion")
    from dataclasses import replace

    unequal_branch_insts = [
        replace(det_base, key=f"english/context-dependency/omission-detection/{idx}", instance_index=idx)
        for idx in range(4)
    ] + [replace(comp_base, key="english/context-dependency/omission-completion/0", instance_index=0)]
    unequal_verdicts: dict[str, dict[str, bool]] = {
        **{f"english/context-dependency/omission-detection/{idx}": {"j1": True} for idx in range(4)},
        "english/context-dependency/omission-completion/0": {"j1": False},
    }
    unequal_summary = compute_language_c3_metrics(
        language="english",
        selected_instances=unequal_branch_insts,
        verdicts_by_key=unequal_verdicts,
        judge_names=("j1",),
        scope="partial",
    )
    u_micro = unequal_summary["micro_accuracy"]
    u_phenom = unequal_summary["phenomena"]
    u_macro = unequal_summary["macro_accuracy"]
    assert isinstance(u_micro, dict) and u_micro["mean_accuracy"] == 0.8
    assert isinstance(u_phenom, dict) and isinstance(u_phenom["omission"], dict)
    assert u_phenom["omission"]["mean_accuracy"] == 0.5
    assert isinstance(u_macro, dict) and u_macro["mean_accuracy"] == 0.5


def test_allowlisted_launch_sanitizer_preserves_token_budgets_and_blocks_secrets(tmp_path: Path) -> None:
    assert (
        resolve_openai_api_url("http://127.0.0.1:8091", "/chat/completions")
        == "http://127.0.0.1:8091/v1/chat/completions"
    )
    assert sanitize_endpoint_origin("http://127.0.0.1:8091/v1/?foo=bar") == "http://127.0.0.1:8091/v1"

    import traceback

    secret_token = "".join(("super", "_secret_", "sentinel_99"))
    for bad_fn, bad_input in (
        (validate_http_endpoint_url, f"http://user:{secret_token}@127.0.0.1:8091/v1"),
        (validate_http_endpoint_url, f"http://127.0.0.1:8091/v1?api_key={secret_token}"),
        (validate_http_endpoint_url, f"https://user:{secret_token}?x@host/v1"),
        (validate_http_endpoint_url, f"https://user:{secret_token}@host／/v1"),
        (sanitize_endpoint_origin, f"http://user:{secret_token}@127.0.0.1:99999/v1"),
        (sanitize_endpoint_origin, f"https://user:{secret_token}?x@host/v1"),
        (sanitize_endpoint_origin, f"https://user:{secret_token}@host／/v1"),
    ):
        with pytest.raises(ValueError) as exc_info:
            bad_fn(bad_input)
        assert exc_info.value.__cause__ is None
        assert exc_info.value.__context__ is None
        formatted_tb = "".join(traceback.format_exception(type(exc_info.value), exc_info.value, exc_info.tb))
        assert secret_token not in formatted_tb

    with pytest.raises(ValueError, match="without embedded credentials, query string, or fragment"):
        validate_http_endpoint_url("http://127.0.0.1:8091/v1#frag")
    with pytest.raises(ValueError, match="valid port"):
        validate_http_endpoint_url("http://127.0.0.1:99999/v1")

    # Positive & negative tests (Findings #5 & #17): redact opaque secrets AND preserve --max-num-batched-tokens / --tokenizer!
    sanitized = sanitize_launch_command(
        "HF_TOKEN=opaque_hf_value CUDA_VISIBLE_DEVICES=0,1 bash -lc "
        '"vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --max-num-batched-tokens 32768 '
        "--tokenizer Qwen/Qwen3-Omni-30B-A3B-Instruct --skip-tokenizer-init "
        "--api-key opaque-custom-secret -H 'Authorization: Bearer opaque' --port 8091\""
    )
    assert sanitized is not None
    assert "opaque_hf_value" not in sanitized
    assert "opaque-custom-secret" not in sanitized
    assert "Bearer opaque" not in sanitized
    assert "--max-num-batched-tokens 32768" in sanitized
    assert "--tokenizer Qwen/Qwen3-Omni-30B-A3B-Instruct" in sanitized
    assert "--skip-tokenizer-init" in sanitized

    # Fail closed on unsupported JSON config payloads containing credentials
    with pytest.raises(ValueError):
        sanitize_launch_command('vllm serve model --config \'{"password":"secret"}\'')

    # Explicit model profile & modalities=None template kwargs consistency (Finding #7 + upstream audio-input rule)
    assert resolve_effective_model_profile("minicpm_o", "my-served-alias") == "minicpm_o"
    assert build_model_chat_template_kwargs("minicpm_o", None) is None
    assert build_model_chat_template_kwargs("minicpm_o", ["text"]) == {"use_tts_template": True}
    assert build_model_chat_template_kwargs("minicpm_o", ["text", "audio"]) == {"use_tts_template": True}

    wav_file = tmp_path / "clip.mp3"
    wav_file.write_bytes(_make_wav_bytes())
    part_url, sha1 = encode_audio_file_part(wav_file, wire_format="audio_url")
    part_in, sha2 = encode_audio_file_part(wav_file, wire_format="input_audio")
    assert sha1 == sha2 and part_url["type"] == "audio_url" and part_in["type"] == "input_audio"


def test_exclusive_output_directory_lock_blocks_competing_writer(tmp_path: Path) -> None:
    lock_dir = tmp_path / "locked_out"
    with exclusive_output_dir_lock(lock_dir):
        with pytest.raises(RuntimeError, match="Another C3 evaluation process already holds the lock"):
            with exclusive_output_dir_lock(lock_dir):
                pass


async def test_end_to_end_manifest_immutability_judge_fingerprint_and_manual_audio_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import benchmarks.c3.evaluate as eval_mod

    ds_root = create_synthetic_c3_dataset(tmp_path / "c3_e2e", per_subtask_count=1)
    synth_instances = load_c3_instances(ds_root, language="all", scope="automatic")
    identity = verify_c3_dataset_against_inventory(ds_root, instances=synth_instances)
    assert identity.matches_pinned_revision is False

    judge_cfg_path = tmp_path / "judge.json"
    write_json_atomic(
        judge_cfg_path,
        {
            "name": "local_qwen_judge",
            "model": "Qwen/Qwen3.8-27B",
            "model_revision": "rev-1",
            "base_url": "http://127.0.0.1:30000/v1",
            "enable_thinking": False,
            "decoding": {"temperature": 0.0, "max_tokens": 512, "seed": 7},
        },
    )
    loaded_judges = load_c3_judge_configs(judge_cfg_path)
    assert len(loaded_judges) == 1 and isinstance(loaded_judges[0], C3JudgeEndpointConfig)

    observed_turn_messages: list[list[dict[str, JsonValue]]] = []
    wav_reply_bytes = _make_wav_bytes()
    wav_reply_b64 = base64.b64encode(wav_reply_bytes).decode("ascii")
    wav_reply_sha = hashlib.sha256(wav_reply_bytes).hexdigest()

    async def gen_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "c3-alias"}]})
        if request.url.path.endswith("/v1/audio/transcriptions"):
            return httpx.Response(200, json={"text": "ASR transcribed audio-only reply"})
        body = json.loads(request.content.decode("utf-8"))
        msgs = body["messages"]
        observed_turn_messages.append(msgs)
        turn_no = sum(1 for m in msgs if m["role"] == "user")
        wants_audio = "audio" in (body.get("modalities") or [])
        if wants_audio:
            assert body.get("chat_template_kwargs") == {"use_tts_template": True}
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "<think>internal draft</think>\nSpoken generation text",
                                "audio": {"data": wav_reply_b64},
                            },
                        }
                    ]
                },
            )
        assert body.get("chat_template_kwargs") == {"use_tts_template": True}
        if turn_no == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "audio": {"data": wav_reply_b64},
                            },
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": f"<think>hidden thought {turn_no}</think>\nVisible answer turn {turn_no}",
                        },
                    }
                ]
            },
        )

    async def judge_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body.get("chat_template_kwargs") == {"enable_thinking": False}
        # Hidden <think> from evaluated model MUST NOT leak into judge prompt (Finding #11)!
        assert "hidden thought" not in body["messages"][1]["content"]
        sys_txt = body["messages"][0]["content"]
        verdict = "<think>ok</think>\n最终答案为：是。" if "中文" in sys_txt else "Reasoning.\nThe answer is: yes."
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": verdict},
                    }
                ]
            },
        )

    gen_env_snapshot: dict[str, JsonValue] = {
        "snapshot_role": "benchmark_client_process",
        "repository": {"commit": "111111111111", "branch": "gen-branch", "dirty": False},
        "host": {"platform": "Linux-gen-gpu", "cpu_model": "GenCPU", "logical_cpus": 64, "memory_total_kib": "1024"},
        "gpu": {
            "nvidia_smi_csv": "0, NVIDIA H20",
            "cuda_visible_devices": "0",
            "torch_cuda_build": "13.0",
            "cudnn_version": 92501,
        },
        "packages": {"torch": "2.14.0", "vllm": "0.34.0"},
        "dependency_inventory": {"vllm": "0.34.0"},
        "dependency_freeze_sha256": "abcd1234" * 8,
    }
    score_env_snapshot: dict[str, JsonValue] = {
        "snapshot_role": "benchmark_client_process",
        "repository": {"commit": "222222222222", "branch": "score-branch", "dirty": True},
        "host": {"platform": "Linux-score-cpu", "cpu_model": "ScoreCPU", "logical_cpus": 8, "memory_total_kib": "512"},
        "gpu": {"nvidia_smi_csv": None, "cuda_visible_devices": None, "torch_cuda_build": None, "cudnn_version": None},
        "packages": {"torch": "2.14.0", "vllm": None},
        "dependency_inventory": {"torch": "2.14.0"},
        "dependency_freeze_sha256": "99998888" * 8,
    }

    out_dir = tmp_path / "c3_eval_out"
    monkeypatch.setattr(eval_mod, "collect_runtime_environment_snapshot", lambda: gen_env_snapshot)

    selected_cats = (
        "/ambiguity/phonological/generation",
        "/ambiguity/phonological/pause",
        "/context-dependency/multi-turn",
    )

    # Phase 1: generate with explicit model_profile="minicpm_o" on alias "c3-alias"
    gen_res = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="generate",
            language="english",
            scope="full",
            categories_filter=selected_cats,
            base_url="http://127.0.0.1:8091",
            model_profile="minicpm_o",
            asr_base_url="http://127.0.0.1:8092",
            warmup_requests=1,
            max_concurrency=2,
            strict_dataset_checksums=False,
        ),
        generation_transport=httpx.MockTransport(gen_handler),
    )
    assert gen_res["status"] == "complete"
    assert gen_res["instances_generated"] == 3
    # Verify assistant history sent back on turn 2 had <think> stripped cleanly!
    three_turn_reqs = [m for m in observed_turn_messages if sum(1 for x in m if x["role"] == "user") == 3]
    assert three_turn_reqs and three_turn_reqs[0][1]["content"] == "Visible answer turn 1"

    # Finding #1: Attempting to score/judge with a conflicting --model MUST fail instead of relabeling!
    with pytest.raises(ValueError, match="conflicts with saved run.json model"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                scope="full",
                categories_filter=selected_cats,
                model="some-other-model",
                strict_dataset_checksums=False,
            )
        )

    # Phase 2: judge (1 manual task remains pending -> automatic_judging_complete=True, status='incomplete' per Finding #18!)
    monkeypatch.setattr(eval_mod, "collect_runtime_environment_snapshot", lambda: score_env_snapshot)
    j_res = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="judge",
            language="english",
            scope="full",
            categories_filter=selected_cats,
            judge_config_path=judge_cfg_path,
            strict_dataset_checksums=False,
        ),
        judge_transport=httpx.MockTransport(judge_handler),
    )
    assert j_res["automatic_judging_complete"] is True
    assert j_res["pending_manual_audio_instances"] == 1
    assert j_res["status"] == "incomplete"

    # Finding #2: Changing judge temperature/revision under the same judge name MUST fail in --phase score!
    tampered_judge_cfg = tmp_path / "tampered_judge.json"
    write_json_atomic(
        tampered_judge_cfg,
        {
            "name": "local_qwen_judge",
            "model": "Qwen/Qwen3.8-27B",
            "model_revision": "rev-2-different",
            "base_url": "http://127.0.0.1:30000/v1",
            "enable_thinking": False,
            "decoding": {"temperature": 0.7, "max_tokens": 512, "seed": 7},
        },
    )
    with pytest.raises(ValueError, match="judge_config_sha256 conflicts|configuration conflicts with saved"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                scope="full",
                categories_filter=selected_cats,
                judge_config_path=tampered_judge_cfg,
                strict_dataset_checksums=False,
            )
        )

    # Finding #3: Manual annotations targeting automatic tasks OR wrong audio_sha256 MUST fail!
    bad_manual_auto = tmp_path / "bad_manual_auto.json"
    write_json_atomic(
        bad_manual_auto,
        {"annotations": {"english/ambiguity/phonological/pause/0": {"audio_sha256": wav_reply_sha, "verdict": True}}},
    )
    with pytest.raises(ValueError, match="automatic LLM-judged task"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                scope="full",
                categories_filter=selected_cats,
                manual_annotations_path=bad_manual_auto,
                strict_dataset_checksums=False,
            )
        )

    bad_manual_sha = tmp_path / "bad_manual_sha.json"
    write_json_atomic(
        bad_manual_sha,
        {"annotations": {"english/ambiguity/phonological/generation/0": {"audio_sha256": "0" * 64, "verdict": True}}},
    )
    with pytest.raises(ValueError, match="audio_sha256 mismatch"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                scope="full",
                categories_filter=selected_cats,
                manual_annotations_path=bad_manual_sha,
                strict_dataset_checksums=False,
            )
        )

    # Valid audio-bound manual annotation completes full scoring!
    valid_manual = tmp_path / "valid_manual.json"
    write_json_atomic(
        valid_manual,
        {
            "annotator": "expert-1",
            "annotations": {
                "english/ambiguity/phonological/generation/0": {
                    "audio_sha256": wav_reply_sha,
                    "verdict": "The answer is: yes.",
                }
            },
        },
    )
    score_res = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="score",
            language="english",
            scope="full",
            categories_filter=selected_cats,
            judge_config_path=judge_cfg_path,
            manual_annotations_path=valid_manual,
            strict_dataset_checksums=False,
        )
    )
    assert score_res["status"] == "complete"
    assert score_res["model"] == "c3-alias"
    prov = score_res["provenance"]
    assert isinstance(prov, dict)
    assert prov["environment_source"] == "saved_generation_manifest_client"
    assert prov["repository"] == gen_env_snapshot["repository"]
    assert prov["generation_environment"] == gen_env_snapshot
    assert prov["scoring_environment"] == score_env_snapshot
    artifacts = prov["artifacts"]
    assert isinstance(artifacts, dict) and artifacts["dataset_revision"] is None
    manual_ann = artifacts["manual_annotations"]
    assert isinstance(manual_ann, dict) and manual_ann["annotator"] == "expert-1"

    assert main([]) == 0


async def test_offline_score_retains_completely_failed_judge_and_enforces_row_fingerprint(
    tmp_path: Path,
) -> None:
    """Regressions for Round-2 Findings #1, #2, and #3."""
    ds_root = create_synthetic_c3_dataset(tmp_path / "c3_r2_judges", per_subtask_count=1)
    out_dir = tmp_path / "out_r2_judges"

    async def gen_ok(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-Omni-30B-A3B-Instruct"}]})
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Valid reply"}}]},
        )

    await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="generate",
            language="english",
            categories_filter=("/ambiguity/phonological/pause", "/ambiguity/phonological/stress"),
            base_url="http://127.0.0.1:8091",
            warmup_requests=0,
            strict_dataset_checksums=False,
        ),
        generation_transport=httpx.MockTransport(gen_ok),
    )

    dual_judge_path = tmp_path / "dual_judges.json"
    write_json_atomic(
        dual_judge_path,
        {
            "judges": [
                {
                    "name": "judge_a",
                    "model": "Qwen/Qwen3.8-27B",
                    "base_url": "http://127.0.0.1:30001/v1",
                    "enable_thinking": False,
                    "decoding": {"temperature": 0.0, "max_tokens": 256, "seed": 1},
                },
                {
                    "name": "judge_b",
                    "model": "Qwen/Qwen3.8-27B",
                    "base_url": "http://127.0.0.1:30002/v1",
                    "enable_thinking": False,
                    "decoding": {"temperature": 0.0, "max_tokens": 256, "seed": 2},
                },
            ]
        },
    )

    # Judge A succeeds on `/pause`; Judge B fails on every request (500).
    async def judge_ab_handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 30002:
            return httpx.Response(500, text="Judge B unavailable")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "The answer is: yes."}}
                ]
            },
        )

    j_res = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="judge",
            language="english",
            categories_filter=("/ambiguity/phonological/pause",),
            judge_config_path=dual_judge_path,
            strict_dataset_checksums=False,
        ),
        judge_transport=httpx.MockTransport(judge_ab_handler),
    )
    assert j_res["status"] == "incomplete"

    # Finding #1: Offline `--phase score` WITHOUT `--judge-config` MUST keep completely failed `judge_b`
    # and report status == "incomplete" instead of silently dropping `judge_b`!
    score_no_cfg = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="score",
            language="english",
            categories_filter=("/ambiguity/phonological/pause",),
            strict_dataset_checksums=False,
        )
    )
    assert score_no_cfg["status"] == "incomplete"
    cov = score_no_cfg["coverage"]
    assert isinstance(cov, dict) and cov["pending_judgments"] == 1

    # Finding #3: Judging disjoint category `/stress` with modified `judge_a` temperature MUST fail BEFORE any HTTP call!
    disjoint_cfg_path = tmp_path / "disjoint_bad_judge.json"
    write_json_atomic(
        disjoint_cfg_path,
        {
            "name": "judge_a",
            "model": "Qwen/Qwen3.8-27B",
            "base_url": "http://127.0.0.1:30001/v1",
            "enable_thinking": False,
            "decoding": {"temperature": 0.9, "max_tokens": 256, "seed": 1},
        },
    )
    http_calls = 0

    async def fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(500)

    with pytest.raises(ValueError, match="judge_config_sha256|judge_manifest"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="judge",
                language="english",
                categories_filter=("/ambiguity/phonological/stress",),
                judge_config_path=disjoint_cfg_path,
                strict_dataset_checksums=False,
            ),
            judge_transport=httpx.MockTransport(fail_if_called),
        )
    assert http_calls == 0

    # Finding #2: Mutating `judge_model` or `judge_decoding.temperature` in `judgments.json` WITHOUT updating
    # `judge_config_sha256` MUST be caught by canonical SHA-256 recomputation!
    judgments_file = out_dir / "judgments.json"
    orig_rows = json.loads(judgments_file.read_text(encoding="utf-8"))
    tampered_rows = json.loads(json.dumps(orig_rows))
    tampered_rows[0]["judge_model"] = "forged-other-judge"
    write_json_atomic(judgments_file, tampered_rows)
    with pytest.raises(ValueError, match="Tampered judge metadata"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                strict_dataset_checksums=False,
            )
        )


async def test_manifest_input_immutability_null_launch_modalities_none_and_audio_validation(
    tmp_path: Path,
) -> None:
    """Regressions for Round-2 Findings #4, #5, #6, #7, #8, and #9."""
    import benchmarks.c3.dataset as ds_mod

    ds_root = create_synthetic_c3_dataset(tmp_path / "c3_r2_misc", per_subtask_count=1)
    out_dir = tmp_path / "out_r2_misc"

    # Finding #6: `modalities=None` (`--modalities none`) with `warmup_requests=1` on `minicpm_o` profile
    # MUST omit BOTH `modalities` and `chat_template_kwargs` on warmup AND measured requests!
    seen_payloads: list[dict[str, JsonValue]] = []

    async def minicpm_none_mod_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "openbmb/MiniCPM-o-4_5"}]})
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "Truncated ans"}}]
            },
        )

    await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="generate",
            language="english",
            categories_filter=("/ambiguity/phonological/pause", "/ambiguity/phonological/stress"),
            base_url="http://127.0.0.1:8091",
            model_profile="minicpm_o",
            modalities=None,
            warmup_requests=1,
            allow_truncated_generations=True,
            strict_dataset_checksums=False,
        ),
        generation_transport=httpx.MockTransport(minicpm_none_mod_handler),
    )
    # 1 warmup + 2 measured = 3 requests, none may contain 'modalities' or 'chat_template_kwargs'!
    assert len(seen_payloads) == 3
    for pl in seen_payloads:
        assert "modalities" not in pl
        assert "chat_template_kwargs" not in pl
    assert build_model_chat_template_kwargs("minicpm_o", ["text"], enable_thinking=False) == {
        "use_tts_template": True,
        "enable_thinking": False,
    }
    assert build_model_chat_template_kwargs("qwen3_omni", ["text"], enable_thinking=False) == {
        "enable_thinking": False,
    }
    assert build_model_chat_template_kwargs("standard", ["text"], enable_thinking=False) is None

    # Finding #5: Generation had `launch_command=None`; attempting to inject `--launch-command` during score MUST fail!
    with pytest.raises(ValueError, match="launch-command conflicts"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                launch_command="vllm serve openbmb/MiniCPM-o-4_5 --omni",
                strict_dataset_checksums=False,
            )
        )

    # Proper unchanged subset (`is_subset_of_saved_generation=True`) succeeds and reports truncated_generations:
    sub_score = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="score",
            language="english",
            categories_filter=("/ambiguity/phonological/pause",),
            strict_dataset_checksums=False,
        )
    )
    sub_prov = sub_score["provenance"]
    assert isinstance(sub_prov, dict)
    sub_art = sub_prov["artifacts"]
    assert isinstance(sub_art, dict) and sub_art["is_subset_of_saved_generation"] is True
    sub_cov = sub_score["coverage"]
    assert isinstance(sub_cov, dict) and sub_cov["truncated_generations"] == ["english/ambiguity/phonological/pause/0"]

    # Finding #8: Stripping `truncated_turns` to `[]` while `finish_reasons==['length']` MUST be rejected!
    preds_file = out_dir / "predictions.json"
    orig_preds = json.loads(preds_file.read_text(encoding="utf-8"))
    bad_preds = json.loads(json.dumps(orig_preds))
    bad_preds["english/ambiguity/phonological/pause/0"]["truncated_turns"] = []
    write_json_atomic(preds_file, bad_preds)
    with pytest.raises(ValueError, match="inconsistent truncated_turns"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                strict_dataset_checksums=False,
            )
        )
    write_json_atomic(preds_file, orig_preds)

    # Finding #4: Modifying a selected reference JSON after generation MUST fail offline manifest input verification!
    pause_json = ds_root / "english/text/ambiguity/phonological/pause.json"
    pause_rows = json.loads(pause_json.read_text(encoding="utf-8"))
    pause_rows[0]["notation"] = "Modified reference notation after generation!"
    write_json_atomic(pause_json, pause_rows)
    with pytest.raises(ValueError, match="changed after generation"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                strict_dataset_checksums=False,
            )
        )

    # Finding #7: Invalid base64, empty audio bytes, or non-audio bytes in `message.audio.data` MUST fail generation!
    for bad_audio_data in ("!!!!", base64.b64encode(b"not-a-valid-wav-file").decode("ascii")):
        bad_out = tmp_path / f"bad_audio_{abs(hash(bad_audio_data))}"

        async def bad_audio_handler(
            request: httpx.Request,
            payload_b64: str = bad_audio_data,
        ) -> httpx.Response:
            if request.url.path.endswith("/v1/models"):
                return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-Omni-30B-A3B-Instruct"}]})
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "Spoken text",
                                "audio": {"data": payload_b64},
                            },
                        }
                    ]
                },
            )

        bad_gen = await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=bad_out,
                phase="generate",
                language="english",
                scope="full",
                categories_filter=("/ambiguity/phonological/generation",),
                base_url="http://127.0.0.1:8091",
                warmup_requests=0,
                strict_dataset_checksums=False,
            ),
            generation_transport=httpx.MockTransport(bad_audio_handler),
        )
        assert bad_gen["status"] == "incomplete"
        assert bad_gen["instances_generated"] == 0

    # Finding #9: Simulate a concurrent actor replacing an intermediate subdir with a symlink AFTER `resolve_safe_output_path`
    # and confirm descriptor-anchored `O_NOFOLLOW` traversal aborts WITHOUT touching outside victim file!
    race_root = tmp_path / "race_out"
    race_root.mkdir()
    outside_target = tmp_path / "outside_dir"
    outside_target.mkdir()
    victim_file = outside_target / "pwned.txt"

    real_resolve = ds_mod.resolve_safe_output_path

    def racing_resolve(output_root: Path, relative_posix_path: str) -> Path:
        res = real_resolve(output_root, relative_posix_path)
        # Immediately after path check succeeds, replace intermediate dir `sub` with a symlink to `outside_target`!
        sub_dir = output_root / "sub"
        if not sub_dir.exists():
            sub_dir.symlink_to(outside_target)
        return res

    orig_fn = ds_mod.resolve_safe_output_path
    ds_mod.resolve_safe_output_path = racing_resolve
    try:
        with pytest.raises(ValueError, match="Symlink or non-directory component rejected"):
            write_bytes_atomic(race_root, "sub/pwned.txt", b"exploit")
    finally:
        ds_mod.resolve_safe_output_path = orig_fn
    assert not victim_file.exists()


async def test_round3_fallback_global_roster_standard_thinking_binding_and_manifest_fingerprint(
    tmp_path: Path,
) -> None:
    """Regressions for Round-3 Findings #1, #2, and #3."""
    ds_root = create_synthetic_c3_dataset(tmp_path / "c3_r3_reg", per_subtask_count=1)
    out_dir = tmp_path / "out_r3_reg"

    async def gen_ok(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-Omni-30B-A3B-Instruct"}]})
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Valid reply"}}]},
        )

    await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="generate",
            language="english",
            categories_filter=("/ambiguity/phonological/pause", "/ambiguity/phonological/stress"),
            base_url="http://127.0.0.1:8091",
            warmup_requests=0,
            strict_dataset_checksums=False,
        ),
        generation_transport=httpx.MockTransport(gen_ok),
    )

    dual_std_judge_path = tmp_path / "dual_std_judges.json"
    write_json_atomic(
        dual_std_judge_path,
        {
            "judges": [
                {
                    "name": "std_judge_a",
                    "model": "gpt-4o-mini",
                    "base_url": "http://127.0.0.1:31001/v1",
                    "request_profile": "standard",
                    "enable_thinking": False,
                    "decoding": {"temperature": 0.0, "max_tokens": 256, "seed": 7},
                },
                {
                    "name": "std_judge_b",
                    "model": "gpt-4o-mini",
                    "base_url": "http://127.0.0.1:31002/v1",
                    "request_profile": "standard",
                    "enable_thinking": False,
                    "decoding": {"temperature": 0.0, "max_tokens": 256, "seed": 8},
                },
            ]
        },
    )

    async def judge_std_handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 31002:
            return httpx.Response(500, text="std_judge_b failed")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "The answer is: yes."}}
                ]
            },
        )

    # Judge A succeeds on `/pause`; Judge B fails on `/pause` and `/stress`.
    await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="judge",
            language="english",
            categories_filter=("/ambiguity/phonological/pause", "/ambiguity/phonological/stress"),
            judge_config_path=dual_std_judge_path,
            strict_dataset_checksums=False,
        ),
        judge_transport=httpx.MockTransport(judge_std_handler),
    )

    # Round-3 #3: Tampering `model` of completely failed `std_judge_b` in `judge_manifest.json`
    # WITHOUT updating `config_sha256` MUST fail BOTH without and with `--judge-config`!
    manifest_file = out_dir / "judge_manifest.json"
    orig_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    tampered_manifest = json.loads(json.dumps(orig_manifest))
    for entry in tampered_manifest["judges"]:
        if entry["name"] == "std_judge_b":
            entry["model"] = "tampered-judge-model"
    write_json_atomic(manifest_file, tampered_manifest)

    with pytest.raises(ValueError, match="Tampered judge metadata"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                strict_dataset_checksums=False,
            )
        )
    with pytest.raises(ValueError, match="Tampered judge metadata"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                judge_config_path=dual_std_judge_path,
                strict_dataset_checksums=False,
            )
        )
    write_json_atomic(manifest_file, orig_manifest)

    # Round-3 #2: Mutating ONLY `judge_enable_thinking` on a `standard`-profile judgment row
    # (where `judge_chat_template_kwargs` is `null`) MUST invalidate `judge_config_sha256` and be rejected!
    judgments_file = out_dir / "judgments.json"
    orig_rows = json.loads(judgments_file.read_text(encoding="utf-8"))
    bad_think_rows = json.loads(json.dumps(orig_rows))
    assert bad_think_rows[0]["judge_effective_profile"] == "standard"
    assert bad_think_rows[0]["judge_chat_template_kwargs"] is None
    bad_think_rows[0]["judge_enable_thinking"] = True
    write_json_atomic(judgments_file, bad_think_rows)
    with pytest.raises(ValueError, match="Tampered judge metadata"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                strict_dataset_checksums=False,
            )
        )
    write_json_atomic(judgments_file, orig_rows)

    # Round-3 #1: Absent-manifest fallback with a judge represented EXCLUSIVELY outside the selected subset:
    # Keep `std_judge_a` only on `/pause`, `std_judge_b` only as a failure on `/stress`, remove `judge_manifest.json`,
    # and score `/pause` without `--judge-config`. `std_judge_b` MUST remain in the global roster (`incomplete`)!
    manifest_file.unlink()
    pause_only_rows = [r for r in orig_rows if r["key"] == "english/ambiguity/phonological/pause/0"]
    write_json_atomic(judgments_file, pause_only_rows)
    write_json_atomic(
        out_dir / "judge_failures.json",
        {"std_judge_b::english/ambiguity/phonological/stress/0": "HTTPStatusError: 500"},
    )
    fallback_subset_score = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="score",
            language="english",
            categories_filter=("/ambiguity/phonological/pause",),
            strict_dataset_checksums=False,
        )
    )
    assert fallback_subset_score["status"] == "incomplete"
    fb_cov = fallback_subset_score["coverage"]
    assert isinstance(fb_cov, dict) and fb_cov["pending_judgments"] == 1
    langs_blk = fallback_subset_score["languages"]
    assert isinstance(langs_blk, dict)
    en_blk = langs_blk["english"]
    assert isinstance(en_blk, dict)
    micro_blk = en_blk["micro_accuracy"]
    assert isinstance(micro_blk, dict)
    by_j = micro_blk["by_judge"]
    assert isinstance(by_j, dict)
    assert set(by_j.keys()) == {"std_judge_a", "std_judge_b"}
    std_b = by_j["std_judge_b"]
    assert isinstance(std_b, dict)
    assert std_b["pending"] == 1

    # Round-4 #1: When `judge_manifest.json` is absent, a rejected `--phase score --judge-config ...`
    # MUST NOT create `judge_manifest.json` or break subsequent config-free fallback scoring!
    conflicting_score_cfg = tmp_path / "conflicting_std_judge_a.json"
    write_json_atomic(
        conflicting_score_cfg,
        {
            "name": "std_judge_a",
            "model": "gpt-4o-mini",
            "base_url": "http://127.0.0.1:31001/v1",
            "request_profile": "standard",
            "enable_thinking": False,
            "decoding": {"temperature": 0.7, "max_tokens": 256, "seed": 7},
        },
    )
    assert not manifest_file.exists()
    with pytest.raises(ValueError, match="judge_config_sha256 conflicts"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                judge_config_path=conflicting_score_cfg,
                strict_dataset_checksums=False,
            )
        )
    assert not manifest_file.exists()
    still_valid_fallback = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="score",
            language="english",
            categories_filter=("/ambiguity/phonological/pause",),
            strict_dataset_checksums=False,
        )
    )
    assert still_valid_fallback["status"] == "incomplete"

    # Round-4 #2: Mutating ONLY `base_url` in `judge_manifest.json` (while leaving `endpoint_sha256`
    # and `config_sha256` unchanged) MUST be caught in offline scoring (with & without `--judge-config`)
    # AND in `--phase judge` BEFORE any HTTP call!
    bad_url_manifest = json.loads(json.dumps(orig_manifest))
    for entry in bad_url_manifest["judges"]:
        if entry["name"] == "std_judge_b":
            entry["base_url"] = "http://127.0.0.1:39999/v1"
    write_json_atomic(manifest_file, bad_url_manifest)

    with pytest.raises(ValueError, match="Tampered judge manifest base_url"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                strict_dataset_checksums=False,
            )
        )
    with pytest.raises(ValueError, match="Tampered judge manifest base_url"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="score",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                judge_config_path=dual_std_judge_path,
                strict_dataset_checksums=False,
            )
        )

    judge_http_hits = 0

    async def never_hit_judge(request: httpx.Request) -> httpx.Response:
        nonlocal judge_http_hits
        judge_http_hits += 1
        return httpx.Response(500)

    with pytest.raises(ValueError, match="Tampered judge manifest base_url"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=out_dir,
                phase="judge",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                judge_config_path=dual_std_judge_path,
                strict_dataset_checksums=False,
            ),
            judge_transport=httpx.MockTransport(never_hit_judge),
        )
    assert judge_http_hits == 0

    # Round-5 #2: Recreating an absent `judge_manifest.json` via cache-only `--phase judge` for `std_judge_a`
    # MUST NOT drop `std_judge_b` (present in `judge_failures.json`) during subsequent config-free scoring!
    manifest_file.unlink()
    single_a_cfg_path = tmp_path / "single_std_judge_a_mixed_case.json"
    write_json_atomic(
        single_a_cfg_path,
        {
            "name": "std_judge_a",
            "model": "gpt-4o-mini",
            # Round-5 #1: Mixed-case hostname + leading-zero port normalizes identically in endpoint_sha256 & manifest!
            "base_url": "http://127.0.0.1:031001/v1/",
            "request_profile": "standard",
            "enable_thinking": False,
            "decoding": {"temperature": 0.0, "max_tokens": 256, "seed": 7},
        },
    )
    cache_only_j = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="judge",
            language="english",
            categories_filter=("/ambiguity/phonological/pause",),
            judge_config_path=single_a_cfg_path,
            strict_dataset_checksums=False,
        ),
        judge_transport=httpx.MockTransport(never_hit_judge),
    )
    assert cache_only_j["status"] == "complete"
    assert judge_http_hits == 0
    assert manifest_file.is_file()

    # Config-free scoring MUST still retain `std_judge_b` from `judge_failures.json` (`incomplete`)!
    post_partial_manifest_score = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            phase="score",
            language="english",
            categories_filter=("/ambiguity/phonological/pause",),
            strict_dataset_checksums=False,
        )
    )
    assert post_partial_manifest_score["status"] == "incomplete"
    post_cov = post_partial_manifest_score["coverage"]
    assert isinstance(post_cov, dict) and post_cov["pending_judgments"] == 1

    # Round-5 #1 positive end-to-end round-trip with mixed-case hostname `http://LOCALHOST:031005/v1/`:
    mixed_out = tmp_path / "out_r5_mixed_host"
    mixed_judge_cfg = tmp_path / "mixed_host_judge.json"
    write_json_atomic(
        mixed_judge_cfg,
        {
            "name": "mixed_host_judge",
            "model": "Qwen/Qwen3.8-27B",
            "base_url": "http://LOCALHOST:031005/v1/",
            "enable_thinking": False,
            "decoding": {"temperature": 0.0, "max_tokens": 256, "seed": 1},
        },
    )

    async def mixed_judge_ok(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "The answer is: yes."}}
                ]
            },
        )

    mixed_all = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=mixed_out,
            phase="all",
            language="english",
            categories_filter=("/ambiguity/phonological/pause",),
            base_url="http://LOCALHOST:08091/v1/",
            warmup_requests=0,
            judge_config_path=mixed_judge_cfg,
            strict_dataset_checksums=False,
        ),
        generation_transport=httpx.MockTransport(gen_ok),
        judge_transport=httpx.MockTransport(mixed_judge_ok),
    )
    assert mixed_all["status"] == "complete"
    mixed_rescore = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=mixed_out,
            phase="score",
            language="english",
            categories_filter=("/ambiguity/phonological/pause",),
            strict_dataset_checksums=False,
        )
    )
    assert mixed_rescore["status"] == "complete"


async def test_enable_thinking_measured_forwarding_generation_fingerprint_and_per_language_partial(
    tmp_path: Path,
) -> None:
    """Regressions for measured `enable_thinking` forwarding, `run.json` <-> `predictions.json`
    `generation_config_sha256` binding, and per-language `[PARTIAL]` rendering."""
    ds_root = create_synthetic_c3_dataset(tmp_path / "c3_gen_bind", per_subtask_count=1)

    # 1. Verify `enable_thinking` (`auto` / `true` / `false`) is forwarded identically to BOTH
    #    warmup and measured requests, persisted in `run.json`, and stored in `predictions.json`:
    for mode_label, think_flag, expected_kw in (
        ("auto", None, {"use_tts_template": True}),
        ("false", False, {"use_tts_template": True, "enable_thinking": False}),
        ("true", True, {"use_tts_template": True, "enable_thinking": True}),
    ):
        captured_chat_payloads: list[dict[str, JsonValue]] = []

        async def capture_gen(
            request: httpx.Request,
            bucket: list[dict[str, JsonValue]] = captured_chat_payloads,
        ) -> httpx.Response:
            if request.url.path.endswith("/v1/models"):
                return httpx.Response(200, json={"data": [{"id": "openbmb/MiniCPM-o-4_5"}]})
            bucket.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Direct ans"}}]
                },
            )

        mode_out = tmp_path / f"out_think_{mode_label}"
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=mode_out,
                phase="generate",
                language="english",
                categories_filter=("/ambiguity/phonological/pause", "/ambiguity/phonological/stress"),
                base_url="http://127.0.0.1:8091",
                model="openbmb/MiniCPM-o-4_5",
                model_profile="minicpm_o",
                modalities=("text",),
                enable_thinking=think_flag,
                warmup_requests=1,
                strict_dataset_checksums=False,
            ),
            generation_transport=httpx.MockTransport(capture_gen),
        )
        # 1 warmup + 2 measured = 3 requests; EVERY request must carry `expected_kw`!
        assert len(captured_chat_payloads) == 3
        for req_pl in captured_chat_payloads:
            assert req_pl.get("chat_template_kwargs") == expected_kw

        saved_run = json.loads((mode_out / "run.json").read_text(encoding="utf-8"))
        saved_preds = json.loads((mode_out / "predictions.json").read_text(encoding="utf-8"))
        assert saved_run["enable_thinking"] is think_flag
        assert saved_run["effective_chat_template_kwargs"] == expected_kw
        gen_sha = saved_run["generation_config_sha256"]
        assert isinstance(gen_sha, str) and len(gen_sha) == 64
        for pred_row in saved_preds.values():
            assert pred_row["effective_enable_thinking"] is think_flag
            assert pred_row["effective_chat_template_kwargs"] == expected_kw
            assert pred_row["generation_config_sha256"] == gen_sha

    # 2. Mutating `run.json["model"]` or `run.json["temperature"]` on disk MUST fail offline `--phase score`
    #    even when `--model` is omitted on the scoring CLI!
    target_out = tmp_path / "out_think_false"
    run_file = target_out / "run.json"
    orig_run = json.loads(run_file.read_text(encoding="utf-8"))

    for field_key, mutated_val in (("model", "forged/Other-Model"), ("temperature", 0.9)):
        bad_run = json.loads(json.dumps(orig_run))
        bad_run[field_key] = mutated_val
        write_json_atomic(run_file, bad_run)
        with pytest.raises(ValueError, match="Inconsistent|generation_config_sha256"):
            await run_c3_evaluation(
                C3EvalConfig(
                    dataset_root=ds_root,
                    output_dir=target_out,
                    phase="score",
                    language="english",
                    categories_filter=("/ambiguity/phonological/pause",),
                    strict_dataset_checksums=False,
                )
            )
    write_json_atomic(run_file, orig_run)

    # Also mutating `generation_config_sha256` inside `predictions.json` MUST be rejected!
    preds_file = target_out / "predictions.json"
    orig_preds = json.loads(preds_file.read_text(encoding="utf-8"))
    bad_preds = json.loads(json.dumps(orig_preds))
    bad_preds["english/ambiguity/phonological/pause/0"]["generation_config_sha256"] = "0" * 64
    write_json_atomic(preds_file, bad_preds)
    with pytest.raises(ValueError, match="generation_config_sha256"):
        await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=target_out,
                phase="score",
                language="english",
                categories_filter=("/ambiguity/phonological/pause",),
                strict_dataset_checksums=False,
            )
        )
    write_json_atomic(preds_file, orig_preds)

    # 3. Bilingual run where English is 100% complete and Chinese fails generation:
    #    `RESULTS.md` MUST render `| english |` (NOT `english [PARTIAL]`) and `| chinese [PARTIAL] |`!
    biling_out = tmp_path / "out_bilingual_partial"
    j_cfg = tmp_path / "biling_judge.json"
    write_json_atomic(
        j_cfg,
        {
            "name": "biling_judge",
            "model": "Qwen/Qwen3.8-27B",
            "base_url": "http://127.0.0.1:31099/v1",
            "enable_thinking": False,
            "decoding": {"temperature": 0.0, "max_tokens": 256, "seed": 1},
        },
    )
    # Give Chinese pause audio distinct valid WAV bytes so English and Chinese requests are distinguishable!
    zh_distinct_wav = _make_wav_bytes(sample_rate_hz=24000, duration_s=0.25)
    (ds_root / "chinese/speech/ambiguity/phonological/pause/0.mp3").write_bytes(zh_distinct_wav)
    en_pause_mp3_b64 = base64.b64encode(
        (ds_root / "english/speech/ambiguity/phonological/pause/0.mp3").read_bytes()
    ).decode("ascii")
    zh_pause_mp3_b64 = base64.b64encode(zh_distinct_wav).decode("ascii")
    assert en_pause_mp3_b64 != zh_pause_mp3_b64

    async def biling_gen_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-Omni-30B-A3B-Instruct"}]})
        raw = request.content.decode("utf-8")
        if en_pause_mp3_b64 in raw:
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "EN ok"}}]},
            )
        assert zh_pause_mp3_b64 in raw
        # Chinese instance hits max_tokens truncation -> failed generation
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "ZH trunc"}}]},
        )

    async def biling_judge_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "The answer is: yes."}}
                ]
            },
        )

    biling_res = await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=biling_out,
            phase="all",
            language="all",
            categories_filter=("/ambiguity/phonological/pause",),
            base_url="http://127.0.0.1:8091",
            warmup_requests=0,
            judge_config_path=j_cfg,
            strict_dataset_checksums=False,
        ),
        generation_transport=httpx.MockTransport(biling_gen_handler),
        judge_transport=httpx.MockTransport(biling_judge_handler),
    )
    assert biling_res["status"] == "incomplete"
    biling_cov = biling_res["coverage"]
    assert isinstance(biling_cov, dict)
    assert biling_cov["instances_generated"] == 1
    assert biling_cov["missing_generations"] == ["chinese/ambiguity/phonological/pause/0"]
    assert "chinese/ambiguity/phonological/pause/0" in biling_cov["failed_generations"]  # type: ignore[operator]
    assert biling_cov["pending_judgments"] == 1
    assert biling_cov["failed_judgments"] == {}
    results_md = (biling_out / "RESULTS.md").read_text(encoding="utf-8")
    assert "| english | 1 | 100.00% | 100.00% |" in results_md
    assert "| chinese [PARTIAL] | 1 | pending (1) | pending (1) |" in results_md


async def test_review_bot_guards_scope_partial_retain_audio_prompt_sha_and_audio_headers(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regressions for all 8 Omni ReviewBot findings:
    1. Bare `--scope partial` rejected at config init without subset flags;
    2. `--no-retain-audio` rejected at config init whenever selected subtasks include manual audio generation;
    3. `--phase all` without `--judge-config` emits an explicit startup warning naming `--judge-config`;
    4. Pinned SHA-256 of canonical `step-out/C3/prompts.json` templates verified in-repo;
    5. Strict 24 kHz mono audio header enforcement and `audio_inventory.json` self-consistency checks.
    """
    assert compute_c3_prompt_bundle_sha256() == C3_PINNED_PROMPT_BUNDLE_SHA256

    ds_root = create_synthetic_c3_dataset(tmp_path / "c3_bot_guards", per_subtask_count=1)
    out_dir = tmp_path / "out_bot_guards"

    # 1. Bare `--scope partial` without `--mini` / `--categories` / `--max-instances-per-subtask` fails fast:
    with pytest.raises(ValueError, match="--scope partial requires at least one subset selector"):
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=out_dir,
            scope="partial",
            base_url="http://127.0.0.1:8091",
            strict_dataset_checksums=False,
        )

    # 2. `--no-retain-audio` fails fast on BOTH `--scope full` and `--scope partial` selecting manual subtasks
    #    during generation phases (`all` / `generate`), while offline `judge` / `score` phases remain allowed:
    for manual_cfg_kwargs in (
        {"scope": "full"},
        {"scope": "partial", "mini": True},
        {"scope": "partial", "categories_filter": ("/ambiguity/phonological/generation",)},
    ):
        for gen_phase in ("all", "generate"):
            with pytest.raises(ValueError, match="--no-retain-audio is incompatible"):
                C3EvalConfig(
                    dataset_root=ds_root,
                    output_dir=out_dir,
                    phase=gen_phase,  # type: ignore[arg-type]
                    base_url="http://127.0.0.1:8091",
                    retain_generated_audio=False,
                    strict_dataset_checksums=False,
                    **manual_cfg_kwargs,  # type: ignore[arg-type]
                )

    # Offline `--phase score` on a manual-containing `--scope partial` selection with `retain_generated_audio=False`
    # succeeds when generation previously retained the required WAV on disk:
    manual_partial_out = tmp_path / "out_manual_partial"
    manual_wav_bytes = _make_wav_bytes()
    manual_wav_b64 = base64.b64encode(manual_wav_bytes).decode("ascii")
    manual_wav_sha = hashlib.sha256(manual_wav_bytes).hexdigest()

    async def manual_gen_ok(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-Omni-30B-A3B-Instruct"}]})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Spoken generation reply",
                            "audio": {"data": manual_wav_b64},
                        },
                    }
                ]
            },
        )

    await run_c3_evaluation(
        C3EvalConfig(
            dataset_root=ds_root,
            output_dir=manual_partial_out,
            phase="generate",
            language="english",
            scope="partial",
            categories_filter=("/ambiguity/phonological/generation",),
            base_url="http://127.0.0.1:8091",
            retain_generated_audio=True,
            warmup_requests=0,
            strict_dataset_checksums=False,
        ),
        generation_transport=httpx.MockTransport(manual_gen_ok),
    )
    manual_partial_ann = tmp_path / "manual_partial_ann.json"
    write_json_atomic(
        manual_partial_ann,
        {
            "annotator": "expert-1",
            "annotations": {
                "english/ambiguity/phonological/generation/0": {
                    "audio_sha256": manual_wav_sha,
                    "verdict": True,
                }
            },
        },
    )
    for offline_retain_flag in (True, False):
        offline_manual_score = await run_c3_evaluation(
            C3EvalConfig(
                dataset_root=ds_root,
                output_dir=manual_partial_out,
                phase="score",
                language="english",
                scope="partial",
                categories_filter=("/ambiguity/phonological/generation",),
                retain_generated_audio=offline_retain_flag,
                manual_annotations_path=manual_partial_ann,
                strict_dataset_checksums=False,
            )
        )
        assert offline_manual_score["status"] == "complete"

    # Automatic subsets (`--scope automatic --mini`) exclude manual subtasks and allow `--no-retain-audio`:
    valid_no_retain = C3EvalConfig(
        dataset_root=ds_root,
        output_dir=out_dir,
        phase="all",
        language="english",
        scope="automatic",
        categories_filter=("/ambiguity/phonological/pause",),
        base_url="http://127.0.0.1:8091",
        retain_generated_audio=False,
        warmup_requests=0,
        strict_dataset_checksums=False,
    )

    # 3. `--phase all` without `--judge-config` logs an explicit warning naming `--judge-config`:
    async def simple_gen(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-Omni-30B-A3B-Instruct"}]})
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Direct reply"}}]},
        )

    with caplog.at_level("WARNING", logger="benchmarks.c3.evaluate"):
        unjudged_res = await run_c3_evaluation(
            valid_no_retain,
            generation_transport=httpx.MockTransport(simple_gen),
        )
    assert unjudged_res["status"] == "incomplete"
    assert any("--phase all without --judge-config skips LLM judging" in rec.message for rec in caplog.records)

    # 4. Non-24kHz or stereo audio on `--no-strict-checksums` fixtures is rejected by `verify_c3_dataset_against_inventory`:
    bad_sr_ds = create_synthetic_c3_dataset(tmp_path / "c3_bad_sr", per_subtask_count=1)
    (bad_sr_ds / "english/speech/ambiguity/phonological/pause/0.mp3").write_bytes(
        _make_wav_bytes(sample_rate_hz=16000, duration_s=0.1)
    )
    pause_insts = load_c3_instances(
        bad_sr_ds,
        language="english",
        categories_filter=("/ambiguity/phonological/pause",),
    )
    with pytest.raises(ValueError, match="must be non-empty 24000 Hz 1-channel"):
        verify_c3_dataset_against_inventory(bad_sr_ds, instances=pause_insts, verify_audio_headers=True)

    # 5. Tampered `audio_count` or `audio_inventory_sha256` in inventory JSON is rejected:
    raw_inv = json.loads(
        (Path(__file__).resolve().parents[2] / "benchmarks/c3/audio_inventory.json").read_text(encoding="utf-8")
    )
    bad_count_inv = tmp_path / "bad_count_inv.json"
    write_json_atomic(bad_count_inv, {**raw_inv, "audio_count": 999})
    with pytest.raises(ValueError, match="audio_count mismatch"):
        load_pinned_c3_inventory(bad_count_inv)

    bad_sha_inv = tmp_path / "bad_sha_inv.json"
    write_json_atomic(bad_sha_inv, {**raw_inv, "audio_inventory_sha256": "0" * 64})
    with pytest.raises(ValueError, match="audio_inventory_sha256 mismatch"):
        load_pinned_c3_inventory(bad_sha_inv)
