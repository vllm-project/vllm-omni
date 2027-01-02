# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deterministic L1 CPU unit and MockTransport/SSE tests for C3 (`vllm bench serve` & `vllm bench c3`)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import io
import json
import logging
import subprocess
import sys
import traceback
import types
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiohttp
import httpx
import numpy as np
import pytest
import soundfile
from aiohttp import web
from pydantic import JsonValue

try:
    import vllm.config.lora as _vllm_lora_probe  # noqa: F401

    _HAS_REAL_VLLM = True
except ImportError:  # pragma: no cover - lightweight CPU hosts or tests/benchmarks/conftest.py stub
    _HAS_REAL_VLLM = False

if not _HAS_REAL_VLLM:  # pragma: no cover
    if "vllm.benchmarks.datasets" not in sys.modules:
        _spec = importlib.util.spec_from_file_location("_bench_conftest", Path(__file__).with_name("conftest.py"))
        assert _spec is not None and _spec.loader is not None
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_spec.name] = _mod
        _spec.loader.exec_module(_mod)
    _ROOT = Path(__file__).resolve().parents[2]
    for _pkg_name, _rel in (
        ("vllm_omni", "vllm_omni"),
        ("vllm_omni.entrypoints", "vllm_omni/entrypoints"),
        ("vllm_omni.entrypoints.cli", "vllm_omni/entrypoints/cli"),
    ):
        if _pkg_name not in sys.modules:
            _pkg = types.ModuleType(_pkg_name)
            _pkg.__path__ = [str(_ROOT / _rel)]
            sys.modules[_pkg_name] = _pkg
    _vllm_root = sys.modules["vllm"]
    for _k, _v in (("__path__", []), ("__version__", "0.0.0"), ("__version_tuple__", (0, 0, 0))):
        if not hasattr(_vllm_root, _k):
            setattr(_vllm_root, _k, _v)
    _sample_cls = getattr(sys.modules["vllm.benchmarks.datasets"], "SampleRequest")
    for _attr in ("lora_request", "request_overrides", "chat_messages"):
        if not hasattr(_sample_cls, _attr):
            setattr(_sample_cls, _attr, None)
    for _parent_name in ("vllm.transformers_utils", "vllm.entrypoints", "vllm.entrypoints.cli", "vllm.utils"):
        if _parent_name not in sys.modules:
            _parent_mod = types.ModuleType(_parent_name)
            _parent_mod.__path__ = []
            sys.modules[_parent_name] = _parent_mod
    for _leaf, _sym, _val in (
        ("vllm.transformers_utils.repo_utils", "hf_fs", lambda: None),
        ("vllm.entrypoints.cli.types", "CLISubcommand", object),
        ("vllm.logger", "init_logger", logging.getLogger),
        ("vllm.utils.argparse_utils", "FlexibleArgumentParser", argparse.ArgumentParser),
    ):
        if _leaf not in sys.modules:
            _leaf_mod = types.ModuleType(_leaf)
            setattr(_leaf_mod, _sym, _val)
            sys.modules[_leaf] = _leaf_mod

from vllm_omni.benchmarks import audio_utils, http_utils  # noqa: E402
from vllm_omni.benchmarks.c3 import C3_DATASET_ID, C3_DATASET_REVISION  # noqa: E402
from vllm_omni.benchmarks.c3 import dataset as c3_data  # noqa: E402
from vllm_omni.benchmarks.c3 import io as c3_io  # noqa: E402
from vllm_omni.benchmarks.c3 import judge as c3_judge  # noqa: E402
from vllm_omni.benchmarks.c3 import metrics as c3_metrics  # noqa: E402
from vllm_omni.benchmarks.c3 import prompts as c3_prompts  # noqa: E402
from vllm_omni.benchmarks.c3 import serving as c3_serving  # noqa: E402
from vllm_omni.entrypoints.cli.benchmark import c3 as c3_cli  # noqa: E402
from vllm_omni.entrypoints.cli.benchmark import cli_args as omni_cli_args  # noqa: E402
from vllm_omni.utils.tracking_parser import TrackingArgumentParser  # noqa: E402

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _StubTurnOutput:
    success: bool = True
    generated_text: str = ""
    error: str = ""
    start_time: float = 0.0
    latency: float = 0.0
    ttft: float = 0.0
    itl: list[float] = field(default_factory=list)
    text_latency: float = 0.0
    prompt_len: int = 0
    cached_tokens: int | None = None
    prefix_cache_totals: tuple[int, int] | None = None
    output_tokens: int = 0
    audio_ttfp: float = 0.0
    audio_duration: float = 0.0
    audio_latency: float | None = None
    audio_frames: int = 0
    audio_rtf: float = 0.0
    stage_metrics: dict[str, Any] = field(default_factory=dict)
    timed_out: bool = False
    finish_reason: str | None = "stop"
    output_audio_bytes: bytes | None = None


def _make_audio_bytes(
    sample_rate_hz: int = 24000, duration_s: float = 0.1, channels: int = 1, fmt: str = "WAV"
) -> bytes:
    frames = int(sample_rate_hz * duration_s)
    samples = np.zeros((frames,) if channels == 1 else (frames, channels), dtype=np.int16)
    buf = io.BytesIO()
    soundfile.write(buf, samples, sample_rate_hz, format=fmt, subtype="PCM_16" if fmt in ("WAV", "FLAC") else None)
    return buf.getvalue()


def _write_json_fixture(path: Path, payload: JsonValue) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _can_create_symlinks(tmp_path: Path) -> bool:
    target, link = tmp_path / "_sym_target", tmp_path / "_sym_link"
    target.write_text("ok", encoding="utf-8")
    try:
        link.symlink_to(target)
        link.unlink()
        return True
    except OSError:
        return False
    finally:
        target.unlink(missing_ok=True)


def create_synthetic_c3_dataset(root: Path, *, per_subtask_count: int = 2, write_sha256sums: bool = False) -> Path:
    """Create a complete synthetic C3 directory covering all 25 subtasks with valid 24 kHz mono audio files."""
    wav_bytes = _make_audio_bytes()
    written_jsons: set[str] = set()
    manifest_lines: list[str] = []
    for spec in c3_data.C3_SUBTASK_SPECS:
        json_path = root / spec.source_json_relpath
        if spec.source_json_relpath not in written_jsons:
            rows: list[JsonValue] = []
            for idx in range(per_subtask_count):
                if spec.is_multiturn and spec.language == "english":
                    rows.append([f"EN q{idx} t0?", f"EN q{idx} t1?", f"EN q{idx} t2?"])
                elif spec.is_multiturn:
                    rows.append(
                        {"history": [f"首轮_{idx}？", f"追问_{idx}？"], "question": f"首轮_{idx}？复述原答案。"}
                    )
                elif spec.language == "chinese" and spec.phenomenon in ("omission", "coreference"):
                    rows.append(
                        {
                            "history": [f"A_{idx}", f"B_{idx}", f"C_{idx}"],
                            "omission_complete": f"补全_{idx}",
                            "coreference_complete": f"指代_{idx}",
                        }
                    )
                elif spec.language == "chinese":
                    rows.append({"content": f"原句_{spec.category}_{idx}", "annotation": f"解析_{idx}"})
                elif spec.category == "/ambiguity/semantic/syntactic":
                    rows.append(
                        {
                            "content": f"Syntactic {idx}.",
                            "notation": {"ambiguity": "Attach.", "interpretations": [f"A {idx}.", f"B {idx}."]},
                        }
                    )
                elif spec.category == "/ambiguity/phonological/heterograph":
                    rows.append({"content": f"Homophone {idx}.", "problem": f"Word {idx}?", "notation": f"Ans {idx}."})
                elif spec.phenomenon == "coreference":
                    rows.append({"content": f"Coref {idx}.", "problem": f"Who {idx}?", "answer": f"Entity {idx}"})
                else:
                    rows.append({"content": f"EN {spec.category} {idx}.", "notation": f"Interp {idx}."})
            _write_json_fixture(json_path, rows)
            written_jsons.add(spec.source_json_relpath)
            if write_sha256sums:
                manifest_lines.append(f"{c3_io.compute_file_sha256(json_path)}  {spec.source_json_relpath}")
        for idx in range(per_subtask_count):
            rels = (
                [f"{spec.speech_dir_relpath}/{idx}/{t}.mp3" for t in range(3)]
                if spec.is_multiturn
                else [f"{spec.speech_dir_relpath}/{idx}.mp3"]
            )
            for rel_mp3 in rels:
                mp3_path = root / rel_mp3
                mp3_path.parent.mkdir(parents=True, exist_ok=True)
                mp3_path.write_bytes(wav_bytes)
                if write_sha256sums:
                    manifest_lines.append(f"{c3_io.compute_file_sha256(mp3_path)}  {rel_mp3}")
    if write_sha256sums:
        (root / c3_data.C3_SHA256SUMS_FILENAME).write_bytes(("\n".join(sorted(manifest_lines)) + "\n").encode())
    return root


@pytest.fixture(scope="module")
def c3_ds(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return create_synthetic_c3_dataset(
        tmp_path_factory.mktemp("c3_shared_ds"), per_subtask_count=2, write_sha256sums=True
    )


def _build_tracking_serve_parser() -> TrackingArgumentParser:
    parser = TrackingArgumentParser()
    parser.add_argument("--dataset-name", choices=["random"], default="random")
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--backend", choices=["openai-chat-omni", "vllm"], default="openai-chat-omni")
    parser.add_argument("--endpoint", default="/v1/chat/completions")
    parser.add_argument("--model", default=None)
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--num-prompts", type=int, default=1000)
    parser.add_argument("--output-len", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--disable-shuffle", action="store_true", default=False)
    parser.add_argument("--ignore-eos", action="store_true", default=False)
    parser.add_argument("--profile", action="store_true", default=False)
    parser.add_argument("--probe-request-rate", type=float, default=0.0)
    parser.add_argument("--request-id-prefix", default="c3-")
    parser.add_argument("--extra-body", type=json.loads, default=None)
    omni_cli_args.add_omni_args(parser)
    omni_cli_args.extend_omni_choices(parser)
    omni_cli_args.update_omni_help(parser)
    return parser


def _parse_c3_serve_args(ds_root: Path | None = None, flags: str = "", extra: Sequence[str] = ()) -> argparse.Namespace:
    argv = ["--dataset-name", "c3"]
    if ds_root is not None:
        argv.extend(["--dataset-path", str(ds_root), "--c3-no-strict-checksums"])
    argv.extend(flags.split())
    argv.extend(extra)
    args = _build_tracking_serve_parser().parse_args(argv)
    omni_cli_args.preprocess_serve_args(args)
    return args


def _c3_samples(ds_root: Path, flags: str = "", extra: Sequence[str] = ()) -> list[Any]:
    return c3_serving.get_c3_samples(_parse_c3_serve_args(ds_root, flags, extra))


async def _run_c3_cli(flags: str = "", extra: Sequence[str] = ()) -> dict[str, Any]:
    parser = argparse.ArgumentParser()
    c3_cli.OmniC3BenchmarkSubcommand.add_cli_args(parser)
    return await asyncio.to_thread(c3_cli.run, parser.parse_args([*flags.split(), *extra]))


def _judge_yes_resp(content: str = "The answer is: yes.") -> httpx.Response:
    return httpx.Response(
        200, json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]}
    )


async def _drive_c3_samples(
    samples: list[Any],
    turn_handler: Any,
    *,
    discovered_model: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    extra_body: dict[str, Any] | None = None,
    judge_transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[_StubTurnOutput], dict[str, JsonValue]]:
    bound_runner = c3_serving.bind_c3_request_func(samples, turn_handler, output_factory=_StubTurnOutput)
    outputs: list[_StubTurnOutput] = []
    for sample in samples:
        assert isinstance(sample, c3_serving.C3SampleRequest)
        model = (
            sample.context.configured_model
            if (sample.context and sample.context.configured_model)
            else discovered_model
        )
        rfi = SimpleNamespace(
            model=model,
            model_name=None,
            api_url="http://127.0.0.1:8091/v1/chat/completions",
            output_len=sample.expected_output_len,
            extra_body=dict(extra_body or {}),
        )
        c3_serving.attach_c3_sample(sample, rfi)
        outputs.append(await bound_runner(request_func_input=rfi, session=None, pbar=None))
    summary = await c3_serving.finalize_c3_eval(samples, outputs, judge_transport=judge_transport)
    assert summary is not None
    return outputs, summary


def test_vllm_bench_serve_cli_registers_and_validates_c3_options(tmp_path: Path) -> None:
    args = _parse_c3_serve_args()
    assert (args.dataset_name, args.num_prompts, args.disable_shuffle) == ("c3", 0, True)
    assert (args.c3_language, args.c3_scope, args.c3_modalities, args.c3_max_tokens) == (
        "all",
        "automatic",
        "text",
        4096,
    )
    assert _parse_c3_serve_args(None, "--seed 42").disable_shuffle is False

    judge_cfg = tmp_path / "judge.json"
    _write_json_fixture(judge_cfg, {"name": "j1", "model": "Qwen/Qwen3-235B", "base_url": "http://127.0.0.1:30000/v1"})
    parser = _build_tracking_serve_parser()
    for bad_flags, extra, expected_match in (
        ("--backend vllm", (), "requires --backend openai-chat-omni"),
        ("--endpoint /v1/realtime", (), "requires a chat/completions --endpoint"),
        ("--ignore-eos", (), "does not support --ignore-eos"),
        ("--profile", (), "does not support --profile"),
        ("--probe-request-rate 1.0", (), "does not support --probe-request-rate"),
        ("--num-prompts -1", (), "must be non-negative"),
        ("--c3-scope partial", (), "--c3-scope partial requires at least one subset selector"),
        ("--c3-model-profile standard --c3-enable-thinking false", (), "--c3-enable-thinking cannot be set"),
        ("--c3-judge-profile standard --c3-judge-enable-thinking true", (), "--c3-judge-enable-thinking cannot be set"),
        ("--c3-judge-model Qwen/Qwen3-235B", ("--c3-judge-config", str(judge_cfg)), "not both"),
        ("--c3-evaluate", (), "requires --c3-judge-model"),
    ):
        parsed = parser.parse_args(["--dataset-name", "c3", *bad_flags.split(), *extra])
        with pytest.raises(ValueError, match=expected_match):
            omni_cli_args.preprocess_serve_args(parsed)
    off_parser = argparse.ArgumentParser()
    c3_cli.OmniC3BenchmarkSubcommand.add_cli_args(off_parser)
    with pytest.raises(ValueError, match="requires --judge-model"):
        c3_cli.run(off_parser.parse_args(["evaluate", "--output-dir", str(tmp_path)]))


async def test_c3_subtask_specs_sha256sums_and_hf_cache_resolution(
    c3_ds: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_omni.transformers_utils.repo_utils as repo_utils

    assert (C3_DATASET_ID, C3_DATASET_REVISION) == ("ChengqianMa/C3", "451b53144ab4276a6a020609c16e324bf91e8410")
    assert len(c3_data.C3_PINNED_SHA256SUMS_DIGEST) == 64
    for scope, n_specs, total in (("automatic", 21, 1045), ("full", 25, 1079), ("single_turn", 19, 973)):
        specs = c3_data.select_subtask_specs(language="all", scope=scope)  # type: ignore[arg-type]
        assert len(specs) == n_specs and sum(s.expected_count for s in specs) == total

    manifest_file = c3_ds / c3_data.C3_SHA256SUMS_FILENAME
    with pytest.raises(ValueError, match="SHA256SUMS digest mismatch"):
        c3_data.parse_c3_sha256sums_manifest(manifest_file, verify_pinned_digest=True)
    parsed_inv = c3_data.parse_c3_sha256sums_manifest(manifest_file, verify_pinned_digest=False)
    assert set(parsed_inv.json_sha256) == {s.source_json_relpath for s in c3_data.C3_SUBTASK_SPECS}
    assert len(parsed_inv.audio_sha256) == (23 + 2 * 3) * 2
    identity = c3_data.verify_c3_dataset_against_inventory(
        c3_ds, instances=c3_data.load_c3_instances(c3_ds), inventory=parsed_inv
    )
    assert identity.json_digests_match_pinned and not identity.matches_pinned_revision
    assert identity.verified_audio_count == identity.expected_audio_count

    bad_orphan = tmp_path / "orphan_SHA256SUMS"
    bad_orphan.write_text(manifest_file.read_text("utf-8") + f"{'a' * 64}  english/speech/unknown/0.mp3\n", "utf-8")
    with pytest.raises(ValueError, match="did not map uniquely"):
        c3_data.parse_c3_sha256sums_manifest(bad_orphan, verify_pinned_digest=False)

    assert c3_data.classify_c3_instance_key(
        "english/ambiguity/phonological/generation/11"
    ).requires_manual_audio_judgment
    assert not c3_data.classify_c3_instance_key("chinese/ambiguity/phonological/tone/4").requires_manual_audio_judgment
    for bad_key in (
        "english/ambiguity/phonological/generation/12",
        "english/ambiguity/phonological/generation/01",
        "english/ambiguity/x/0",
    ):
        with pytest.raises(ValueError):
            c3_data.classify_c3_instance_key(bad_key)

    hf_cache = tmp_path / "hf_hub_cache" / "datasets--ChengqianMa--C3"
    snap_dir = create_synthetic_c3_dataset(hf_cache / "snapshots" / C3_DATASET_REVISION, per_subtask_count=1)
    refs_main = hf_cache / "refs" / "main"
    refs_main.parent.mkdir(parents=True, exist_ok=True)
    refs_main.write_text(C3_DATASET_REVISION + "\n", encoding="utf-8")
    assert c3_data.resolve_c3_dataset_root(hf_cache, strict_checksums=False) == snap_dir.resolve()

    prep_dir = tmp_path / "prepared_c3"
    monkeypatch.setattr(
        repo_utils,
        "hf_api",
        lambda: SimpleNamespace(
            snapshot_download=lambda **kw: str(create_synthetic_c3_dataset(Path(kw["local_dir"]), per_subtask_count=1))
        ),
    )
    prep_res = await _run_c3_cli("prepare --language english --no-strict-checksums", ("--output-dir", str(prep_dir)))
    assert Path(prep_res["dataset_root"]) == prep_dir.resolve()

    real_load = c3_data.load_c3_instances
    monkeypatch.setattr(repo_utils, "hf_api", lambda: SimpleNamespace(snapshot_download=lambda **kw: str(c3_ds)))
    monkeypatch.setattr(
        c3_data, "load_c3_instances", lambda root, **kw: real_load(root, **{**kw, "enforce_expected_counts": False})
    )
    with pytest.raises(ValueError, match="failed pinned SHA256SUMS verification"):
        c3_data.download_c3_dataset(
            output_dir=None, revision="custom_rev_999", language="english", strict_checksums=True
        )
    monkeypatch.setattr(c3_data, "load_c3_instances", real_load)

    if not _can_create_symlinks(tmp_path):
        return

    hf_sym = tmp_path / "hf_sym" / "datasets--ChengqianMa--C3"
    blobs_dir = hf_sym / "blobs"
    blobs_dir.mkdir(parents=True)
    sym_snap = hf_sym / "snapshots" / C3_DATASET_REVISION
    for src in sorted(c3_ds.rglob("*")):
        if src.is_file():
            rel = src.relative_to(c3_ds)
            blob = blobs_dir / hashlib.sha256(str(rel).encode() + src.read_bytes()).hexdigest()
            blob.write_bytes(src.read_bytes())
            dst = sym_snap / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(blob)
    resolved_sym = c3_data.resolve_c3_dataset_root(hf_sym, strict_checksums=False)
    assert resolved_sym == sym_snap.resolve()
    blob_inv = c3_data.parse_c3_sha256sums_manifest(
        resolved_sym / c3_data.C3_SHA256SUMS_FILENAME, verify_pinned_digest=False
    )
    snap_insts = c3_data.load_c3_instances(
        resolved_sym, language="english", categories_filter=("/ambiguity/phonological/pause",)
    )
    assert (
        c3_data.verify_c3_dataset_against_inventory(
            resolved_sym, instances=snap_insts, inventory=blob_inv
        ).verified_audio_count
        == 2
    )

    outside_mp3 = tmp_path / "outside.mp3"
    outside_mp3.write_bytes(_make_audio_bytes())
    escape_link = resolved_sym / "english/speech/ambiguity/phonological/pause/0.mp3"
    escape_link.unlink()
    escape_link.symlink_to(outside_mp3)
    with pytest.raises(ValueError, match="escapes Hugging Face blobs cache"):
        c3_data.resolve_safe_dataset_file(
            resolved_sym, "english/speech/ambiguity/phonological/pause/0.mp3", must_exist=True
        )


def test_dataset_audio_header_enforces_24khz_mono(tmp_path: Path) -> None:
    ds_bad = create_synthetic_c3_dataset(tmp_path / "c3_bad_hdr", per_subtask_count=1)
    clip = ds_bad / "english/speech/ambiguity/phonological/pause/0.mp3"
    insts = c3_data.load_c3_instances(ds_bad, language="english", categories_filter=("/ambiguity/phonological/pause",))
    for bad_sr, bad_ch in ((16000, 1), (24000, 2)):
        clip.write_bytes(_make_audio_bytes(sample_rate_hz=bad_sr, duration_s=0.1, channels=bad_ch))
        with pytest.raises(ValueError, match="must be non-empty 24000 Hz 1-channel"):
            c3_data.verify_c3_dataset_against_inventory(ds_bad, instances=insts, verify_audio_headers=True)


def test_prompts_verdict_parsing_and_branch_weighted_metrics(c3_ds: Path) -> None:
    assert c3_prompts.compute_c3_prompt_bundle_sha256() == c3_prompts.C3_PINNED_PROMPT_BUNDLE_SHA256
    instances = c3_data.load_c3_instances(c3_ds, language="all", scope="automatic", max_instances_per_subtask=1)
    assert len(instances) == 21
    for inst in instances:
        msgs, digest = c3_prompts.build_c3_judge_messages(
            inst, [f"Reply {{json_key: {i}}}" for i in range(len(inst.user_turn_texts))]
        )
        assert len(msgs) == 2 and "{json_key: 0}" in msgs[1]["content"] and len(digest) == 64

    manual_inst = next(
        x
        for x in c3_data.load_c3_instances(c3_ds, scope="full", max_instances_per_subtask=1)
        if x.requires_manual_audio_judgment
    )
    with pytest.raises(ValueError, match="manual audio judgment"):
        c3_prompts.build_c3_judge_messages(manual_inst, ["spoken output"])

    assert c3_prompts.parse_c3_judge_verdict("Analysis complete.\nThe answer is: yes.", "english") is True
    assert c3_prompts.parse_c3_judge_verdict("<think>Check...</think>\nThe answer is: NO!", "english") is False
    assert (
        c3_prompts.parse_c3_judge_verdict("<think>一</think>中<think>二</think>\n最终答案为：是。", "chinese") is True
    )
    assert c3_prompts.parse_c3_judge_verdict("分析完毕。\n最终答案为: 否.", "chinese") is False
    assert c3_prompts.extract_visible_assistant_text("<think>\n<think>\n\n</think>\nFinal answer.") == "Final answer."
    assert (
        c3_prompts.extract_visible_assistant_text("Prefilled thought\n</think>\n\nVisible reply.") == "Visible reply."
    )

    for invalid_en in (
        "",
        "The answer is: yesterday.",
        "The answer is: no.\nWait yes",
        "<think>unclosed The answer is: yes.",
        "stray </think>\nThe answer is: yes.",
        "<think>nested <think>x</think></think>\nThe answer is: yes.",
    ):
        with pytest.raises(ValueError):
            c3_prompts.parse_c3_judge_verdict(invalid_en, "english")
    with pytest.raises(ValueError, match="Unclosed <think>"):
        c3_prompts.strip_reasoning_tags_strict("<think>ok</think><think>dangling")

    # Branch-weighted macro (`omission` = mean of detection & completion branches = 0.5, vs pooled micro = 0.8):
    en_insts = c3_data.load_c3_instances(c3_ds, language="english", scope="automatic", mini=True)
    det_base = next(x for x in en_insts if x.category == "/context-dependency/omission-detection")
    comp_base = next(x for x in en_insts if x.category == "/context-dependency/omission-completion")
    unequal_insts = [
        replace(det_base, key=f"english/context-dependency/omission-detection/{i}", instance_index=i) for i in range(4)
    ] + [replace(comp_base, key="english/context-dependency/omission-completion/0", instance_index=0)]
    unequal_verdicts = {
        **{f"english/context-dependency/omission-detection/{i}": {"j1": True} for i in range(4)},
        "english/context-dependency/omission-completion/0": {"j1": False},
    }
    summary: Any = c3_metrics.compute_language_c3_metrics(
        language="english",
        selected_instances=unequal_insts,
        verdicts_by_key=unequal_verdicts,
        judge_names=("j1",),
        scope="partial",
    )
    assert summary["micro_accuracy"]["mean_accuracy"] == 0.8
    assert summary["phenomena"]["omission"]["mean_accuracy"] == 0.5
    assert summary["macro_accuracy"]["mean_accuracy"] == 0.5


def test_io_path_traversal_symlink_and_lock_guards(
    c3_ds: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for fn, root, rel, msg in (
        (c3_data.resolve_safe_dataset_file, c3_ds, "../outside.mp3", "Path traversal"),
        (c3_data.resolve_safe_dataset_file, c3_ds, "/etc/passwd", "Invalid relative"),
        (c3_io.resolve_safe_output_path, tmp_path / "out", "../escape.json", "Path traversal"),
    ):
        with pytest.raises(ValueError, match=msg):
            fn(root, rel)  # type: ignore[operator]
    with pytest.raises(ValueError, match="Unsafe or malformed"):
        c3_data.validate_safe_task_key("english/../evil")

    if sys.platform.startswith("linux"):
        assert c3_io.SUPPORTS_DIR_FD is True

    if c3_io.SUPPORTS_DIR_FD:
        seen_chains: list[tuple[str, ...]] = []
        real_open_chain = c3_io._open_nofollow_subdir_chain

        def spy_open_chain(output_root: Path, dir_parts: tuple[str, ...], *, create_missing: bool = True) -> int:
            seen_chains.append(dir_parts)
            return real_open_chain(output_root, dir_parts, create_missing=create_missing)

        monkeypatch.setattr(c3_io, "_open_nofollow_subdir_chain", spy_open_chain)
        written = c3_io.write_bytes_atomic(tmp_path / "dirfd_nested", "nested/sub/ok.bin", b"dirfd-ok")
        assert seen_chains == [("nested", "sub")] and written.read_bytes() == b"dirfd-ok"
        monkeypatch.setattr(c3_io, "_open_nofollow_subdir_chain", real_open_chain)

    lock_dir = tmp_path / "locked_out"
    with (
        c3_io.c3_output_lock(lock_dir),
        pytest.raises(RuntimeError, match="Another C3 benchmark process already holds the lock"),
    ):
        with c3_io.c3_output_lock(lock_dir):
            pass

    if not _can_create_symlinks(tmp_path):
        return

    ds_sym = create_synthetic_c3_dataset(tmp_path / "c3_sym_ds", per_subtask_count=1)
    outside = tmp_path / "outside_secret.mp3"
    outside.write_bytes(_make_audio_bytes())
    sym_clip = ds_sym / "english/speech/ambiguity/phonological/pause/0.mp3"
    sym_clip.unlink()
    sym_clip.symlink_to(outside)
    with pytest.raises(ValueError, match="Symlink path rejected"):
        c3_data.resolve_safe_dataset_file(ds_sym, "english/speech/ambiguity/phonological/pause/0.mp3", must_exist=True)

    out_dir, victim = tmp_path / "out_dir", tmp_path / "victim.md"
    out_dir.mkdir()
    victim.write_text("protected", encoding="utf-8")
    (out_dir / "RESULTS.md").symlink_to(victim)
    with pytest.raises(ValueError, match="Symlink component rejected"):
        c3_io.write_bytes_atomic(out_dir, "RESULTS.md", b"overwritten")
    assert victim.read_text(encoding="utf-8") == "protected"

    lock_link_dir = tmp_path / "lock_link_dir"
    lock_link_dir.mkdir()
    (lock_link_dir / ".c3.lock").symlink_to(victim)
    with pytest.raises(ValueError, match="Symlink"), c3_io.c3_output_lock(lock_link_dir):
        pass

    real_manual, manual_sym = tmp_path / "real_manual.json", tmp_path / "manual_symlink.json"
    _write_json_fixture(real_manual, {"annotations": {}})
    manual_sym.symlink_to(real_manual)
    with pytest.raises(ValueError, match="must not be a symlink"):
        _c3_samples(
            c3_ds,
            "--c3-language english --c3-categories /ambiguity/phonological/pause",
            ("--c3-manual-annotations", str(manual_sym)),
        )

    prep_target, prep_sym = tmp_path / "real_prep_out", tmp_path / "prep_out_symlink"
    prep_target.mkdir()
    prep_sym.symlink_to(prep_target)
    with pytest.raises(ValueError, match="must not be a symlink"):
        c3_data.download_c3_dataset(output_dir=prep_sym, language="english", strict_checksums=False)

    if c3_io.SUPPORTS_DIR_FD:
        race_root, outside_dir = tmp_path / "race_out", tmp_path / "outside_dir"
        race_root.mkdir()
        outside_dir.mkdir()
        real_resolve = c3_io.resolve_safe_output_path

        def racing_resolve(output_root: Path, relative_posix_path: str) -> Path:
            res = real_resolve(output_root, relative_posix_path)
            if not (output_root / "sub").exists():
                (output_root / "sub").symlink_to(outside_dir)
            return res

        monkeypatch.setattr(c3_io, "resolve_safe_output_path", racing_resolve)
        with pytest.raises(ValueError, match="Symlink or non-directory component rejected"):
            c3_io.write_bytes_atomic(race_root, "sub/pwned.txt", b"exploit")
        assert not (outside_dir / "pwned.txt").exists()


def test_endpoint_secret_redaction_profiles_and_import_boundaries(tmp_path: Path) -> None:
    assert (
        http_utils.resolve_openai_api_url("http://127.0.0.1:8091", "/chat/completions")
        == "http://127.0.0.1:8091/v1/chat/completions"
    )
    assert http_utils.sanitize_endpoint_origin("http://127.0.0.1:8091/v1/?foo=bar") == "http://127.0.0.1:8091/v1"

    secret = "".join(("super", "_secret_", "sentinel_99"))
    for bad_fn, bad_url in (
        (http_utils.validate_http_endpoint_url, f"http://user:{secret}@127.0.0.1:8091/v1"),
        (http_utils.validate_http_endpoint_url, f"http://127.0.0.1:8091/v1?api_key={secret}"),
        (http_utils.sanitize_endpoint_origin, f"http://user:{secret}@127.0.0.1:99999/v1"),
    ):
        with pytest.raises(ValueError) as exc_info:
            bad_fn(bad_url)
        assert exc_info.value.__cause__ is None and exc_info.value.__context__ is None
        assert secret not in "".join(traceback.format_exception(type(exc_info.value), exc_info.value, exc_info.tb))

    limits = http_utils.build_httpx_client_limits(24)
    assert (limits.max_keepalive_connections or 0) >= 24 and (limits.max_connections or 0) >= 64

    clip = tmp_path / "clip.mp3"
    clip.write_bytes(_make_audio_bytes())
    part_url, sha1 = c3_serving.encode_c3_input_audio_part(clip, wire_format="audio_url")
    part_in, sha2 = c3_serving.encode_c3_input_audio_part(clip, wire_format="input_audio")
    assert sha1 == sha2 and part_url["type"] == "audio_url" and part_in["type"] == "input_audio"

    assert c3_serving.resolve_effective_model_profile("auto", "openbmb/MiniCPM-o-4_5") == "minicpm_o"
    assert c3_serving.resolve_effective_model_profile("auto", "Qwen/Qwen3-Omni-30B-A3B-Instruct") == "qwen3_omni"
    assert c3_serving.build_model_chat_template_kwargs("minicpm_o", None) is None
    assert c3_serving.build_model_chat_template_kwargs("minicpm_o", ("text",)) == {"use_tts_template": True}
    with pytest.raises(ValueError, match="not supported when model_profile resolves to 'standard'"):
        c3_serving.build_model_chat_template_kwargs("standard", ("text",), enable_thinking=False)

    for reserved in ("manual", "unjudged"):
        cfg_path = tmp_path / f"reserved_{reserved}.json"
        _write_json_fixture(cfg_path, {"name": reserved, "model": "gpt-4o-mini", "base_url": "http://127.0.0.1/v1"})
        with pytest.raises(ValueError, match="reserved"):
            c3_judge.load_c3_judge_configs(cfg_path)

    redacted = http_utils.RedactedApiKey("sk-live-secret-999")
    assert (repr(redacted), str(redacted)) == ("'***'", "***")
    assert http_utils.unwrap_api_key(http_utils.RedactedApiKey(redacted)) == "sk-live-secret-999"
    assert (repr(http_utils.RedactedApiKey("EMPTY")), str(http_utils.RedactedApiKey("EMPTY"))) == ("'EMPTY'", "EMPTY")

    probe_code = (
        "import importlib.util, pathlib, sys, types\n"
        "spec = importlib.util.find_spec('vllm_omni')\n"
        "p = types.ModuleType('vllm_omni')\n"
        "p.__path__ = list(spec.submodule_search_locations) if (spec and spec.submodule_search_locations) else [str(pathlib.Path.cwd() / 'vllm_omni')]\n"
        "sys.modules.setdefault('vllm_omni', p)\n"
        "before = set(sys.modules)\n"
        "import vllm_omni.benchmarks.c3 as c3\n"
        "added = set(sys.modules) - before\n"
        "assert 'torch' not in added and 'vllm_omni.clients' not in added\n"
        "assert 'vllm_omni.benchmarks.c3.serving' not in sys.modules\n"
        "assert c3.C3_DATASET_ID == 'ChengqianMa/C3'\n"
        "after = set(sys.modules) - before\n"
        "assert 'torch' not in after and 'vllm_omni.clients' not in after\n"
    )
    subprocess.run([sys.executable, "-c", probe_code], cwd=Path(__file__).resolve().parents[2], check=True)


async def test_c3_serving_multiturn_dialogue_metrics_asr_fallback_and_post_timing_judging(
    c3_ds: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "c3_out"
    flac_reply = _make_audio_bytes(fmt="FLAC")
    assembled_wav = audio_utils.assemble_wav_bytes_from_pcm(
        np.zeros((2400,), dtype=np.int16).tobytes(), channels=1, sample_width=2, frame_rate=24000
    )
    asr_payloads: list[str] = []

    async def asr_handler(request: httpx.Request) -> httpx.Response:
        asr_payloads.append(request.content.decode("latin-1"))
        return httpx.Response(200, json={"text": "Transcribed FLAC turn 2"})

    real_asr = c3_serving.transcribe_audio_bytes_via_asr
    monkeypatch.setattr(
        c3_serving,
        "transcribe_audio_bytes_via_asr",
        lambda *a, **kw: real_asr(*a, transport=httpx.MockTransport(asr_handler), **kw),
    )

    samples = _c3_samples(
        c3_ds,
        "--model openbmb/MiniCPM-o-4_5 --c3-language english --c3-scope full --c3-max-instances-per-subtask 1 "
        "--c3-categories /ambiguity/phonological/generation /ambiguity/phonological/pause /context-dependency/multi-turn "
        "--c3-enable-thinking false --c3-asr-base-url http://127.0.0.1:8092 --c3-evaluate "
        "--c3-judge-name qwen_judge --c3-judge-model Qwen/Qwen3-235B-A22B-Instruct-2507 --c3-judge-enable-thinking false",
        ("--c3-output-dir", str(out_dir)),
    )
    assert len(samples) == 3
    seen_turn_messages: list[list[dict[str, Any]]] = []

    async def fake_chat_omni_turn(turn_rfi: Any, session: Any, pbar: Any = None) -> _StubTurnOutput:
        msgs = list(turn_rfi.omni_chat_messages)
        seen_turn_messages.append(msgs)
        turn_no = sum(1 for m in msgs if m["role"] == "user")
        assert turn_rfi.extra_body["chat_template_kwargs"] == {"use_tts_template": True, "enable_thinking": False}
        if "audio" in turn_rfi.extra_body["modalities"]:
            return _StubTurnOutput(
                generated_text="<think>draft</think>\nSpoken reply",
                latency=0.4,
                ttft=0.1,
                itl=[0.05, 0.05],
                prompt_len=20,
                cached_tokens=10,
                output_tokens=5,
                audio_ttfp=0.15,
                audio_duration=0.1,
                audio_latency=0.35,
                audio_frames=2400,
                output_audio_bytes=assembled_wav,
            )
        if turn_no == 2:
            return _StubTurnOutput(
                latency=0.3, ttft=0.08, itl=[0.04], prompt_len=30, output_tokens=4, output_audio_bytes=flac_reply
            )
        return _StubTurnOutput(
            generated_text=f"<think>thought {turn_no}</think>\nVisible reply {turn_no}",
            latency=0.25,
            ttft=0.05 * turn_no,
            itl=[0.02, 0.03],
            prompt_len=15,
            cached_tokens=0 if turn_no == 1 else 12,
            output_tokens=6,
        )

    async def judge_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert (
            body["chat_template_kwargs"] == {"enable_thinking": False}
            and "thought " not in body["messages"][1]["content"]
        )
        return _judge_yes_resp()

    outputs, summary = await _drive_c3_samples(
        samples, fake_chat_omni_turn, judge_transport=httpx.MockTransport(judge_handler)
    )
    three_turn = next(m for m in seen_turn_messages if sum(1 for x in m if x["role"] == "user") == 3)
    assert three_turn[1] == {"role": "assistant", "content": "Visible reply 1"}
    assert three_turn[3] == {"role": "assistant", "content": "Transcribed FLAC turn 2"}
    assert asr_payloads and "Content-Type: audio/flac" in asr_payloads[0]
    assert outputs[0].audio_rtf == pytest.approx(0.35 / 0.1)
    assert outputs[0].prefix_cache_totals == (10, 20)

    mt_out = outputs[2]
    assert mt_out.success and mt_out.ttft == pytest.approx(0.05) and mt_out.latency == pytest.approx(0.8)
    assert (mt_out.prompt_len, mt_out.output_tokens, len(mt_out.itl)) == (60, 16, 5)
    assert mt_out.prefix_cache_totals == (12, 30)
    assert summary["status"] == "incomplete" and summary["pending_judgments"] == 1
    assert all(
        (out_dir / fn).is_file()
        for fn in (
            c3_serving.PREDICTIONS_FILENAME,
            c3_judge.JUDGMENTS_FILENAME,
            c3_serving.RESULTS_JSON_FILENAME,
            c3_serving.RESULTS_MD_FILENAME,
        )
    )

    manual_file = tmp_path / "manual_ann.json"
    _write_json_fixture(
        manual_file,
        {
            "annotator": "listener-1",
            "annotations": {
                "english/ambiguity/phonological/generation/0": {
                    "audio_sha256": hashlib.sha256(assembled_wav).hexdigest(),
                    "verdict": "The answer is: yes.",
                },
                "chinese/ambiguity/phonological/generation/pause/0": {
                    "audio_sha256": "f" * 64,
                    "verdict": "最终答案为：是。",
                },
            },
        },
    )
    final_summary = await _run_c3_cli(
        "summarize --no-strict-checksums",
        ("--output-dir", str(out_dir), "--dataset-path", str(c3_ds), "--manual-annotations", str(manual_file)),
    )
    flat = c3_serving.extract_flat_c3_result_fields(final_summary)
    assert flat["c3_status"] == "complete" and flat["c3_english_micro_accuracy"] == 1.0


@pytest.mark.parametrize(
    ("allow_truncated", "expected_success", "expected_status"),
    [(False, False, "incomplete"), (True, True, "generated")],
)
async def test_c3_truncation_policy_and_modalities_none(
    c3_ds: Path,
    allow_truncated: bool,
    expected_success: bool,
    expected_status: str,
) -> None:
    flag = " --c3-allow-truncated" if allow_truncated else ""
    samples = _c3_samples(
        c3_ds,
        f"--model openbmb/MiniCPM-o-4_5 --c3-language english --c3-max-instances-per-subtask 1 --c3-categories /ambiguity/phonological/pause --c3-modalities none{flag}",
    )

    async def truncated_turn(turn_rfi: Any, session: Any, pbar: Any = None) -> _StubTurnOutput:
        assert "modalities" not in turn_rfi.extra_body and "chat_template_kwargs" not in turn_rfi.extra_body
        return _StubTurnOutput(generated_text="Cut off", finish_reason="length")

    outs, summary = await _drive_c3_samples(samples, truncated_turn)
    assert outs[0].success is expected_success and summary["status"] == expected_status
    if not expected_success:
        assert "truncation" in outs[0].error


async def test_c3_manual_retain_guard_and_extra_body_modalities_conflict(c3_ds: Path) -> None:
    with pytest.raises(ValueError, match="--c3-no-retain-audio is incompatible"):
        _c3_samples(c3_ds, "--c3-scope full --c3-categories /ambiguity/phonological/generation --c3-no-retain-audio")

    for bad_extra in ('{"modalities":["text"]}', '{"modalities":null}'):
        with pytest.raises(ValueError, match="--extra-body modalities must include 'audio'"):
            _c3_samples(
                c3_ds,
                "--c3-language english --c3-scope full --c3-max-instances-per-subtask 1",
                ("--extra-body", bad_extra),
            )

    mixed_samples = _c3_samples(
        c3_ds,
        "--c3-language english --c3-scope full --c3-max-instances-per-subtask 1 "
        "--c3-categories /ambiguity/phonological/pause /ambiguity/phonological/generation",
    )
    wav_bytes = _make_audio_bytes()
    seen_mods: dict[str, list[str]] = {}

    async def mixed_turn(turn_rfi: Any, session: Any, pbar: Any = None) -> _StubTurnOutput:
        mods = list(turn_rfi.extra_body["modalities"])
        seen_mods["/ambiguity/phonological/generation" if "audio" in mods else "/ambiguity/phonological/pause"] = mods
        return _StubTurnOutput(generated_text="Reply", output_audio_bytes=wav_bytes if "audio" in mods else None)

    mixed_outs, _ = await _drive_c3_samples(mixed_samples, mixed_turn)
    assert all(o.success for o in mixed_outs)
    assert seen_mods == {
        "/ambiguity/phonological/pause": ["text"],
        "/ambiguity/phonological/generation": ["text", "audio"],
    }

    manual_sample = next(s for s in mixed_samples if s.instance and s.instance.requires_manual_audio_judgment)
    bad_rfi = SimpleNamespace(
        model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        model_name=None,
        api_url="http://127.0.0.1:8091/v1/chat/completions",
        output_len=manual_sample.expected_output_len,
        extra_body={"modalities": ["text"]},
    )
    c3_serving.attach_c3_sample(manual_sample, bad_rfi)
    with pytest.raises(ValueError, match="extra_body modalities must include 'audio'"):
        await c3_serving.async_request_c3_chat_omni(
            bad_rfi, session=None, pbar=None, single_turn_request_func=mixed_turn, output_factory=_StubTurnOutput
        )


async def test_c3_corrupt_generated_audio_fails_sample_cleanly(c3_ds: Path, tmp_path: Path) -> None:
    bad_out = tmp_path / "bad_audio_out"
    samples = _c3_samples(
        c3_ds,
        "--c3-language english --c3-scope full --c3-max-instances-per-subtask 1 --c3-categories /ambiguity/phonological/generation",
        ("--c3-output-dir", str(bad_out)),
    )

    async def corrupt_audio_turn(turn_rfi: Any, session: Any, pbar: Any = None) -> _StubTurnOutput:
        assert turn_rfi.capture_output_audio is True
        return _StubTurnOutput(generated_text="Spoken", output_audio_bytes=b"corrupt")

    outs, summary = await _drive_c3_samples(samples, corrupt_audio_turn)
    assert (
        not outs[0].success
        and summary["generated_instances"] == 0
        and (bad_out / c3_serving.FAILURES_FILENAME).is_file()
    )


async def test_offline_judging_concurrency_journal_recovery_and_tamper_guards(c3_ds: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out_offline"
    samples = _c3_samples(
        c3_ds,
        "--c3-language all --c3-max-instances-per-subtask 1 --c3-categories /ambiguity/phonological/pause --c3-no-retain-audio",
        ("--c3-output-dir", str(out_dir)),
    )
    call_idx = 0

    async def partial_biling_turn(turn_rfi: Any, session: Any, pbar: Any = None) -> _StubTurnOutput:
        nonlocal call_idx
        call_idx += 1
        return _StubTurnOutput(
            generated_text="EN ok" if call_idx == 1 else "ZH trunc", finish_reason="stop" if call_idx == 1 else "length"
        )

    await _drive_c3_samples(samples, partial_biling_turn)
    assert c3_judge.parse_judge_failure_id(
        c3_judge.format_judge_failure_id("team::judge", "english/ambiguity/phonological/pause/0")
    ) == (
        "team::judge",
        "english/ambiguity/phonological/pause/0",
    )

    dual_judges = (
        c3_judge.C3JudgeConfig(
            name="team::judge", model="Qwen/Qwen3-235B", base_url="http://127.0.0.1:32001/v1", enable_thinking=False
        ),
        c3_judge.C3JudgeConfig(
            name="second_judge", model="gpt-4o-mini", base_url="http://127.0.0.1:32002/v1", request_profile="standard"
        ),
    )
    second_arrived = asyncio.Event()

    async def barrier_judge(request: httpx.Request) -> httpx.Response:
        if request.url.port == 32002:
            second_arrived.set()
            return httpx.Response(400, text="Injected failure")
        await asyncio.wait_for(second_arrived.wait(), timeout=2.0)
        return _judge_yes_resp()

    biling_eval = await c3_serving.evaluate_saved_c3_output_dir_async(
        output_dir=out_dir,
        dataset_path=c3_ds,
        strict_checksums=False,
        judge_configs=dual_judges,
        run_judges=True,
        judge_transport=httpx.MockTransport(barrier_judge),
    )
    assert biling_eval["status"] == "incomplete"
    assert "| chinese [PARTIAL] | 1 | pending (2) | pending (2) |" in str(biling_eval["markdown_table"])

    for row in json.loads((out_dir / c3_judge.JUDGMENTS_FILENAME).read_text(encoding="utf-8")):
        c3_io.append_jsonl_record(out_dir, c3_judge.JUDGMENTS_JOURNAL_FILENAME, row)
    (out_dir / c3_judge.JUDGMENTS_FILENAME).unlink()

    async def heal_second_judge(request: httpx.Request) -> httpx.Response:
        assert request.url.port == 32002
        return _judge_yes_resp()

    en_healed = await c3_serving.evaluate_saved_c3_output_dir_async(
        output_dir=out_dir,
        dataset_path=c3_ds,
        language="english",
        strict_checksums=False,
        judge_configs=dual_judges,
        run_judges=True,
        judge_transport=httpx.MockTransport(heal_second_judge),
    )
    assert en_healed["status"] == "complete" and (out_dir / c3_judge.JUDGMENTS_FILENAME).is_file()
    assert (
        not (out_dir / c3_judge.JUDGMENTS_JOURNAL_FILENAME).exists()
        and not (out_dir / c3_judge.JUDGE_FAILURES_FILENAME).exists()
    )

    orig_manifest = json.loads((out_dir / c3_judge.JUDGE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    tampered = json.loads(json.dumps(orig_manifest))
    tampered["judges"][0]["base_url"] = "http://127.0.0.1:39999/v1"
    c3_io.write_json_safe(out_dir, c3_judge.JUDGE_MANIFEST_FILENAME, tampered)
    with pytest.raises(ValueError, match="Tampered judge config_sha256"):
        await c3_serving.evaluate_saved_c3_output_dir_async(
            output_dir=out_dir,
            dataset_path=c3_ds,
            language="english",
            strict_checksums=False,
            judge_configs=dual_judges,
            run_judges=False,
        )
    c3_io.write_json_safe(out_dir, c3_judge.JUDGE_MANIFEST_FILENAME, orig_manifest)

    reuse_samples = _c3_samples(
        c3_ds,
        "--c3-language english --c3-max-instances-per-subtask 1 --c3-categories /ambiguity/phonological/pause --c3-no-retain-audio",
        ("--c3-output-dir", str(out_dir)),
    )
    _, gen_summary = await _drive_c3_samples(
        reuse_samples, lambda *a, **kw: asyncio.sleep(0, result=_StubTurnOutput(generated_text="Unjudged"))
    )
    assert gen_summary["status"] == "generated"
    assert (
        not (out_dir / c3_judge.JUDGMENTS_FILENAME).exists()
        and not (out_dir / c3_serving.RESULTS_JSON_FILENAME).exists()
    )

    preds_data = json.loads((out_dir / c3_serving.PREDICTIONS_FILENAME).read_text(encoding="utf-8"))
    tampered_trunc = json.loads(json.dumps(preds_data))
    tampered_trunc["english/ambiguity/phonological/pause/0"]["truncated_turns"] = [0]
    c3_io.write_json_safe(out_dir, c3_serving.PREDICTIONS_FILENAME, tampered_trunc)
    with pytest.raises(ValueError, match="allow_truncated is False"):
        await c3_serving.evaluate_saved_c3_output_dir_async(
            output_dir=out_dir, dataset_path=c3_ds, strict_checksums=False, run_judges=False
        )
    c3_io.write_json_safe(out_dir, c3_serving.PREDICTIONS_FILENAME, preds_data)

    with pytest.raises(ValueError, match="Reserved judge name"):
        c3_judge.parse_judge_failure_id("unjudged::english/ambiguity/phonological/pause/0")
    c3_io.write_json_safe(
        out_dir,
        c3_judge.JUDGMENTS_FILENAME,
        [
            {
                "key": "english/ambiguity/phonological/pause/0",
                "judge_name": "manual",
                "judge_config_sha256": "a" * 64,
                "correct": True,
                "raw_judge_output": "yes",
                "prediction_sha256": "b" * 64,
                "prompt_sha256": "c" * 64,
            }
        ],
    )
    with pytest.raises(ValueError, match="Malformed verdict fields"):
        await c3_serving.evaluate_saved_c3_output_dir_async(
            output_dir=out_dir, dataset_path=c3_ds, strict_checksums=False, run_judges=False
        )
    (out_dir / c3_judge.JUDGMENTS_FILENAME).unlink()

    retain_out = tmp_path / "c3_retain_check"
    retain_samples = _c3_samples(
        c3_ds,
        "--c3-language english --c3-scope full --c3-max-instances-per-subtask 1 --c3-categories /ambiguity/phonological/generation",
        ("--c3-output-dir", str(retain_out)),
    )
    wav = _make_audio_bytes()
    await _drive_c3_samples(
        retain_samples,
        lambda *a, **kw: asyncio.sleep(0, result=_StubTurnOutput(generated_text="Spoken", output_audio_bytes=wav)),
    )
    (retain_out / "generated_audio/english/ambiguity/phonological/generation/0/turn_0.wav").unlink()
    with pytest.raises(FileNotFoundError, match="Retained audio file missing on disk"):
        await c3_serving.evaluate_saved_c3_output_dir_async(
            output_dir=retain_out, dataset_path=c3_ds, strict_checksums=False, run_judges=False
        )


async def test_c3_end_to_end_serve_dispatcher_secret_redaction_model_discovery_and_offline_summarize(
    c3_ds: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    asr_secret, judge_secret = "DUMMY_ASR_SECRET_KEY_111", "DUMMY_JUDGE_SECRET_KEY_222"

    redaction_args = _parse_c3_serve_args(
        None, f"--c3-asr-api-key {asr_secret} --c3-judge-model Qwen/Qwen3-235B --c3-judge-api-key {judge_secret}"
    )
    print(redaction_args)
    startup_log = capsys.readouterr()
    assert asr_secret not in startup_log.out and judge_secret not in startup_log.out
    assert "c3_asr_api_key='***'" in startup_log.out and "c3_judge_api_key='***'" in startup_log.out
    built_judges = c3_serving.build_judge_configs_from_args(redaction_args)
    assert judge_secret not in repr(built_judges[0])
    assert built_judges[0].resolve_headers()["Authorization"] == f"Bearer {judge_secret}"

    recorded_payloads: list[dict[str, Any]] = []
    seen_judge_auth: list[str] = []

    async def handle_models(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [{"id": "openbmb/MiniCPM-o-4_5", "object": "model", "root": "openbmb/MiniCPM-o-4_5"}],
            }
        )

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        recorded_payloads.append({k: v for k, v in body.items() if k != "cache_salt"})
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for chunk in (
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "<think>plan</think>\nVisible E2E reply"},
                        "finish_reason": None,
                    }
                ],
                "modality": "text",
                "usage": {"prompt_tokens": 16, "completion_tokens": 4},
            },
            {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "modality": "text",
                "usage": {"prompt_tokens": 16, "completion_tokens": 4},
            },
        ):
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def handle_judge(request: web.Request) -> web.Response:
        seen_judge_auth.append(request.headers.get("Authorization", ""))
        assert "plan" not in (await request.json())["messages"][1]["content"]
        return web.json_response(
            {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "The answer is: yes."}}]}
        )

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_post("/judge/v1/chat/completions", handle_judge)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = int(site._server.sockets[0].getsockname()[1])  # type: ignore[union-attr]
        base_url, judge_url = f"http://127.0.0.1:{port}", f"http://127.0.0.1:{port}/judge/v1"

        async def _run_online(out_dir: Path, explicit_model: str | None, extra_flags: str = "") -> list[dict[str, Any]]:
            recorded_payloads.clear()
            common = [
                *"--backend openai-chat-omni --endpoint /v1/chat/completions --dataset-name c3 --c3-language english --c3-mini --seed 17 --num-prompts 1 --c3-enable-thinking false --c3-no-retain-audio --c3-no-strict-checksums --c3-evaluate --c3-judge-model Qwen/Qwen3-235B-A22B-Instruct-2507".split(),
                "--dataset-path",
                str(c3_ds),
                "--c3-asr-api-key",
                asr_secret,
                "--c3-output-dir",
                str(out_dir),
                "--c3-judge-base-url",
                judge_url,
                "--c3-judge-api-key",
                judge_secret,
                *extra_flags.split(),
            ]
            if explicit_model is not None:
                common.extend(["--model", explicit_model])

            if _HAS_REAL_VLLM:
                from vllm_omni.benchmarks import serve as serve_mod
                from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand

                res_dir = out_dir.parent / f"{out_dir.name}_json"
                res_dir.mkdir(parents=True, exist_ok=True)
                real_parser = TrackingArgumentParser()
                OmniBenchmarkServingSubcommand.add_cli_args(real_parser)
                real_args = real_parser.parse_args(
                    [
                        *common,
                        "--base-url",
                        base_url,
                        *"--skip-tokenizer-init --ready-check-timeout-sec 0 --num-warmups 0 --max-concurrency 1 --disable-tqdm --save-result --result-filename res.json".split(),
                        "--result-dir",
                        str(res_dir),
                    ]
                )
                omni_cli_args.preprocess_serve_args(real_args)
                capsys.readouterr()
                bench_res = await serve_mod.main_async(real_args)
                stdio = capsys.readouterr()
                assert asr_secret not in stdio.out and asr_secret not in stdio.err
                assert judge_secret not in stdio.out and judge_secret not in stdio.err
                assert bench_res["completed"] == 1 and bench_res["c3_status"] == "complete"
                saved_bench = json.loads((res_dir / "res.json").read_text(encoding="utf-8"))
                assert saved_bench["c3_status"] == "complete" and saved_bench["c3_english_micro_accuracy"] == 1.0
            else:
                stub_args = _build_tracking_serve_parser().parse_args(common)
                omni_cli_args.preprocess_serve_args(stub_args)
                samples = c3_serving.get_c3_samples(stub_args)
                assert isinstance(samples[0], c3_serving.C3SampleRequest) and asr_secret not in repr(samples[0].context)
                async with aiohttp.ClientSession() as http_sess:
                    discovered_id = stub_args.model
                    if not discovered_id:
                        async with http_sess.get(f"{base_url}/v1/models") as m_resp:
                            card = (await m_resp.json())["data"][0]
                            discovered_id, _ = str(card["id"]), str(card["root"])

                    async def _sse_turn(request_func_input: Any, session: Any, pbar: Any = None) -> _StubTurnOutput:
                        payload = {
                            "model": request_func_input.model_name or request_func_input.model,
                            "messages": request_func_input.omni_chat_messages,
                            "temperature": 0.0,
                            "max_tokens": request_func_input.output_len,
                            "stream": True,
                            **dict(request_func_input.extra_body or {}),
                        }
                        parts: list[str] = []
                        finish_reason: str | None = None
                        async with session.post(request_func_input.api_url, json=payload) as resp:
                            raw_sse = (await resp.read()).decode()
                        for frame in raw_sse.splitlines():
                            if frame.startswith("data: ") and frame != "data: [DONE]":
                                ch = json.loads(frame.removeprefix("data: "))["choices"][0]
                                finish_reason = ch.get("finish_reason") or finish_reason
                                if txt := (ch.get("delta") or {}).get("content"):
                                    parts.append(str(txt))
                        return _StubTurnOutput(
                            generated_text="".join(parts),
                            prompt_len=16,
                            output_tokens=4,
                            latency=0.05,
                            ttft=0.01,
                            itl=[0.01],
                            finish_reason=finish_reason,
                        )

                    bound = c3_serving.bind_c3_request_func(samples, _sse_turn, output_factory=_StubTurnOutput)
                    outs: list[_StubTurnOutput] = []
                    for sample in samples:
                        rfi = SimpleNamespace(
                            model=discovered_id,
                            model_name=stub_args.served_model_name,
                            api_url=f"{base_url}/v1/chat/completions",
                            output_len=sample.expected_output_len,
                            extra_body=dict(stub_args.extra_body or {}),
                        )
                        c3_serving.attach_c3_sample(sample, rfi)
                        outs.append(await bound(request_func_input=rfi, session=http_sess, pbar=None))
                    fin = await c3_serving.finalize_c3_eval(samples, outs)
                    assert fin is not None and fin["status"] == "complete"
            return list(recorded_payloads)

        omitted_out, explicit_out = tmp_path / "e2e_omitted", tmp_path / "e2e_explicit"
        omitted_payloads = await _run_online(omitted_out, explicit_model=None)
        explicit_payloads = await _run_online(explicit_out, explicit_model="openbmb/MiniCPM-o-4_5")
        assert omitted_payloads and omitted_payloads == explicit_payloads
        assert omitted_payloads[0]["model"] == "openbmb/MiniCPM-o-4_5"
        assert omitted_payloads[0]["chat_template_kwargs"] == {"use_tts_template": True, "enable_thinking": False}
        assert seen_judge_auth and all(h == f"Bearer {judge_secret}" for h in seen_judge_auth)

        omitted_run = json.loads((omitted_out / "run.json").read_text(encoding="utf-8"))
        explicit_run = json.loads((explicit_out / "run.json").read_text(encoding="utf-8"))
        assert omitted_run["effective_model_profile"] == explicit_run["effective_model_profile"] == "minicpm_o"
        assert len(omitted_run["selected_instance_keys"]) == 1
        assert omitted_run["selected_instance_keys"] == explicit_run["selected_instance_keys"]

        mt_omitted = await _run_online(tmp_path / "mt_omitted", None, "--c3-categories /context-dependency/multi-turn")
        mt_explicit = await _run_online(
            tmp_path / "mt_explicit", "openbmb/MiniCPM-o-4_5", "--c3-categories /context-dependency/multi-turn"
        )
        assert len(mt_omitted) == 3 and mt_omitted == mt_explicit
        assert all(
            p["chat_template_kwargs"] == {"use_tts_template": True, "enable_thinking": False} for p in mt_omitted
        )

        zh_base = _c3_samples(
            c3_ds,
            "--c3-language chinese --c3-categories /context-dependency/multi-turn --c3-max-instances-per-subtask 1 --c3-no-retain-audio",
        )[0]
        sixteen_inst = replace(
            zh_base.instance,
            key="chinese/context-dependency/multi-turn/8",
            data_id="/context-dependency/multi-turn/8",
            instance_index=8,
            audio_relpaths=(zh_base.instance.audio_relpaths[0],) * 16,
            user_turn_texts=tuple(f"第{i + 1}轮提问" for i in range(16)),
        )
        seen_16: list[list[dict[str, Any]]] = []

        async def _sixteen_turn(turn_rfi: Any, session: Any, pbar: Any = None) -> _StubTurnOutput:
            assert turn_rfi.extra_body["chat_template_kwargs"] == {"use_tts_template": True}
            seen_16.append(list(turn_rfi.omni_chat_messages))
            return _StubTurnOutput(generated_text="清楚的回答")

        sixteen_outs, _ = await _drive_c3_samples(
            [replace(zh_base, instance=sixteen_inst)], _sixteen_turn, discovered_model="openbmb/MiniCPM-o-4_5"
        )
        assert (
            sixteen_outs[0].success and len(seen_16) == 16 and sum(1 for m in seen_16[-1] if m["role"] == "user") == 16
        )

        for flag_str in ("--language english --mini", ""):
            sum_res = await _run_c3_cli(
                f"summarize --no-strict-checksums {flag_str}",
                ("--output-dir", str(omitted_out), "--dataset-path", str(c3_ds)),
            )
            saved_c3_res = json.loads((omitted_out / c3_serving.RESULTS_JSON_FILENAME).read_text(encoding="utf-8"))
            for doc in (sum_res, saved_c3_res):
                assert (
                    doc["selected_instances"],
                    doc["generated_instances"],
                    doc["pending_judgments"],
                    doc["status"],
                ) == (1, 1, 0, "complete")

        partial_fail_out = tmp_path / "e2e_partial_fail"
        two_samples = _c3_samples(
            c3_ds,
            "--c3-language english --c3-mini --seed 17 --num-prompts 2 --c3-no-retain-audio --c3-evaluate --c3-judge-model Qwen/Qwen3-235B-A22B-Instruct-2507",
            (
                "--c3-output-dir",
                str(partial_fail_out),
                "--c3-judge-base-url",
                judge_url,
                "--c3-judge-api-key",
                judge_secret,
            ),
        )
        idx = 0

        async def _first_ok_second_fail(turn_rfi: Any, session: Any, pbar: Any = None) -> _StubTurnOutput:
            nonlocal idx
            idx += 1
            return (
                _StubTurnOutput(generated_text="OK") if idx == 1 else _StubTurnOutput(success=False, error="HTTP 500")
            )

        await _drive_c3_samples(two_samples, _first_ok_second_fail)
        fail_sum = await _run_c3_cli(
            "summarize --no-strict-checksums", ("--output-dir", str(partial_fail_out), "--dataset-path", str(c3_ds))
        )
        assert (
            fail_sum["selected_instances"],
            fail_sum["generated_instances"],
            len(fail_sum["failed_generations"]),
            fail_sum["status"],
        ) == (2, 1, 1, "incomplete")

        # Partial local dataset with 5 JSON records and only selected audio clips on disk:
        heterograph_spec = c3_data.classify_c3_instance_key("english/ambiguity/phonological/heterograph/0")
        partial_dataset = tmp_path / "partial_heterograph_dataset"
        _write_json_fixture(
            partial_dataset / heterograph_spec.source_json_relpath,
            [
                {"content": f"Homophone {idx}.", "problem": f"Word {idx}?", "notation": f"Ans {idx}."}
                for idx in range(5)
            ],
        )
        speech_dir = partial_dataset / heterograph_spec.speech_dir_relpath
        speech_dir.mkdir(parents=True, exist_ok=True)
        clip_bytes = _make_audio_bytes()
        for present_idx in (0, 1):
            (speech_dir / f"{present_idx}.mp3").write_bytes(clip_bytes)

        mini_partial_out = tmp_path / "e2e_mini_partial_clips"
        mini_samples = _c3_samples(
            partial_dataset,
            "--c3-language english --c3-categories /ambiguity/phonological/heterograph --c3-mini --c3-no-retain-audio --c3-evaluate --c3-judge-model Qwen/Qwen3-235B-A22B-Instruct-2507",
            (
                "--c3-output-dir",
                str(mini_partial_out),
                "--c3-judge-base-url",
                judge_url,
                "--c3-judge-api-key",
                judge_secret,
            ),
        )
        assert [s.instance.key for s in mini_samples] == [
            "english/ambiguity/phonological/heterograph/0",
            "english/ambiguity/phonological/heterograph/1",
        ]
        await _drive_c3_samples(
            mini_samples, lambda *a, **kw: asyncio.sleep(0, result=_StubTurnOutput(generated_text="Resolved"))
        )
        for offline_flags in ("summarize --no-strict-checksums --mini", "summarize --no-strict-checksums"):
            mini_summary = await _run_c3_cli(
                offline_flags, ("--output-dir", str(mini_partial_out), "--dataset-path", str(partial_dataset))
            )
            assert (
                mini_summary["selected_instances"],
                mini_summary["generated_instances"],
                mini_summary["status"],
            ) == (
                2,
                2,
                "complete",
            )

        # Also verify noncontiguous shuffled saved indices ([4, 0] via --seed 7 --num-prompts 2) when 1..3.mp3 are absent:
        for idx in range(5):
            (speech_dir / f"{idx}.mp3").write_bytes(clip_bytes)
        noncontiguous_out = tmp_path / "e2e_noncontiguous_clips"
        noncontiguous_samples = _c3_samples(
            partial_dataset,
            "--c3-language english --c3-categories /ambiguity/phonological/heterograph --seed 7 --num-prompts 2 --c3-no-retain-audio --c3-evaluate --c3-judge-model Qwen/Qwen3-235B-A22B-Instruct-2507",
            (
                "--c3-output-dir",
                str(noncontiguous_out),
                "--c3-judge-base-url",
                judge_url,
                "--c3-judge-api-key",
                judge_secret,
            ),
        )
        assert [s.instance.instance_index for s in noncontiguous_samples] == [4, 0]
        await _drive_c3_samples(
            noncontiguous_samples, lambda *a, **kw: asyncio.sleep(0, result=_StubTurnOutput(generated_text="Resolved"))
        )
        for unselected_idx in (1, 2, 3):
            (speech_dir / f"{unselected_idx}.mp3").unlink()
        noncontiguous_summary = await _run_c3_cli(
            "summarize --no-strict-checksums",
            ("--output-dir", str(noncontiguous_out), "--dataset-path", str(partial_dataset)),
        )
        assert (noncontiguous_summary["selected_instances"], noncontiguous_summary["status"]) == (2, "complete")
        assert [
            inst.instance_index
            for inst in c3_data.load_c3_instances(
                partial_dataset,
                language="english",
                categories_filter=("/ambiguity/phonological/heterograph",),
                selected_indices_by_subtask={("english", "/ambiguity/phonological/heterograph"): {4}},
                max_instances_per_subtask=1,
            )
        ] == [4]
        assert [
            inst.instance_index
            for inst in c3_data.load_c3_instances(
                partial_dataset,
                language="english",
                categories_filter=("/ambiguity/phonological/heterograph",),
                selected_indices_by_subtask={("english", "/ambiguity/phonological/heterograph"): {0, 4}},
                max_instances_per_subtask=2,
            )
        ] == [0, 4]

        # Since 1.mp3 was removed above, summarizing mini_partial_out (which selected 0 and 1) must fail cleanly:
        for offline_flags in ("summarize --no-strict-checksums --mini", "summarize --no-strict-checksums"):
            with pytest.raises(FileNotFoundError, match=r"1\.mp3"):
                await _run_c3_cli(
                    offline_flags,
                    ("--output-dir", str(mini_partial_out), "--dataset-path", str(partial_dataset)),
                )
    finally:
        await runner.cleanup()
