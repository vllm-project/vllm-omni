# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Data integrity, legal video prefixes, and conservative answer accounting."""

import argparse
import contextlib
import hashlib
import http.server
import io
import json
import os
import subprocess
import sys
import threading
import time
import wave
import zipfile
from types import SimpleNamespace

import numpy as np
import psutil
import pytest
import yaml

from benchmarks.qwen3_omni.history_policy.analysis import (
    bootstrap_ratio,
    context_audit,
    extended_replay,
    freeze_prefixes,
    input_token_counts,
    observations,
    processing_throughput,
    service_throughput,
    visual_batch_sizes,
)
from benchmarks.qwen3_omni.history_policy.data import fetch_video, normalize
from benchmarks.qwen3_omni.history_policy.experiment import Server, legacy_regression, profile, source_manifest
from benchmarks.qwen3_omni.history_policy.legacy import IMAGE, request_messages
from benchmarks.qwen3_omni.history_policy.pipeline import verified_cohort
from benchmarks.qwen3_omni.history_policy.report import generate, needs_extension
from benchmarks.qwen3_omni.history_policy.runner import parse_answer, question_text
from benchmarks.qwen3_omni.history_policy.source_identity import overlap
from benchmarks.qwen3_omni.history_policy.speech import content_audit, speech_markup, verified_recordings

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_visual_batch_measurements_use_fitted_sources_and_include_retries(tmp_path):
    rows = [
        {"event": "aux_prepared", "visual_source_kind": "frames", "visual_source_items": size} for size in (17, 17, 100)
    ]
    rows += [
        {"event": "aux_prepared", "visual_source_kind": "long", "visual_source_items": 3},
        {"event": "aux_prepared", "visual_source_kind": None, "visual_source_items": 0},
        {"event": "summary_apply", "visual_source_kind": "frames", "visual_source_items": 100},
    ]
    (tmp_path / "observe-1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert visual_batch_sizes(tmp_path) == {
        "frames": {"prepared_requests": 3, "source_count_histogram": {17: 2, 100: 1}},
        "long": {"prepared_requests": 1, "source_count_histogram": {3: 1}},
    }


def test_speech_spelling_is_literal_and_preserves_digits_negation_and_option_labels():
    question = {"question": "Which overlay is NOT visible now?", "options": ["RTX1MUM", "RTX2MUM"]}
    recognized = (
        "Which overlay is NOT visible now? Option A letter R letter T letter X one letter M letter U letter M. "
        "Option B letter R letter T letter X two letter M letter U letter M."
    )
    assert content_audit(question, recognized)["content_consistent"]
    assert not content_audit(question, recognized.replace("X one", "X two"))["content_consistent"]
    assert not content_audit(question, recognized.replace("NOT ", ""))["content_consistent"]
    markup = speech_markup(question)
    assert "NOT visible" in markup and "<say-as" in markup and "Option " in markup


def test_literal_spelled_names_do_not_accept_other_players_or_expanded_initials():
    question = {"question": "Who is serving now?", "options": ["Xu xin", "Fan Z.D."]}
    recognized = (
        "Who is serving now? Option A letter X letter U letter X letter I letter N. "
        "Option B letter F letter A letter N letter Z letter D."
    )
    assert content_audit(question, recognized)["content_consistent"]
    assert not content_audit(question, "Who is serving now? A Zhu Xin B Fan Zhendong")["content_consistent"]


def test_phonetic_letters_and_british_number_format_preserve_exact_identifiers():
    question = {"question": "Which plate is visible now?", "options": ["DLX3080", "CAR4080"]}
    recognized = (
        "Which plate is visible now? Option Alfa letter Delta letter Lima letter X-ray three thousand and eighty. "
        "Option Bravo letter Charlie letter Alfa letter Romeo four thousand and eighty."
    )
    assert content_audit(question, recognized)["content_consistent"]
    assert not content_audit(question, recognized.replace("letter Delta", "letter Victor"))["content_consistent"]
    assert not content_audit(question, recognized.replace("three thousand", "five thousand"))["content_consistent"]


def test_verified_speech_cache_checks_audio_and_recognized_options(tmp_path):
    question = {"id": "q", "time_s": 1.0, "question": "Which color is visible now?", "options": ["red", "blue"]}
    audio = tmp_path / "speech.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * 1600)
    record = {
        "verified": True,
        "path": audio.name,
        "sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
        "transcript": question_text(question),
        "asr_text": question_text(question),
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"questions": {"v/q": record}}))
    manifest = {"cases": [{"id": "v", "questions": [question]}]}
    assert verified_recordings(manifest, tmp_path)
    record["asr_text"] = record["asr_text"].replace("A. red", "A. green")
    path.write_text(json.dumps({"questions": {"v/q": record}}))
    with pytest.raises(ValueError, match="audit is inconsistent"):
        verified_recordings(manifest, tmp_path)
    record["asr_text"] = record["transcript"]
    path.write_text(json.dumps({"questions": {"v/q": record}}))
    audio.write_bytes(b"changed recording")
    with pytest.raises(ValueError, match="content changed"):
        verified_recordings(manifest, tmp_path)


def test_completed_legacy_audit_can_resume_but_modified_material_cannot(tmp_path):
    fixture = tmp_path / "fixture.json"
    fixture.write_text("captured source")
    audit = {
        "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "summary_target_tokens": 768,
        "hard_limits": [2048, 4096],
    }
    (tmp_path / "legacy-summary-audit.json").write_text(json.dumps(audit))
    directory = tmp_path / "legacy-summary-regression"
    directory.mkdir()
    (directory / "source.json").write_text(json.dumps(source_manifest()))
    (directory / "deploy.yaml").write_text(yaml.safe_dump(profile({}, "full_history", 2)))
    (directory / "launch.json").write_text(json.dumps({"command": ["serve", "weights"]}))
    args = argparse.Namespace(output=tmp_path, legacy_fixture=fixture, model="weights", gpus=2)
    assert legacy_regression(args) == audit
    args.summary_target_tokens = 512
    with pytest.raises(ValueError, match="generation settings"):
        legacy_regression(args)
    args.summary_target_tokens = 768
    fixture.write_text("different source")
    with pytest.raises(ValueError, match="source material"):
        legacy_regression(args)


@pytest.mark.parametrize("target", [128, 768])
@pytest.mark.parametrize("visual", [False, True])
def test_legacy_run_keeps_captured_settings_separate_from_current_limits(tmp_path, monkeypatch, target, visual):
    from benchmarks.qwen3_omni.history_policy import experiment, legacy

    case = {
        "id": "captured",
        "video_id": "v",
        "images": [],
        "system": "original prompt",
        "user": "Visual source messages 1–8:\nA person puts a red cup on a shelf."
        if visual
        else "Remember that my preferred color is red.",
        "prompt_sha256": "captured-hash",
    }
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps({"cases": [case]}))

    @contextlib.contextmanager
    def server(args, directory, options, mode):
        directory.mkdir()
        yield

    requests = []

    def response(request, timeout):
        requests.append(json.loads(request.data))
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": "A person puts a red cup on a shelf."}}
                    ],
                    "usage": {"completion_tokens": 16},
                }
            ).encode()
        )

    monkeypatch.setattr(experiment, "Server", server)
    monkeypatch.setattr(legacy.urllib.request, "urlopen", response)
    args = argparse.Namespace(output=tmp_path, legacy_fixture=fixture, summary_target_tokens=target, port=1234)
    result = legacy.run(args)
    assert result["hard_limits"] == [2048, 4096]
    assert result["captured"]["passed"] == 1
    assert all(row["passed"] for row in result["by_hard_limit"].values())
    assert len(requests) == 7
    assert requests[0]["messages"][0]["content"] == case["system"]
    assert requests[0]["repetition_penalty"] == 1.0
    assert requests[0]["max_tokens"] == 512
    assert all(request["repetition_penalty"] == (1.05 if visual else 1.0) for request in requests[1:])
    assert [request["max_tokens"] for request in requests[1:]] == ([4096] * 6 if visual else [2048] * 3 + [4096] * 3)


def test_captured_summary_replay_preserves_text_and_checks_image_material(tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(b"captured pixels")
    case = {
        "user": "PREVIOUS_MEMORY\nold\nNEW_DIALOGUE\n" + IMAGE + "\nEND_NEW_DIALOGUE",
        "images": [
            {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        ],
    }
    messages = request_messages(case, tmp_path, "instructions")
    assert messages[1]["content"][0]["text"] == "PREVIOUS_MEMORY\nold\nNEW_DIALOGUE\n"
    assert messages[1]["content"][2]["text"] == "\nEND_NEW_DIALOGUE"
    path.write_bytes(b"changed pixels")
    with pytest.raises(ValueError, match="image changed"):
        request_messages(case, tmp_path, "instructions")


def test_missing_high_limit_regression_stops_before_allocating_video_gpus(tmp_path, monkeypatch):
    from benchmarks.qwen3_omni.history_policy import experiment

    (tmp_path / "calibration.json").write_text('{"cases": []}')
    (tmp_path / "legacy-summary-audit.json").write_text(
        json.dumps(
            {
                "by_hard_limit": {"1024": {"passed": True}},
                "summary_target_tokens": 768,
            }
        )
    )
    monkeypatch.setattr(experiment, "run_once", lambda *args, **kwargs: pytest.fail("Unexpected GPU allocation"))
    args = argparse.Namespace(data_root=tmp_path, output=tmp_path)
    with pytest.raises(ValueError, match="missing a requested summary hard limit"):
        experiment.tune(args)


def test_throughput_uses_complete_session_envelope_with_import_cost_separate():
    sessions = [{"started": 100, "ended": 120, "turns": 3}, {"started": 115, "ended": 140, "turns": 5}]
    a = service_throughput({"wall_s": 63, "sessions": sessions})
    b = service_throughput({"wall_s": 119, "sessions": sessions})
    assert a == b == {"service_wall_s": 40, "completed_turns": 8, "qps": 0.2}
    assert service_throughput({"sessions": []})["qps"] is None


def test_different_truncated_outputs_still_count_as_repeated_failed_source(tmp_path):
    (tmp_path / "results.jsonl").write_text(json.dumps({"event": "session", "session_id": "a"}) + "\n")
    applications = [
        {
            "event": "summary_apply",
            "session_id": "a",
            "source_key": "same",
            "text_sha256": str(i),
            "accepted": False,
            "finish_reason": "length",
        }
        for i in range(3)
    ]
    (tmp_path / "observe-1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in applications))
    result = observations(tmp_path)
    assert result["max_identical_truncated_rejections"] == 1
    assert result["max_source_truncated_rejections"] == 3


@pytest.mark.parametrize("clipped", [0, 1])
def test_complete_replay_rejects_uncompressed_sources_clipped_from_context(tmp_path, monkeypatch, clipped):
    session = {"video_id": "v", "frames": 600, "accepted_frames": 600}
    (tmp_path / "cohort.json").write_text(json.dumps({"passed": True, "sessions": [session]}))
    (tmp_path / "results.jsonl").write_text(
        json.dumps(
            {
                "event": "turn",
                "video_id": "v",
                "question_id": "q",
                "parsed": "B",
            }
        )
        + "\n"
    )
    observation = {
        "session_progress": {"s": {"accepted": 2, "foreground_prompts_using_memory": 1}},
        "max_source_truncated_rejections": 0,
        "visual_omissions": 0,
        "dialogue_omissions": 0,
        "foreground_context_omissions": clipped,
        "observer_dropped": 0,
    }
    module = "benchmarks.qwen3_omni.history_policy.analysis"
    monkeypatch.setattr(module + ".observations", lambda _: observation)
    monkeypatch.setattr(module + ".context_audit", lambda _: {"passed": True})
    manifest = {
        "cases": [
            {
                "id": "v",
                "subset": "real",
                "horizon_s": 600,
                "questions": [{"id": "q", "time_s": 550, "answer": "A", "ability": "episodic memory"}],
            }
        ]
    }
    result = extended_replay(manifest, tmp_path, {"v": {"question_ids": []}})
    assert result["passed"] is (not clipped)
    assert result["quality"]["post_window"]["visual_memory"] == {"questions": 1, "correct": 0, "accuracy": 0}


def test_pre_content_audit_manifests_are_rejected_without_replacing_evidence(tmp_path):
    path = tmp_path / "calibration.json"
    original = json.dumps({"version": 1, "cases": []})
    path.write_text(original)
    with pytest.raises(ValueError, match="source audit"):
        verified_cohort(tmp_path, "calibration", workers=1)
    assert path.read_text() == original


def test_source_identity_detects_reencoding_and_non_round_clip_offset():
    source = np.random.default_rng(42).integers(0, 240, (180, 16, 16, 3), dtype=np.uint8)
    evidence = overlap(source, source[5:] + 1)
    assert evidence is not None
    assert evidence["second_offset_s"] == -5
    assert evidence["overlap_s"] == 175


def test_same_static_background_with_different_motion_is_not_a_duplicate():
    rng = np.random.default_rng(42)
    a, b = np.full((180, 16, 16, 3), 100, dtype=np.uint8), np.full((180, 16, 16, 3), 100, dtype=np.uint8)
    a[:, :2, :2] = rng.integers(95, 105, (180, 2, 2, 3))
    b[:, :2, :2] = rng.integers(95, 105, (180, 2, 2, 3))
    assert overlap(a, b) is None


def test_short_common_intro_does_not_merge_different_source_videos():
    rng = np.random.default_rng(42)
    a = rng.integers(0, 240, (180, 16, 16, 3), dtype=np.uint8)
    b = rng.integers(0, 240, (180, 16, 16, 3), dtype=np.uint8)
    b[:30] = a[:30]
    assert overlap(a, b) is None


def test_startup_interruption_reaps_workers_in_separate_process_groups(tmp_path, monkeypatch):
    server = Server(argparse.Namespace(gpus=2), tmp_path, {}, "incremental")
    marker = tmp_path / "worker.pid"
    worker = None

    def start():
        nonlocal worker
        code = (
            "import subprocess,sys,time;from pathlib import Path;"
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(300)'],start_new_session=True);"
            "Path(sys.argv[1]+'.tmp').write_text(str(p.pid));"
            "Path(sys.argv[1]+'.tmp').replace(sys.argv[1]);time.sleep(300)"
        )
        server.process = subprocess.Popen(
            [sys.executable, "-c", code, str(marker)],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        worker = psutil.Process(int(marker.read_text()))
        raise KeyboardInterrupt

    monkeypatch.setattr(server, "_start", start)
    try:
        with pytest.raises(KeyboardInterrupt):
            with server:
                pytest.fail("Interrupted startup must not enter the experiment")
        assert server.process.poll() is not None
        assert worker is not None
        assert not worker.is_running() or worker.status() == psutil.STATUS_ZOMBIE
    finally:
        # Bound the reproducer itself even if the cleanup contract regresses.
        for process in (worker, psutil.Process(server.process.pid) if server.process.poll() is None else None):
            if process is not None:
                try:
                    process.kill()
                except psutil.NoSuchProcess:
                    pass


@pytest.mark.parametrize(
    "text,answer",
    [
        ("B", "B"),
        ("B. The shirt is blue.", "B"),
        ("C. A towel.", "C"),
        ("B. Fan Z.D. is preparing to serve.", "B"),
        ("Answer: C", "C"),
        ("A or B", None),
        ("A, B", None),
        ("The answer is probably B", None),
        ("E", None),
        ("", None),
    ],
)
def test_strict_answer_parser(text, answer):
    assert parse_answer(text, 4) == answer


def test_question_wire_text_excludes_reference_and_ability():
    question = {"question": "What color?", "options": ["red", "blue"], "answer": "B", "ability": "episodic memory"}
    assert question_text(question) == "What color?\nA. red\nB. blue"


def test_sqa_time_order_is_not_silently_rewritten():
    def question(time):
        return {
            "time_stamp": time,
            "question": "The person from the previous question?",
            "options": ["x", "y"],
            "answer": "A",
            "task_type": "Sequential Question Answering",
        }

    cases, excluded = normalize(
        [{"video_path": "./videos/sample_7_sqa.mp4", "questions": [question("00:04:00"), question("00:03:00")]}], "sqa"
    )
    assert cases == []
    assert excluded == [{"id": "sqa-7", "reason": "nonmonotonic_dialogue"}]


def test_option_label_validation_preserves_player_initials():
    question = {"time_stamp": "00:00:01", "question": "Who?", "task_type": "SQA", "answer": "A"}
    rows = [
        {
            "video_path": "sample_14_sqa.mp4",
            "questions": [
                {**question, "options": ["A.Lebrun.", "Fan Z.D.", "Xu xin.", "Ma Lin."]},
            ],
        }
    ]
    cases, excluded = normalize(rows, "sqa")
    assert not excluded
    assert cases[0]["questions"][0]["options"][0] == "A.Lebrun."
    malformed = [
        {
            "video_path": "sample_14_sqa.mp4",
            "questions": [
                {**question, "options": ["A.107.", "B.93.", "B.91.", "D.99."]},
            ],
        }
    ]
    assert normalize(malformed, "sqa") == ([], [{"id": "sqa-14", "reason": "inconsistent_option_labels"}])


def test_prefix_uses_baseline_capacity_not_candidate_success(tmp_path):
    manifest = {
        "cases": [{"id": "v", "horizon_s": 600, "questions": [{"id": "0", "time_s": 100}, {"id": "1", "time_s": 200}]}]
    }
    (tmp_path / "results.jsonl").write_text(
        json.dumps({"event": "failure", "video_id": "v", "status": "capacity", "time_s": 200}) + "\n"
    )
    prefix = freeze_prefixes(manifest, [tmp_path])
    assert prefix["v"]["question_ids"] == ["0"]
    (tmp_path / "results.jsonl").write_text(
        json.dumps({"event": "failure", "video_id": "v", "status": "failed", "time_s": 200}) + "\n"
    )
    with pytest.raises(ValueError, match="non-capacity"):
        freeze_prefixes(manifest, [tmp_path])


def test_first_question_after_capacity_is_reported_as_noncomparable(tmp_path):
    manifest = {"cases": [{"id": "v", "horizon_s": 600, "questions": [{"id": "0", "time_s": 500}]}]}
    (tmp_path / "results.jsonl").write_text(
        json.dumps({"event": "failure", "video_id": "v", "status": "capacity", "time_s": 500}) + "\n"
    )
    prefix = freeze_prefixes(manifest, [tmp_path])["v"]
    assert prefix["question_ids"] == []
    assert prefix["status"] == "no_question_before_capacity"


def test_missing_answers_remain_in_quality_denominator():
    result = bootstrap_ratio({"first": [(1, 1)], "second": [(1, 0)]}, repeats=100)
    assert result["questions"] == 2
    assert result["baseline_accuracy"] == 1
    assert result["candidate_accuracy"] == 0.5
    assert result["ratio"] == 0.5
    assert result["ci95"][0] == 0


def test_undefined_bootstrap_demands_more_data_and_never_passes_quality(tmp_path):
    result = bootstrap_ratio({"a": [(1, 1)], "b": [(0, 0)], "c": [(0, 1)]}, repeats=100)
    assert result["ratio"] == 2
    assert result["undefined_bootstrap_samples"] > 0
    assert result["ci95"] is None
    (tmp_path / "formal-pooled-quality.json").write_text(json.dumps({"8": {"visual_memory": result}}))
    assert needs_extension(tmp_path)
    report = generate(tmp_path)
    assert not report["gates"]["quality"]
    assert not report["passed"]


def test_uncertain_quality_extends_even_when_point_estimate_fails(tmp_path):
    (tmp_path / "formal-pooled-quality.json").write_text(
        json.dumps(
            {
                "8": {"visual_memory": {"ratio": 0.85, "ci95": [0.75, 1.01]}},
            }
        )
    )
    assert needs_extension(tmp_path)


def test_context_audit_rejects_a_future_frame(tmp_path):
    (tmp_path / "results.jsonl").write_text(
        json.dumps(
            {
                "event": "turn",
                "session_id": "s",
                "video_id": "v",
                "question_id": "0",
                "started": 100.0,
                "ended": 110.0,
                "time_s": 10.0,
            }
        )
        + "\n"
    )
    assert not context_audit(tmp_path)["passed"]
    path = tmp_path / "observe-1.jsonl"
    row = {"event": "foreground_context", "session_id": "s", "mono": 101.0, "frame_times": [9.0, 11.0]}
    path.write_text(json.dumps(row) + "\n")
    assert context_audit(tmp_path)["future_frame_contexts"] == [["v", "0"]]
    row["frame_times"] = [9.0, 10.0]
    path.write_text(json.dumps(row) + "\n")
    assert context_audit(tmp_path)["passed"]


def test_speech_audit_rejects_changed_option_despite_small_overall_wer():
    question = {
        "question": "Which color was visible on the object that the person was holding before?",
        "options": ["red", "blue", "green", "yellow"],
    }
    transcript = question_text(question)
    assert content_audit(question, transcript)["content_consistent"]
    audit = content_audit(question, transcript.replace("A. red", "A. white"))
    assert audit["word_error_rate"] < 0.15
    assert not audit["content_consistent"]
    assert not content_audit(question, transcript.replace("before", "after"))["content_consistent"]


@pytest.fixture
def archive_server():
    payload = os.urandom(256 * 1024)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("sample_1/video.mp4", payload)
        archive.writestr("sample_2/video.mp4", os.urandom(512 * 1024))
    raw = buffer.getvalue()
    ranges = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            ranges.append((start, end))
            body = raw[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(raw)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/archive.zip", payload, ranges, len(raw)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_selected_media_range_is_inflated_and_crc_checked(tmp_path, monkeypatch, archive_server):
    url, payload, ranges, archive_size = archive_server
    monkeypatch.setattr("benchmarks.qwen3_omni.history_policy.data.archive", lambda case: (url, "sample_1/video.mp4"))
    result = fetch_video({"id": "real-1"}, tmp_path)
    assert hashlib.sha256(result.read_bytes()).digest() == hashlib.sha256(payload).digest()
    assert max(end - start + 1 for start, end in ranges) < archive_size
    assert not list(result.parent.glob("*.part"))


def test_stage_idle_overlay_is_server_owned_and_frozen():
    settings = profile({"history_summary_during_audio": True}, "incremental", 2)
    options = settings["duplex_session"]["model_custom_options"]
    assert options["history_summary_during_audio"] is True
    assert "history_summary_during_audio" not in options["history_limits"]
    assert "history_summary_during_audio" not in profile({}, "incremental", 2)["duplex_session"]["model_custom_options"]
    files = source_manifest()["files"]
    for path in ("plugin.py", "session/memory_runtime.py", "session/runner.py"):
        assert "vllm_omni/engine/duplex/" + path in files


@pytest.mark.parametrize("during_audio", [False, True])
def test_reliable_batch_screen_reaches_window_scan_before_precision_filter(tmp_path, monkeypatch, during_audio):
    from benchmarks.qwen3_omni.history_policy import experiment

    class ReachedWindowScanError(Exception):
        pass

    data = tmp_path / "data"
    data.mkdir()
    (data / "calibration.json").write_text('{"cases": []}')
    args = argparse.Namespace(data_root=data, output=tmp_path, summary_during_audio=during_audio)
    calls = []

    def run_once(_args, name, options, *positional, **keywords):
        calls.append(name)
        if name.startswith(("reliability-", "trigger-")):
            assert options.get("history_summary_during_audio", False) is during_audio
        if name.startswith("trigger-"):
            raise ReachedWindowScanError
        path = tmp_path / "runs" / name
        path.mkdir(parents=True)
        return path

    monkeypatch.setattr(experiment, "run_once", run_once)
    monkeypatch.setattr(experiment, "freeze_prefixes", lambda *args: {})
    monkeypatch.setattr(
        experiment,
        "compare",
        lambda *args: {
            "quality": {
                name: {"ratio": ratio}
                for name, ratio in (("current_visual", 1.0), ("visual_memory", 8 / 9), ("conversation_memory", 1.0))
            },
            "gates": {"reliability": True},
            "worst_performance_ratio": 1.1,
            "observation": {"completed_output_tokens": 10},
        },
    )
    with pytest.raises(ReachedWindowScanError):
        experiment.tune(args)
    assert len([name for name in calls if name.startswith("reliability-")]) == 2


def test_fixed_configuration_compares_common_prefix_before_full_c8_horizon(tmp_path, monkeypatch):
    from benchmarks.qwen3_omni.history_policy import experiment

    data = tmp_path / "data"
    data.mkdir()
    (data / "calibration.json").write_text('{"cases": []}')
    calls = []
    prefixes = {"case": {"question_ids": ["q"]}}

    def run_once(args, name, options, mode, manifest, concurrency, **kwargs):
        assert concurrency == 8
        calls.append((name, mode, kwargs.get("prefixes")))
        path = tmp_path / "runs" / name
        path.mkdir(parents=True)
        return path

    comparison = {
        "performance": {},
        "quality": {},
        "paired_turns": 1,
        "gates": {"reliability": False},
        "observation": {"truncated": 2},
    }
    monkeypatch.setattr(experiment, "run_once", run_once)
    monkeypatch.setattr(experiment, "freeze_prefixes", lambda *args: prefixes)

    def compare(manifest, baseline, candidate, frozen):
        assert frozen == prefixes
        assert baseline.name == "baseline-c8" and candidate.name == "fixed-incremental-c8"
        return comparison

    monkeypatch.setattr(experiment, "compare", compare)
    monkeypatch.setattr(experiment, "extended_replay", lambda *args: {"passed": False})
    args = argparse.Namespace(data_root=data, output=tmp_path, summary_token_limits=[4096], summary_during_audio=True)
    result = experiment.fixed(args)
    assert [name for name, _, _ in calls] == ["capacity-c8", "baseline-c8", "fixed-incremental-c8", "fixed-complete-c8"]
    assert calls[1][2] == calls[2][2] == tmp_path / "calibration-prefixes.json"
    assert calls[0][2] is calls[3][2] is None
    assert result["options"]["visual_summary_tokens"] == 4096
    assert result["options"]["visual_chunk_images"] == 100
    assert result["complete_horizon"]["passed"] is False
    assert (tmp_path / "FIXED_COMPARISON.zh.md").exists()
    args.summary_token_limits = [2048, 4096]
    with pytest.raises(ValueError, match="exactly one"):
        experiment.fixed(args)
    assert len(calls) == 4


def test_all_calibration_stages_including_full_replay_use_eight_concurrent_videos(tmp_path, monkeypatch):
    from benchmarks.qwen3_omni.history_policy import experiment

    data = tmp_path / "data"
    data.mkdir()
    (data / "calibration.json").write_text('{"cases": []}')
    calls = []

    def run_once(args, name, options, mode, manifest, concurrency, **kwargs):
        assert concurrency == 8, name
        if mode == "incremental":
            assert options["summary_tokens"] in (2048, 4096)
            assert options["summary_target_tokens"] == 768
            assert options["chunk_tokens"] == 3328
            assert options["visual_chunk_images"] == 100
        calls.append(name)
        path = tmp_path / "runs" / name
        path.mkdir(parents=True)
        return path

    monkeypatch.setattr(experiment, "run_once", run_once)
    monkeypatch.setattr(experiment, "freeze_prefixes", lambda *args: {})
    monkeypatch.setattr(
        experiment,
        "compare",
        lambda *args: {
            "quality": {name: {"ratio": 1.0} for name in ("current_visual", "visual_memory", "conversation_memory")},
            "gates": {"reliability": True},
            "worst_performance_ratio": 0.8,
            "observation": {"completed_output_tokens": 10},
        },
    )
    monkeypatch.setattr(experiment, "extended_replay", lambda *args: {"passed": True})
    args = argparse.Namespace(data_root=data, output=tmp_path, summary_during_audio=False)
    experiment.tune(args)
    assert len([name for name in calls if name.startswith("trigger-")]) == 12
    assert len([name for name in calls if name.startswith("retention-")]) == 4
    assert [name for name in calls if name.startswith("complete-replay-")] == ["complete-replay-00-c8"]
    assert calls[:2] == ["capacity-c8", "baseline-c8"]
    assert (tmp_path / "chosen-parameters.json").exists()


@pytest.mark.parametrize("repeat_count", [1, 2, 3])
def test_final_evaluation_bounds_every_run_and_score_to_eight_or_64_videos(tmp_path, monkeypatch, repeat_count):
    from benchmarks.qwen3_omni.history_policy import experiment

    data = tmp_path / "data"
    data.mkdir()
    cases = [{"id": f"held-out-{i}", "questions": [{"id": "q"}]} for i in range(64)]
    (data / "formal.json").write_text(json.dumps({"cases": cases}))
    selected = tmp_path / "realtime-cohort.json"
    selected.write_text(json.dumps({"cases": cases[:8]}))
    monkeypatch.setattr(experiment, "realtime_cohort", lambda args: selected)
    calls, scored = [], []

    def run_once(args, name, options, mode, manifest, concurrency, **kwargs):
        cohort = json.loads(manifest.read_text())["cases"]
        assert len(cohort) == (8 if concurrency == 1 else 64)
        assert cohort == (cases[:8] if concurrency == 1 else cases)
        calls.append((name, concurrency, mode))
        return tmp_path / "runs" / name

    def compare(manifest, baseline, candidate, prefixes):
        scored.append([case["id"] for case in manifest["cases"]])
        assert set(prefixes) == set(scored[-1])
        return {"paired_turns": len(manifest["cases"])}

    def pooled(manifest, pairs, prefixes):
        assert len(pairs) == repeat_count
        assert set(prefixes) == {case["id"] for case in manifest["cases"]}
        return {"videos": len(manifest["cases"])}

    monkeypatch.setattr(experiment, "run_once", run_once)
    monkeypatch.setattr(experiment, "freeze_prefixes", lambda m, *args: {c["id"]: {} for c in m["cases"]})
    monkeypatch.setattr(experiment, "compare", compare)
    monkeypatch.setattr(experiment, "pooled_quality", pooled)
    args = argparse.Namespace(data_root=data, output=tmp_path, final_repeats=repeat_count)
    results = experiment.formal(args, {"summary_tokens": 1024})
    assert [len(ids) for ids in scored] == [8] * repeat_count + [64] * repeat_count
    assert len(calls) == 2 + 4 * repeat_count  # Two capacity probes and paired measurements.
    for concurrency in (1, 8):
        measured_modes = [mode for name, c, mode in calls if c == concurrency and "-capacity-" not in name]
        expected_modes = [
            mode
            for repeat in range(repeat_count)
            for mode in (("full_history", "incremental") if repeat % 2 == 0 else ("incremental", "full_history"))
        ]
        assert measured_modes == expected_modes
    assert [run["cohort_videos"] for run in results] == [8] * repeat_count + [64] * repeat_count
    assert json.loads((tmp_path / "formal-pooled-quality.json").read_text()) == {
        "1": {"videos": 8},
        "8": {"videos": 64},
    }
    assert json.loads((tmp_path / "formal-c1-cohort.json").read_text())["cases"] == cases[:8]
    selected.write_text(json.dumps({"cases": list(reversed(cases[:8]))}))
    with pytest.raises(ValueError, match="Refusing to change"):
        experiment.formal_cohort(args, 1)


def test_evaluation_plan_cannot_silently_change_repeat_count(tmp_path):
    from benchmarks.qwen3_omni.history_policy.experiment import evaluation_plan

    assert evaluation_plan(argparse.Namespace(output=tmp_path))["final_repeats"] == 2
    with pytest.raises(ValueError, match="workload changed"):
        evaluation_plan(argparse.Namespace(output=tmp_path, final_repeats=3))


def test_spoken_acceptance_defaults_to_two_pairs_with_alternating_policy_order(tmp_path, monkeypatch):
    from benchmarks.qwen3_omni.history_policy import experiment

    data = tmp_path / "data"
    (data / "speech").mkdir(parents=True)
    (data / "speech/manifest.json").write_text('{"questions": {}}')
    manifest = tmp_path / "realtime-cohort.json"
    manifest.write_text(json.dumps({"cases": [{"id": f"held-out-{i}"} for i in range(8)]}))
    monkeypatch.setattr(experiment, "realtime_cohort", lambda args: manifest)
    calls = []

    def run_once(args, name, options, mode, manifest, concurrency, **kwargs):
        assert kwargs["clock"] == "realtime" and kwargs["modality"] == "speech"
        assert len(kwargs["videos"]) == concurrency
        calls.append((concurrency, mode))
        directory = tmp_path / "runs" / name
        directory.mkdir(parents=True)
        (directory / "cohort.json").write_text('{"sessions": []}')
        return directory

    monkeypatch.setattr(experiment, "run_once", run_once)
    monkeypatch.setattr(experiment, "compare", lambda *args: {})
    monkeypatch.setattr(experiment, "observations", lambda *args: {})
    results = experiment.realtime(argparse.Namespace(data_root=data, output=tmp_path), {"summary_tokens": 1024})
    assert [(row["concurrency"], row["repeat"]) for row in results] == [(1, 0), (1, 1), (8, 0), (8, 1)]
    assert calls == [
        (c, mode) for c in (1, 8) for mode in ("full_history", "incremental", "incremental", "full_history")
    ]


def test_bounded_pipeline_preview_has_no_serial_tuning_or_128_video_extension(tmp_path, monkeypatch):
    from benchmarks.qwen3_omni.history_policy import pipeline

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sys, "argv", ["pipeline", "--data-root", str(tmp_path / "data"), "--output", str(tmp_path)])
    pipeline.main()
    plan = json.loads((tmp_path / "pipeline-plan.json").read_text())
    assert plan["tuning_concurrency"] == 8
    assert plan["formal_video_counts"] == {"1": 8, "8": 64}
    assert plan["formal_repeats"] == 2
    assert plan["summary_token_limits"] == [2048, 4096]
    assert plan["summary_target_tokens"] == 768
    assert plan["live_ten_minute_sessions"] == 18
    assert plan["automatic_extension"] is False
    assert "formal128_if_uncertain" not in plan["phases"]


def test_single_pair_report_keeps_video_counts_and_does_not_invent_variance(tmp_path):
    from benchmarks.qwen3_omni.history_policy.experiment import evaluation_plan

    evaluation_plan(argparse.Namespace(output=tmp_path, final_repeats=1))
    observation = dict.fromkeys(
        (
            "prepared",
            "submitted",
            "completed",
            "accepted",
            "rejected",
            "completed_output_tokens",
            "cancelled_or_incomplete",
            "foreground_prompts_using_memory",
        ),
        0,
    )
    formal = [
        {
            "concurrency": c,
            "repeat": 0,
            "cohort_videos": n,
            "performance": {"ttft_ms_p50": {"baseline": 2.0, "candidate": 1.0}},
            "gates": {"reliability": True},
            "observation": observation,
        }
        for c, n in ((1, 8), (8, 64))
    ]
    (tmp_path / "formal-results.json").write_text(json.dumps(formal))
    report = generate(tmp_path)
    assert report["gates"]["final_cohort_sizes"]
    assert report["gates"]["performance"]
    assert not report["passed"]  # Missing quality and live evidence must still fail.
    assert "单次实测值" in (tmp_path / "REPORT.zh.md").read_text()
    formal[0]["cohort_videos"] = 64
    (tmp_path / "formal-results.json").write_text(json.dumps(formal))
    report = generate(tmp_path)
    assert not report["gates"]["final_cohort_sizes"]
    assert not report["gates"]["performance"]


def test_live_spoken_cohort_excludes_entire_dense_video_without_reordering(tmp_path):
    from benchmarks.qwen3_omni.history_policy.experiment import realtime_cohort

    def case(identity, subset, ability, times=(10, 190, 370, 550)):
        return {
            "id": identity,
            "subset": subset,
            "duration_s": 600,
            "questions": [{"id": str(i), "time_s": t, "ability": ability} for i, t in enumerate(times)],
        }

    good = [case("sqa-17", "sqa", "episodic memory"), case("sqa-18", "sqa", "episodic memory")]
    good += [
        case(f"real-{i:02d}", "real", "working memory" if i % 2 == 0 else "episodic memory") for i in range(10, 16)
    ]
    dense = case("real-00", "real", "working memory", times=(10, 13, 370, 550))
    (tmp_path / "formal.json").write_text(json.dumps({"cases": [dense, *good]}))
    args = argparse.Namespace(data_root=tmp_path, output=tmp_path)
    selected = json.loads(realtime_cohort(args).read_text())["cases"]
    assert {c["id"] for c in selected} == {c["id"] for c in good}
    assert all(c in good for c in selected)


@pytest.mark.parametrize("times,overlap", [((15, 18), True), ((1, 40), False)])
def test_verified_speech_checks_input_intervals_and_allows_preroll(tmp_path, times, overlap):
    questions = [
        {"id": str(i), "time_s": t, "question": "Which color is visible now?", "options": ["red", "blue"]}
        for i, t in enumerate(times)
    ]
    records = {}
    for q in questions:
        identity = str(q["id"])
        path = tmp_path / (identity + ".wav")
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\0\0" * 16000 * 11)
        records["v/" + identity] = {
            "verified": True,
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "transcript": question_text(q),
            "asr_text": question_text(q),
        }
    (tmp_path / "manifest.json").write_text(json.dumps({"questions": records}))
    manifest = {"cases": [{"id": "v", "questions": questions}]}
    if overlap:
        with pytest.raises(ValueError, match="overlap"):
            verified_recordings(manifest, tmp_path)
    else:
        assert verified_recordings(manifest, tmp_path)


@pytest.mark.parametrize("during_audio", [False, True])
def test_pipeline_verifies_spoken_input_before_tuning_and_forwards_scheduler(tmp_path, monkeypatch, during_audio):
    from benchmarks.qwen3_omni.history_policy import pipeline

    class ReachedCalibrationError(Exception):
        pass

    data = tmp_path / "data"
    (data / "speech").mkdir(parents=True)
    (data / "speech/manifest.json").write_text('{"questions": {}}')
    output = tmp_path / "output"
    live = tmp_path / "live.json"
    live.write_text('{"cases": []}')
    ready = False
    phases = []

    def scheduled(command, *, cwd, check):
        nonlocal ready
        assert cwd == pipeline.CHECKOUT
        if command[0] == "gpu":
            assert command[command.index("--booking-protection-window") + 1] == command[command.index("--timeout") + 1]
        phase = command[command.index("--phase") + 1]
        phases.append(phase)
        counts = [command[i + 1] for i, value in enumerate(command) if value == "--gpus"]
        assert counts == (["1", "1"] if phase == "speech" else ["2"])
        if phase != "speech":
            assert "--schedule-runs" in command
        if phase == "speech":
            ready = True
        if phase == "tune":
            assert "speech" in phases
            assert ("--summary-during-audio" in command) is during_audio
            raise ReachedCalibrationError
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(pipeline, "verified_cohort", lambda *args: None)
    monkeypatch.setattr(pipeline, "realtime_cohort", lambda args: live)
    monkeypatch.setattr(pipeline, "verified_recordings", lambda *args: ready)
    monkeypatch.setattr(pipeline.subprocess, "run", scheduled)
    arguments = ["pipeline", "--data-root", str(data), "--output", str(output), "--execute"]
    if during_audio:
        arguments += ["--summary-during-audio"]
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(ReachedCalibrationError):
        pipeline.main()
    assert phases == ["speech", "pilot", "tune"]


def test_realclock_processing_rate_excludes_video_wait_merges_concurrency_and_counts_failures():
    rows = [
        {"event": "turn", "started": 100, "ended": 110},
        {"event": "turn", "started": 105, "ended": 115},
        {"event": "failure", "started": 500, "ended": 505},
    ]
    assert processing_throughput(rows) == {"active_answer_wall_s": 20.0, "completed_turns": 2, "qps": 0.1}


def test_realclock_warmup_stops_after_selected_question_without_fast_forwarding():
    from benchmarks.qwen3_omni.history_policy.runner import conversation_window

    case = {
        "id": "v",
        "horizon_s": 600,
        "questions": [{"id": "q1", "time_s": 27}, {"id": "q2", "time_s": 503}],
        "frames": [{"time_s": t} for t in (0, 26, 27.02, 502)],
    }
    horizon, questions, frames = conversation_window(
        case, argparse.Namespace(horizon=600, prefixes=None, max_questions=1)
    )
    assert horizon == pytest.approx(27.000001)
    assert [q["id"] for q in questions] == ["q1"]
    assert [f["time_s"] for f in frames] == [0, 26]


def test_serial_realclock_eight_video_client_has_more_than_eighty_minute_timeout(tmp_path, monkeypatch):
    from benchmarks.qwen3_omni.history_policy import experiment

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cases": [{"id": str(i)} for i in range(8)]}))
    commands = []

    def executed(command, **kwargs):
        commands.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(experiment.subprocess, "run", executed)
    args = argparse.Namespace(data_root=tmp_path, port=1234)
    experiment.client(args, manifest, tmp_path / "measured", 1)
    command, kwargs = commands[0]
    assert command[command.index("--clock") + 1] == "realtime"
    assert kwargs["timeout"] > 8 * 600


def test_cached_fast_replay_cannot_be_reused_for_realclock(tmp_path):
    from benchmarks.qwen3_omni.history_policy.experiment import run_once

    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    directory = tmp_path / "runs/old"
    directory.mkdir(parents=True)
    (directory / "cohort.json").write_text("{}")
    (directory / "source.json").write_text(json.dumps(source_manifest()))
    (directory / "deploy.yaml").write_text(yaml.safe_dump(profile({}, "full_history", 2)))
    (directory / "client-settings.json").write_text(json.dumps({"clock": "replay", "modality": "text"}))
    with pytest.raises(ValueError, match="Delivery clock"):
        run_once(argparse.Namespace(output=tmp_path, gpus=2), "old", {}, "full_history", manifest, 1)


@pytest.mark.parametrize("change", [None, "model", "concurrency", "max_questions", "prefixes"])
def test_cached_run_checks_model_and_complete_workload_identity(tmp_path, change):
    from benchmarks.qwen3_omni.history_policy.data import digest
    from benchmarks.qwen3_omni.history_policy.experiment import run_once

    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    prefix = tmp_path / "prefixes.json"
    prefix.write_text("{}")
    directory = tmp_path / "runs/cached"
    directory.mkdir(parents=True)
    (directory / "cohort.json").write_text("{}")
    (directory / "source.json").write_text(json.dumps(source_manifest()))
    (directory / "deploy.yaml").write_text(yaml.safe_dump(profile({}, "full_history", 2)))
    (directory / "launch.json").write_text(json.dumps({"model": "weights-a"}))
    (directory / "client-settings.json").write_text(
        json.dumps(
            {
                "clock": "realtime",
                "modality": "text",
                "videos": "",
                "manifest_sha256": digest(manifest),
                "concurrency": 8,
                "max_questions": 0,
                "prefixes_sha256": digest(prefix) if change == "prefixes" else None,
            }
        )
    )
    args = argparse.Namespace(output=tmp_path, gpus=2, model="weights-b" if change == "model" else "weights-a")
    options = {"max_questions": 1} if change == "max_questions" else {}
    if change is None:
        assert run_once(args, "cached", {}, "full_history", manifest, 8) == directory
    else:
        with pytest.raises(ValueError):
            run_once(args, "cached", {}, "full_history", manifest, 1 if change == "concurrency" else 8, **options)


def test_changed_controller_model_does_not_overwrite_measured_environment(tmp_path, monkeypatch):
    from benchmarks.qwen3_omni.history_policy import experiment

    data = tmp_path / "data"
    data.mkdir()
    environment = tmp_path / "environment.json"
    original = {"model": "weights-a", "gpus": 2}
    environment.write_text(json.dumps(original))
    monkeypatch.setattr(experiment, "run_once", lambda *args, **kwargs: pytest.fail("Unexpected model startup"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment",
            "--data-root",
            str(data),
            "--output",
            str(tmp_path),
            "--model",
            "weights-b",
            "--phase",
            "smoke",
            "--execute",
        ],
    )
    with pytest.raises(ValueError, match="model"):
        experiment.main()
    assert json.loads(environment.read_text()) == original


def test_speech_preparation_and_omni_measurement_freeze_separate_environments(tmp_path, monkeypatch):
    from benchmarks.qwen3_omni.history_policy import experiment

    data = tmp_path / "data"
    data.mkdir()
    measured = tmp_path / "measured"
    measured.mkdir()
    (measured / "cohort.json").write_text('{"passed": true}')
    monkeypatch.setattr(experiment, "prepare_speech", lambda args: None)
    monkeypatch.setattr(experiment, "run_once", lambda *args, **kwargs: measured)
    for phase, gpus in (("speech", 1), ("smoke", 2)):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "experiment",
                "--data-root",
                str(data),
                "--output",
                str(tmp_path),
                "--model",
                "weights",
                "--phase",
                phase,
                "--gpus",
                str(gpus),
                "--execute",
            ],
        )
        experiment.main()
    assert json.loads((tmp_path / "speech-environment.json").read_text())["gpus"] == 1
    assert json.loads((tmp_path / "environment.json").read_text())["gpus"] == 2


def test_engine_expanded_input_tokens_are_joined_to_own_question_interval(tmp_path):
    (tmp_path / "results.jsonl").write_text(
        json.dumps(
            {"event": "turn", "video_id": "v", "question_id": "q", "session_id": "s", "started": 10, "ended": 20}
        )
        + "\n"
    )
    events = [
        {"event": "foreground_input", "session_id": "other", "mono": 11, "input_tokens": 999},
        {"event": "foreground_input", "session_id": "s", "mono": 12, "input_tokens": 12345},
        {"event": "foreground_input", "session_id": "s", "mono": 21, "input_tokens": 54321},
    ]
    (tmp_path / "observe-1.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    assert input_token_counts(tmp_path) == {("v", "q"): 12345}


def test_long_realclock_cohort_is_split_without_losing_raw_sessions(tmp_path, monkeypatch):
    from benchmarks.qwen3_omni.history_policy import execution, experiment

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cases": [{"id": str(i)} for i in range(9)]}))
    selected = []

    def part(args, name, options, mode, manifest, concurrency, **kwargs):
        videos = kwargs["videos"]
        selected.append(videos)
        directory = tmp_path / "runs" / name
        directory.mkdir(parents=True)
        for file in ("source.json", "client-settings.json"):
            (directory / file).write_text("{}")
        (directory / "deploy.yaml").write_text("{}")
        (directory / "launch.json").write_text(json.dumps({"model": "weights"}))
        (directory / "results.jsonl").write_text("".join(json.dumps({"video_id": v}) + "\n" for v in videos))
        (directory / "cohort.json").write_text(
            json.dumps(
                {
                    "wall_s": len(videos) * 601,
                    "service_wall_s": len(videos) * 600,
                    "completed_turns": len(videos),
                    "videos": len(videos),
                    "sessions": [{"video_id": v} for v in videos],
                    "passed": True,
                }
            )
        )
        return directory

    monkeypatch.setattr(experiment, "run_once", part)
    directory = execution.scheduled_run(
        argparse.Namespace(output=tmp_path), "formal-c1", {}, "incremental", manifest, 1, clock="realtime"
    )
    cohort = json.loads((directory / "cohort.json").read_text())
    assert list(map(len, selected)) == [8, 1]
    assert (
        cohort["videos"] == len(cohort["sessions"]) == len((directory / "results.jsonl").read_text().splitlines()) == 9
    )
    assert len(cohort["parts"]) == 2


def test_observer_captures_baseline_engine_input_once_and_preserves_output_handler(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    from benchmarks.qwen3_omni.history_policy.experiment import CHECKOUT

    monkeypatch.setenv("QWEN_HISTORY_OBSERVATION_DIR", str(tmp_path))
    path = CHECKOUT / "benchmarks/qwen3_omni/history_policy/observation/history_observer.py"
    spec = importlib.util.spec_from_file_location("test_history_observer_realclock", Path(path))
    assert spec is not None and spec.loader is not None
    observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observer)
    captured, forwarded = [], []
    monkeypatch.setattr(observer, "emit", lambda event, **values: captured.append((event, values)))

    class Runner:
        session = SimpleNamespace(session_id="s")

        def on_stage_output(self, stage_id, output, metrics, **kwargs):
            forwarded.append(kwargs["request_id"])
            return True

    try:
        observer.install("vllm_omni.engine.duplex.session.runner", SimpleNamespace(DuplexSessionRunner=Runner))
        runner = Runner()
        for request in ("normal", "normal", "auxiliary-private"):
            assert runner.on_stage_output(
                0,
                SimpleNamespace(prompt_token_ids=[1] * 512),
                None,
                request_id=request,
                context=SimpleNamespace(segment_finished=True),
            )
        entries = [v for event, v in captured if event == "foreground_input"]
        assert entries == [{"session_id": "s", "request_id": "normal", "input_tokens": 512}]
        assert forwarded == ["normal", "normal", "auxiliary-private"]
    finally:
        observer.close()


def test_aggregate_resource_peak_excludes_other_parts_startup_and_warmup(tmp_path):
    from benchmarks.qwen3_omni.history_policy.report import resources

    parts = []
    for index in range(2):
        part = tmp_path / f"part{index}"
        part.mkdir()
        start = index * 100 + 10
        (part / "cohort.json").write_text(json.dumps({"sessions": [{"started": start, "ended": start + 1}]}))
        samples = [
            {"mono": start - 1, "rss_sum_bytes": 100 * 1024**3, "gpus": [], "query_exit": 1},
            {"mono": start + 0.5, "rss_sum_bytes": 1024**3, "gpus": [], "query_exit": 1},
        ]
        (part / "resources.jsonl").write_text("".join(json.dumps(r) + "\n" for r in samples))
        parts.append(str(part))
    parent = tmp_path / "aggregate"
    parent.mkdir()
    (parent / "cohort.json").write_text(json.dumps({"parts": parts, "sessions": [{"started": 10, "ended": 111}]}))
    assert resources(parent)["peak_rss_sum_gib"] == 1
