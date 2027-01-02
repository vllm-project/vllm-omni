# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary timed-replay rerun for the #12225 SP4 arms (candidate PR #12358).

``install_timing(source)`` copies this file to ``source`` and patches *that*
checkout's ``tests/e2e/accuracy/lingbot_world/runner.py`` so that, right after a
case produced a passing (traced) correctness document and while the server is
still alive, one additional ``bench_serve`` runs on the same case into
``<case>/timing``.

The timing rerun is only meaningful on an SP4 arm whose ``lingbot_trace`` module
was armed with ``LB_TIMED=1``: the first full session is the traced one owned by
the correctness measurement, and the rerun's three measured 40-chunk sessions
replay that session's pinned noise from the in-process cache. The rerun is
therefore expected to reproduce the traced rollout bit for bit, which is what
the video digest comparison below checks.

Environment (all required when the dashboard document is written)
----------------------------------------------------------------
``LB_BUILD_BRANCH``  branch the candidate image was built from.
``LB_PR``            candidate pull request number.
``LB_BUILD_NUMBER``  CI build number that produced the candidate image.
``LB_BUILD_SHA``     candidate commit the image was built from.
``LB_PIPELINE``      CI pipeline slug.
``BUILDKITE_COMMIT`` pinned benchmark/harness source revision (40 hex chars).

Usage: ``python timed.py /path/to/isolated/checkout``

Written against vllm-omni #12116 (7177262ad) and candidate b3c3b05f0 (#12358).
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

MODULE = "lingbot_timed.py"
MARKER = "# --- temporary #12225 timing rerun (lingbot_timed), do not commit ---"
RUNNER = Path("tests/e2e/accuracy/lingbot_world/runner.py")

# One measured timing rerun: three measured rollouts behind one session warmup.
TIMED_PROMPTS = 3
TIMED_WARMUPS = 1
TIMED_CONCURRENCY = 1
TIMED_DIRNAME = "timing"
VIDEO_NAME = "rollout.mp4"
RESULT_NAME = "serve-result.json"

# Arm label per output directory token. 'post' is the stock (unpatched) arm.
# The 'pad' directory keeps its name, but exports as 'pad_offset': its shard is
# held at its own normalized row offset, not moved to the front of the GEMM, so
# the label must not collide with the earlier tail-padded 'pad' results.
ARMS = {"post": "stock", "gather": "gather", "pad": "pad_offset"}

PROVENANCE_ENV = {
    "branch": "LB_BUILD_BRANCH",
    "pull_request": "LB_PR",
    "build_number": "LB_BUILD_NUMBER",
    "build_sha": "LB_BUILD_SHA",
    "pipeline": "LB_PIPELINE",
}

# The traced correctness document is written, and its ``passed`` gate applied,
# inside the live-server loop; the rerun hangs off exactly that point.
ANCHOR = """                    write_json(destination / "benchmark.json", document)
                    if not document["passed"]:
                        raise RegressionError(f"Incomplete realtime-video measurement: {document['errors']}")
"""

HOOK = (
    ANCHOR
    + """                    try:
                        lingbot_timed.run_timing(
                            sys.modules[__name__],
                            server,
                            settings,
                            {**case, "path": images[case["image"]]},
                            destination,
                        )
                    except Exception as timing_error:
                        print(f"Timing failed: {timing_error}", flush=True)
                        write_json(destination / "timing-status.json", {"passed": False, "error": str(timing_error)})
                    else:
                        write_json(destination / "timing-status.json", {"passed": True})
"""
)


def _alias(depth: int) -> str:
    """Module-local ``lingbot_timed`` alias appended to the patched runner.

    Resolved at call time, so appending it below the call site is fine. The
    fallback imports the copy at the checkout root by path when the root is not
    on ``sys.path``; ``depth`` is the module's directory depth below the root.
    """
    return f'''

{MARKER}
try:
    import lingbot_timed  # noqa: E402
except ImportError:  # pragma: no cover - checkout root not on sys.path
    import importlib.util as _lb_importlib  # noqa: E402
    import sys as _lb_sys  # noqa: E402
    from pathlib import Path as _LbPath  # noqa: E402

    _lb_spec = _lb_importlib.spec_from_file_location(
        "lingbot_timed", _LbPath(__file__).resolve().parents[{depth}] / "{MODULE}"
    )
    assert _lb_spec is not None and _lb_spec.loader is not None
    lingbot_timed = _lb_importlib.module_from_spec(_lb_spec)
    _lb_sys.modules["lingbot_timed"] = lingbot_timed
    _lb_spec.loader.exec_module(lingbot_timed)
'''


def install_timing(source: Path) -> None:
    """Patch the isolated checkout at ``source`` in place (SP4 arms only)."""
    source = Path(source).resolve()
    module = Path(__file__).resolve()
    if not module.is_file():  # pragma: no cover - defensive
        raise RuntimeError(f"cannot locate this script (looked at {module})")
    path = source / RUNNER
    if not path.is_file():
        raise RuntimeError(f"{path} does not exist; this is not an accuracy checkout")
    text = path.read_text()
    if MARKER in text:
        raise RuntimeError(f"{path} is already instrumented; start from a clean checkout")
    count = text.count(ANCHOR)
    if count != 1:
        raise RuntimeError(f"{path}: anchor occurs {count} times, expected exactly 1:\n{ANCHOR}")
    if "import sys" not in text:
        raise RuntimeError(f"{path}: the hook needs the runner's own ``sys`` import")
    patched = text.replace(ANCHOR, HOOK) + _alias(len(RUNNER.parent.parts))
    shutil.copyfile(module, source / MODULE)
    path.write_text(patched)
    print(f"instrumented {path} and copied {MODULE} to {source}")


# ── runtime ──────────────────────────────────────────────────────────────


def _fail(message: str) -> None:
    from vllm_omni.benchmarks.realtime_video.metrics import RegressionError

    raise RegressionError(f"lingbot_timed: {message}")


def _env(name: str) -> str | None:
    import os

    defaults = {
        "LB_BUILD_BRANCH": "codex/lingbot-12225-ci",
        "LB_PR": "12358",
        "LB_PIPELINE": "vllm-omni-npu-ci",
    }
    return os.environ.get(name) or defaults.get(name)


def _benchmark_revision() -> str:
    """Pinned benchmark/harness source revision; never invented."""
    import os

    revision = os.environ.get("BUILDKITE_COMMIT", "")
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        _fail("BUILDKITE_COMMIT must be the full pinned benchmark source revision")
    return revision


def arm_name(output: Path) -> str:
    """Arm label inferred from the measurement output directory name."""
    tokens = set(re.split(r"[^a-z0-9]+", Path(output).name.lower()))
    found = sorted({ARMS[token] for token in ARMS if token in tokens})
    if len(found) != 1:
        _fail(f"cannot infer a single arm from output directory {Path(output).name!r} (found {found})")
    return found[0]


def _sequence_parallel(settings: dict[str, Any]) -> str:
    value = settings.get("sequence_parallel_size")
    if value:
        return str(value)
    match = re.search(r"sp(\d+)", str(settings.get("lingbot_profile", "")))
    if not match:
        _fail("the profile states no sequence-parallel size")
        raise AssertionError  # pragma: no cover - _fail always raises
    return match.group(1)


def _date(result: dict[str, Any]) -> str:
    """Run date of the timed measurement, taken from the measurement itself."""
    value = result.get("date")
    if isinstance(value, str) and re.fullmatch(r"\d{8}-\d{6}", value):
        return value
    stamp = result.get("realtime_video", {}).get("timestamp")
    if isinstance(stamp, str):
        try:
            return datetime.fromisoformat(stamp).strftime("%Y%m%d-%H%M%S")
        except ValueError:
            pass
    _fail("the timed result carries no usable run date")
    raise AssertionError  # pragma: no cover - _fail always raises


def dashboard_filename(
    *,
    test_name: str,
    hardware: str,
    name: str,
    endpoint_type: str,
    max_concurrency: int,
    num_prompts: int,
    date: str,
) -> str:
    """Dashboard result filename; input/output lengths do not apply to video."""
    return (
        f"result_{test_name}_{hardware}_{name}_{endpoint_type}_{max_concurrency}_{num_prompts}_inna_outna_{date}.json"
    )


def _metadata(server: Any, settings: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Recipe metadata the dashboard expects, mirroring the standard CI runs."""
    return {
        "endpoint_type": "realtime-video",
        "backend": "realtime-video",
        "model_id": str(server.model),
        "tokenizer_id": None,
        "request_rate": "inf",
        "burstiness": 1.0,
        "recipe": str(case["id"]),
        "model_revision": str(settings["model_revision"]),
        "deploy_config": str(settings["deploy_config"]),
        "workload_image": str(case["image"]),
        "workload_seed": str(case["seed"]),
        "workload_geometry": f"{settings['width']}x{settings['height']}",
        "measured_chunks": str(settings["num_chunks"]),
        "session_warmup_chunks": str(settings["warmup_num_chunks"]),
        "attention_warmup_chunks": str(settings["warmup_chunks"]),
        "sequence_parallel_size": _sequence_parallel(settings),
    }


def _verdict(runner: Any, document: dict[str, Any] | None, timing: Path, destination: Path) -> dict[str, Any]:
    """Measured-population and bit-exactness checks; collected, never raised."""
    problems: list[str] = []
    if document is None:
        problems.append("the timed benchmark produced no document")
    else:
        sessions = document.get("sessions") or []
        warmups = document.get("warmups") or []
        measured = [s for s in sessions if s.get("measured") and s.get("success")]
        if len(sessions) != TIMED_PROMPTS or len(measured) != TIMED_PROMPTS:
            problems.append(f"{len(measured)}/{len(sessions)} successful measured rollouts, expected {TIMED_PROMPTS}")
        if document.get("completed") != TIMED_PROMPTS or document.get("failed"):
            problems.append(f"completed={document.get('completed')} failed={document.get('failed')}")
        if len(warmups) != TIMED_WARMUPS or document.get("failed_warmups"):
            problems.append(f"{len(warmups)} warmups, {document.get('failed_warmups')} failed, expected 1 clean warmup")
        if not document.get("passed"):
            problems.append(f"timed measurement did not pass: {document.get('errors')}")
        if not all(len(w.get("chunks", [])) == 8 for w in warmups):
            problems.append("unexpected warmup length")
        for session in measured:
            m = session["metrics"]
            if (m["chunks_received"], m["total_frames"], m["interval_steady"]["count"]) != (40, 477, 33):
                problems.append("incomplete session")
    digests: dict[str, str | None] = {}
    for label, path in (("timed", timing / VIDEO_NAME), ("correctness", destination / VIDEO_NAME)):
        digests[label] = runner.sha256(path) if path.is_file() else None
        if digests[label] is None:
            problems.append(f"missing {label} video {path.name}")
    if digests["timed"] is not None and digests["timed"] != digests["correctness"]:
        problems.append("the last timed video differs from the traced correctness video")
    return {"problems": problems, "video_sha256": digests}


def export_dashboard_result(
    runner: Any,
    server: Any,
    settings: dict[str, Any],
    case: dict[str, Any],
    timing: Path,
    *,
    verdict: dict[str, Any],
) -> Path | None:
    """Write the real timed measurement as an explicitly experimental result.

    Returns the written path, or ``None`` when the benchmark left no result
    JSON behind. No baseline is recorded: this run is a reference measurement
    of a pinned-noise replay, not a validated reference for later revisions.
    """
    source = timing / RESULT_NAME
    if not source.is_file():
        return None
    result = runner.read_json(source)
    arm = arm_name(Path(settings["output"]))
    name = f"boardwalk42_832x480_chunks40_{arm}"
    test_name = f"test_lingbot_world_realtime_{settings['platform']}"
    devices = runner.read_json(Path(settings["output"]) / "generation.json")["hardware"]["devices"]
    names = [device["name"] for device in devices]
    hardware = "910B" if names and all("910B" in dev for dev in names) else str(settings["hardware"])
    date = _date(result)
    provenance = {key: _env(variable) for key, variable in PROVENANCE_ENV.items()}
    document: dict[str, Any] = {
        **_metadata(server, settings, case),
        **result,
        "date": date,
        "num_prompts": TIMED_PROMPTS,
        "max_concurrency": TIMED_CONCURRENCY,
        "label": "experimental",
        "Hardware": hardware,
        "device_names": names,
        "branch": provenance["branch"],
        "test_name": test_name,
        "name": name,
        "experiment": {
            "status": "experimental",
            "kind": "timed pinned-noise replay rerun",
            "issue": "#12225",
            "arm": arm,
            "case": str(case["id"]),
            "noise": "cached replay of the traced first session (LB_TIMED=1)",
            "sessions": TIMED_PROMPTS,
            "warmup_sessions": TIMED_WARMUPS,
            "max_concurrency": TIMED_CONCURRENCY,
            "baseline": "none; an experimental rerun is not a validated baseline",
            "benchmark_source_revision": _benchmark_revision(),
            "candidate_pull_request": provenance["pull_request"],
            "candidate_branch": provenance["branch"],
            "candidate_build_sha": provenance["build_sha"],
            "build_number": provenance["build_number"],
            "pipeline": provenance["pipeline"],
            "passed": not verdict["problems"],
            "problems": verdict["problems"],
            "video_sha256": verdict["video_sha256"],
        },
    }
    path = timing / dashboard_filename(
        test_name=test_name,
        hardware=hardware,
        name=name,
        endpoint_type=str(document["endpoint_type"]),
        max_concurrency=TIMED_CONCURRENCY,
        num_prompts=TIMED_PROMPTS,
        date=date,
    )
    runner.write_json(path, document)
    return path


def run_timing(runner: Any, server: Any, settings: dict[str, Any], case: dict[str, Any], destination: Path) -> None:
    """One extra measured rerun of ``case`` against the live server.

    ``runner`` is the patched runner module itself, so the rerun reuses that
    module's own argument builder, revision attestation and JSON helpers.
    Raises only after every artifact that exists has been written.
    """
    from vllm_omni.benchmarks.serve import main as bench_serve

    timing = Path(destination) / TIMED_DIRNAME
    timing.mkdir(parents=True)
    args = runner.benchmark_args(server, settings, case, timing)
    args.num_prompts = TIMED_PROMPTS
    args.max_concurrency = TIMED_CONCURRENCY
    args.num_warmups = TIMED_WARMUPS
    document: dict[str, Any] | None = None
    failure: BaseException | None = None
    try:
        result = bench_serve(args)
        document = result["realtime_video"]
        runner.record_benchmark_revisions(document)
        runner.write_json(timing / "benchmark.json", document)
    except Exception as error:  # keep every partial artifact for diagnosis
        failure = error
    verdict = _verdict(runner, document, timing, Path(destination))
    exported = export_dashboard_result(runner, server, settings, case, timing, verdict=verdict)
    print(f"Timed rerun: exported {exported}; problems={verdict['problems']}")
    if failure is not None:
        raise failure
    if verdict["problems"]:
        _fail(f"timed rerun: {verdict['problems']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install the temporary #12225 timed replay rerun.")
    parser.add_argument("source", type=Path, help="checkout root of the isolated SP4 copy")
    args = parser.parse_args(argv)
    install_timing(args.source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
