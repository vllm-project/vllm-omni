# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run isolated, resumable history-policy comparisons inside ``gpu run``."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil
import yaml

from benchmarks.qwen3_omni.history_policy.analysis import (
    compare,
    extended_replay,
    freeze_prefixes,
    observations,
    pooled_quality,
    visual_batch_sizes,
)
from benchmarks.qwen3_omni.history_policy.data import MANIFEST_VERSION, digest, write_json

CHECKOUT = Path(__file__).resolve().parents[3]
MODEL = "/data/models/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/snapshots/26291f793822fb6be9555850f06dfe95f2d7e695"
DEFAULT = {
    "recent_tokens": 7680,
    "chunk_tokens": 3328,
    "summary_tokens": 512,
    "visual_chunk_images": 100,
    "visual_summary_tokens": 4096,
    "visual_summary_repetition_penalty": 1.05,
    "visual_mid_group": 3,
    "visual_max_long": 15,
}


def source_manifest() -> dict:
    paths = sorted(Path(__file__).parent.rglob("*.py"))
    paths += [
        CHECKOUT / "vllm_omni/engine/duplex/plugin.py",
        CHECKOUT / "vllm_omni/engine/duplex/session/memory_runtime.py",
        CHECKOUT / "vllm_omni/engine/duplex/session/runner.py",
        CHECKOUT / "vllm_omni/model_executor/models/qwen3_omni/duplex/plugin.py",
        CHECKOUT / "vllm_omni/model_executor/models/qwen3_omni/duplex/history_policy.py",
        CHECKOUT / "vllm_omni/model_executor/models/qwen3_omni/duplex/history_runtime.py",
    ]
    files = {str(path.relative_to(CHECKOUT)): digest(path) for path in paths}
    return {
        "base_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CHECKOUT, text=True).strip(),
        "files": files,
        "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
    }


def source_patch() -> bytes:
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=CHECKOUT)
    untracked = subprocess.check_output(
        [
            "git",
            "ls-files",
            "--others",
            "--exclude-standard",
            "--",
            "benchmarks/qwen3_omni/history_policy",
            "tests/benchmarks/test_qwen_history_experiment.py",
            "tests/model_executor/models/qwen3_omni/test_history_camera_progress.py",
            "tests/engine/duplex/test_auxiliary_stage_idle.py",
        ],
        cwd=CHECKOUT,
        text=True,
    )
    for path in untracked.splitlines():
        result = subprocess.run(
            ["git", "diff", "--binary", "--no-index", "--", "/dev/null", path], cwd=CHECKOUT, capture_output=True
        )
        if result.returncode not in (0, 1):
            raise RuntimeError("Could not archive an experiment source file")
        patch += result.stdout
    return patch


def profile(options: dict, mode: str, gpus: int) -> dict:
    options = dict(options)
    summary_during_audio = options.pop("history_summary_during_audio", False)
    custom_options = {"history_summary_during_audio": summary_during_audio} if summary_during_audio else {}
    limits = {
        **DEFAULT,
        **options,
        "max_context_tokens": 65536,
        "max_session_images": 640,
        "max_session_image_bytes": 128 * 1024**2,
        "max_visual_items": 640,
        "max_visual_bytes": 128 * 1024**2,
        "max_visual_pixel_bytes": 512 * 1024**2,
        "max_audio_items": 64,
        "max_audio_bytes": 64 * 1024**2,
    }
    return {
        "base_config": str(CHECKOUT / "vllm_omni/deploy/qwen3_omni_duplex_mrv2.yaml"),
        "duplex_session": {
            "max_sessions": 8,
            "collect_stats": True,
            "model_custom_options": {"history_policy": mode, "history_limits": limits, **custom_options},
        },
        "stages": [
            {
                "stage_id": 0,
                "devices": "0",
                "max_model_len": 65536,
                "max_num_seqs": 16,
                "gpu_memory_utilization": 0.85 if gpus == 2 else 0.62,
                "skip_mm_profiling": True,
                "limit_mm_per_prompt": {"image": 640, "audio": 64},
            },
            {
                "stage_id": 1,
                "devices": "1" if gpus == 2 else "0",
                "max_model_len": 65536,
                "max_num_seqs": 16,
                "gpu_memory_utilization": 0.60 if gpus == 2 else 0.20,
            },
            {
                "stage_id": 2,
                "devices": "1" if gpus == 2 else "0",
                "max_num_seqs": 16,
                "gpu_memory_utilization": 0.10 if gpus == 2 else 0.05,
            },
        ],
    }


def resource_sampler(pid: int, destination: Path, stopped: threading.Event, descendants: dict):
    with destination.open("w", buffering=1) as output:
        while not stopped.wait(1):
            try:
                parent = psutil.Process(pid)
                processes = [parent, *parent.children(recursive=True)]
                descendants.update({p.pid: p for p in processes[1:]})
                rss = sum(process.memory_info().rss for process in processes if process.is_running())
                query = subprocess.run(
                    [
                        "nvidia-smi",
                        "-i",
                        os.environ["CUDA_VISIBLE_DEVICES"],
                        "--query-gpu=index,name,driver_version,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                output.write(
                    json.dumps(
                        {
                            "mono": time.monotonic(),
                            "rss_sum_bytes": rss,
                            "gpus": query.stdout.splitlines(),
                            "query_exit": query.returncode,
                        }
                    )
                    + "\n"
                )
            except (psutil.Error, subprocess.TimeoutExpired):
                continue


class Server:
    def __init__(self, args, directory: Path, options: dict, mode: str):
        self.args, self.directory = args, directory
        self.config = profile(options, mode, args.gpus)
        self.process = None
        self.stopped = threading.Event()
        self.sampler = None
        self.descendants = {}

    def __enter__(self):
        try:
            return self._start()
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def _start(self):
        if not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise RuntimeError("Launch this experiment through gpu run before loading model weights")
        if len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != self.args.gpus:
            raise RuntimeError("GPU allocation does not match the frozen deployment topology")
        self.directory.mkdir(parents=True, exist_ok=True)
        deployment = self.directory / "deploy.yaml"
        deployment.write_text(yaml.safe_dump(self.config, sort_keys=False))
        write_json(self.directory / "source.json", source_manifest())
        environment = os.environ.copy()
        observation = CHECKOUT / "benchmarks/qwen3_omni/history_policy/observation"
        environment["PYTHONPATH"] = (
            str(observation) + os.pathsep + str(CHECKOUT) + os.pathsep + environment.get("PYTHONPATH", "")
        )
        environment["QWEN_HISTORY_OBSERVATION_DIR"] = str(self.directory)
        environment["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        environment["VLLM_LOGGING_COLOR"] = "0"
        command = [
            sys.executable,
            "-m",
            "vllm_omni.entrypoints.cli.main",
            "serve",
            self.args.model,
            "--omni",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.args.port),
            "--served-model-name",
            "qwen-history",
            "--deploy-config",
            str(deployment),
            "--init-timeout",
            "900",
            "--stage-init-timeout",
            "600",
        ]
        write_json(
            self.directory / "launch.json",
            {"command": command, "model": self.args.model, "cuda_visible_devices": environment["CUDA_VISIBLE_DEVICES"]},
        )
        self.log = (self.directory / "server.log").open("w")
        self.process = subprocess.Popen(
            command, cwd=CHECKOUT, env=environment, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True
        )
        self.sampler = threading.Thread(
            target=resource_sampler,
            args=(self.process.pid, self.directory / "resources.jsonl", self.stopped, self.descendants),
            daemon=True,
        )
        self.sampler.start()
        print(json.dumps({"event": "server_start", "run": self.directory.name, "pid": self.process.pid}), flush=True)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"Model service exited during startup; inspect {self.directory / 'server.log'}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.args.port}/v1/models", timeout=2) as response:
                    if response.status == 200:
                        print(json.dumps({"event": "server_ready", "run": self.directory.name}), flush=True)
                        return self
            except OSError:
                pass
            time.sleep(2)
        raise TimeoutError("Service startup deadline exceeded")

    def __exit__(self, *exc):
        self.stopped.set()
        if self.sampler is not None and self.sampler.ident is not None:
            self.sampler.join(6)
        descendants = dict(self.descendants)
        if self.process is not None:
            with contextlib.suppress(psutil.NoSuchProcess):
                descendants.update({p.pid: p for p in psutil.Process(self.process.pid).children(recursive=True)})
        if self.process is not None and self.process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=10)
        # Native workers can create separate process groups. Reap the captured
        # descendants even when startup was interrupted before __enter__ returned.
        alive = []
        for child in descendants.values():
            with contextlib.suppress(psutil.NoSuchProcess):
                if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                    child.terminate()
                    alive.append(child)
        _, alive = psutil.wait_procs(alive, timeout=3)
        for child in alive:
            with contextlib.suppress(psutil.NoSuchProcess):
                child.kill()
        psutil.wait_procs(alive, timeout=3)
        if hasattr(self, "log"):
            self.log.close()


def client(
    args,
    manifest: Path,
    directory: Path,
    concurrency: int,
    *,
    prefixes=None,
    warmup=False,
    clock="realtime",
    modality="text",
    videos=None,
    max_questions=0,
):
    command = [
        sys.executable,
        "-m",
        "benchmarks.qwen3_omni.history_policy.runner",
        "--manifest",
        str(manifest),
        "--data-root",
        str(args.data_root),
        "--output",
        str(directory),
        "--concurrency",
        str(concurrency),
        "--url",
        f"ws://127.0.0.1:{args.port}/v1/realtime?duplex=1",
        "--clock",
        clock,
        "--modality",
        modality,
    ]
    if prefixes:
        command += ["--prefixes", str(prefixes)]
    if warmup:
        command += ["--limit", str(concurrency), "--max-questions", "1"]
    elif max_questions:
        command += ["--max-questions", str(max_questions)]
    if videos:
        command += ["--videos", ",".join(videos)]
    if modality == "speech":
        command += ["--speech-manifest", str(args.data_root / "speech" / "manifest.json")]
    with (directory.parent / (directory.name + "-client.log")).open("w") as output:
        result = subprocess.run(
            command,
            cwd=CHECKOUT,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=12 * 3600
            if clock == "replay"
            else (
                math.ceil(
                    len(
                        [
                            case
                            for case in json.loads(manifest.read_text())["cases"]
                            if not videos or case["id"] in videos
                        ]
                    )
                    / concurrency
                )
                * 900
                + 300
            ),
        )
    if result.returncode:
        raise RuntimeError(f"Client failed: {directory}")


def run_once(
    args,
    name: str,
    options: dict,
    mode: str,
    manifest: Path,
    concurrency: int,
    *,
    clock: str = "realtime",
    modality: str = "text",
    videos: list[str] | None = None,
    prefixes: Path | None = None,
    max_questions: int = 0,
) -> Path:
    if clock != "realtime":
        raise ValueError("History tuning and acceptance require real-clock delivery")
    kwargs = {
        "clock": clock,
        "modality": modality,
        "videos": videos,
        "prefixes": prefixes,
        "max_questions": max_questions,
    }
    if getattr(args, "schedule_runs", False):
        from benchmarks.qwen3_omni.history_policy.execution import scheduled_run

        return scheduled_run(args, name, options, mode, manifest, concurrency, **kwargs)
    directory = args.output / "runs" / name
    if (directory / "cohort.json").exists():
        previous = json.loads((directory / "source.json").read_text())
        if previous != source_manifest():
            raise ValueError("Source changed since this attempt; use a new experiment output root")
        if yaml.safe_load((directory / "deploy.yaml").read_text()) != profile(options, mode, args.gpus):
            raise ValueError("Deployment changed since this attempt; use a new experiment output root")
        settings = json.loads((directory / "client-settings.json").read_text())
        if settings.get("clock") != kwargs["clock"] or settings.get("modality") != kwargs.get("modality", "text"):
            raise ValueError("Delivery clock or question modality changed since this attempt")
        if settings.get("concurrency") != concurrency or settings.get("max_questions") != max_questions:
            raise ValueError("Concurrency or question limit changed since this attempt")
        if settings.get("videos", "") != ",".join(kwargs.get("videos") or []):
            raise ValueError("Selected videos changed since this attempt")
        if settings["manifest_sha256"] != digest(manifest):
            raise ValueError("Input cohort changed since this attempt")
        if settings.get("prefixes_sha256") != (digest(prefixes) if prefixes else None):
            raise ValueError("Comparable prefix changed since this attempt")
        if kwargs.get("modality") == "speech" and settings.get("speech_manifest_sha256") != digest(
            args.data_root / "speech" / "manifest.json"
        ):
            raise ValueError("Frozen spoken input changed since this attempt")
        if json.loads((directory / "launch.json").read_text())["model"] != args.model:
            raise ValueError("Model weights changed since this attempt; use a new output root")
        return directory
    if directory.exists():
        raise ValueError(f"Partial attempt is preserved at {directory}; do not overwrite or replace a failed run")
    write_json(args.output / "status.json", {"phase": name, "state": "running"})
    with Server(args, directory, options, mode):
        if kwargs.get("modality") == "speech":
            client(
                args,
                manifest,
                directory / "warmup",
                concurrency,
                warmup=True,
                clock=kwargs["clock"],
                modality="speech",
                videos=kwargs.get("videos"),
            )
        else:
            client(
                args,
                args.data_root / "calibration.json",
                directory / "warmup",
                concurrency,
                warmup=True,
                clock=kwargs["clock"],
            )
        if not json.loads((directory / "warmup" / "cohort.json").read_text())["passed"]:
            raise RuntimeError(f"Warmup did not complete text and audio output: {directory / 'warmup'}")
        client(args, manifest, directory, concurrency, **kwargs)
    print(json.dumps({"event": "run_complete", "run": name}), flush=True)
    return directory


def eligible(result: dict) -> bool:
    quality = result["quality"]
    return (
        result.get("legacy_regression", {}).get("passed", True)
        and result["gates"]["reliability"]
        and all(
            quality.get(name, {}).get("ratio") is not None and quality[name]["ratio"] >= 0.90
            for name in ("current_visual", "visual_memory", "conversation_memory")
        )
    )


def summary_limits(args) -> tuple[int, ...]:
    """Validate the hard limits while keeping the requested memory length fixed."""
    from vllm_omni.model_executor.models.qwen3_omni.duplex.history_policy import HistoryLimits

    limits = tuple(getattr(args, "summary_token_limits", (2048, 4096)))
    if not limits or len(set(limits)) != len(limits):
        raise ValueError("Summary hard limits must be a nonempty list without duplicates")
    for limit in limits:
        HistoryLimits(summary_tokens=limit, summary_target_tokens=getattr(args, "summary_target_tokens", 768))
    return limits


def fixed(args) -> dict:
    """Compare one frozen configuration at C8, then check its full horizon."""
    limits = summary_limits(args)
    if len(limits) != 1:
        raise ValueError("Fixed comparison requires exactly one dialogue summary hard limit")
    manifest_path = args.data_root / "calibration.json"
    manifest = json.loads(manifest_path.read_text())
    options = {
        **DEFAULT,
        "summary_tokens": limits[0],
        "summary_target_tokens": getattr(args, "summary_target_tokens", 768),
        "history_summary_during_audio": bool(args.summary_during_audio),
    }
    probe = run_once(args, "capacity-c8", {}, "full_history", manifest_path, 8)
    prefixes = freeze_prefixes(manifest, [probe])
    prefix_path = args.output / "calibration-prefixes.json"
    write_json(prefix_path, prefixes)
    baseline = run_once(args, "baseline-c8", {}, "full_history", manifest_path, 8, prefixes=prefix_path)
    candidate = run_once(args, "fixed-incremental-c8", options, "incremental", manifest_path, 8, prefixes=prefix_path)
    comparison = compare(manifest, baseline, candidate, prefixes)
    write_json(candidate / "comparison.json", comparison)
    result = {"options": options, "comparison": comparison, "scope": "Fixed C8 calibration, not formal acceptance"}
    write_json(args.output / "fixed-results.json", result)
    complete = run_once(args, "fixed-complete-c8", options, "incremental", manifest_path, 8)
    result["complete_horizon"] = extended_replay(manifest, complete, prefixes)
    result["prepared_visual_batches"] = {
        "common_prefix": visual_batch_sizes(candidate),
        "complete_horizon": visual_batch_sizes(complete),
    }
    write_json(args.output / "fixed-results.json", result)
    lines = [
        "# Qwen3-Omni 固定配置真实时钟对照",
        "",
        "StreamingBench Real-Time 与 SQA，共8段视频、8并发、1fps、最长边448，完整会话600秒。",
        "性能和相对精度比较使用full_history完整可比前缀；完整600秒结果单独评分。",
        "本次为固定配置调参检查，不代替单并发8段、8并发64段的两次配对正式验收。",
        "",
        f"配置：`{json.dumps(options, ensure_ascii=False, sort_keys=True)}`。",
        "视觉摘要提示不设置token目标；4096是生成及保存的硬上限。",
        "visual_chunk_images=100是批量上限，实际还受chunk_tokens和模型容量限制。",
        "",
        "| 指标 | full_history | 候选 |",
        "| --- | ---: | ---: |",
    ]
    for name, value in comparison["performance"].items():
        scale = 1 if name == "qps" else 1000
        before, after = value["baseline"], value["candidate"]
        lines.append(
            f"| {name} | {before / scale if before is not None else None} | "
            f"{after / scale if after is not None else None} |"
        )
    lines += [
        "",
        "延迟单位秒。QPS按实际答题时间段并集计算，不包含等待视频的空闲时间。",
        "",
        "| 题型 | full_history准确率 | 候选准确率 | 相对比值 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, value in comparison["quality"].items():
        lines.append(f"| {name} | {value['baseline_accuracy']} | {value['candidate_accuracy']} | {value['ratio']} |")
    lines += [
        "",
        f"共同问题数：{comparison['paired_turns']}；检查结果：{comparison['gates']}。",
        f"摘要截断拒绝：{comparison['observation']['truncated']}。",
        f"完整600秒检查通过：{result['complete_horizon']['passed']}。",
        f"拟合输入预算后的视觉批量统计：`{json.dumps(result['prepared_visual_batches'], sort_keys=True)}`。",
        "逐轮回答、音频、实际帧批量、token、摘要成本与资源记录保留在runs目录；完整结构化结果见fixed-results.json。",
    ]
    (args.output / "FIXED_COMPARISON.zh.md").write_text("\n".join(lines) + "\n")
    return result


def pilot(args) -> None:
    """Get a full ten-minute reference and the previous candidate under real time."""
    manifest_path = args.data_root / "calibration.json"
    baseline = run_once(args, "capacity-c8", {}, "full_history", manifest_path, 8)
    options = {
        **DEFAULT,
        "summary_tokens": summary_limits(args)[0],
        "summary_target_tokens": getattr(args, "summary_target_tokens", 768),
        "visual_mid_group": 5,
        "history_summary_during_audio": bool(args.summary_during_audio),
    }
    candidate = run_once(args, "pilot-incremental-c8", options, "incremental", manifest_path, 8)
    result = compare(json.loads(manifest_path.read_text()), baseline, candidate)
    result["scope"] = "Initial real-clock full-stream comparison, not formal acceptance; over-window work differs"
    write_json(args.output / "pilot-results.json", result)
    lines = [
        "# 真实时钟：baseline与固定摘要配置对照",
        "",
        "8段视频同时按1fps送帧，每段最长600秒，回答和摘要期间持续送帧。"
        f"Baseline为full_history；候选摘要硬上限{options['summary_tokens']}、"
        f"目标{options['summary_target_tokens']}，recent7680/chunk3328/images100/mid5/long15。"
        "这是首轮测量检查，正式调参会使用新的实时扫描结果。",
        "",
        "| 指标 | Baseline | 候选 |",
        "| --- | ---: | ---: |",
    ]
    for name, value in result["performance"].items():
        lines.append(f"| {name} | {value['baseline']} | {value['candidate']} |")
    lines += [
        "",
        "延迟单位毫秒。qps按共同问题的实际答题区间并集计算，不把等待视频播放的时间计入；"
        "它描述固定负载下的处理效率，不代表饱和吞吐。两组完整视频都继续播放，超窗后工作量不同，"
        "后续正式性能比较使用相同的完整可比前缀。",
        "",
        "| 题目类型 | Baseline准确率 | 候选准确率 |",
        "| --- | ---: | ---: |",
    ]
    for name, value in result["quality"].items():
        lines.append(f"| {name} | {value['baseline_accuracy']} | {value['candidate_accuracy']} |")
    inputs = result["input_tokens"]
    lines += [
        "",
        f"共同问题数：{result['paired_turns']}；输入token测量完整：{inputs['complete']}；"
        f"原始输入累计token：{inputs['baseline_sum']}；候选累计：{inputs['candidate_sum']}；"
        f"净减少比例：{inputs['reduction_ratio']}。同一历史被多轮处理时重复计入。",
        "",
        "完整逐题token、回答、时延、问题与帧迟到、因果检查和超窗得分见pilot-results.json与各运行原始记录。",
        "",
    ]
    (args.output / "PILOT_COMPARISON.zh.md").write_text("\n".join(lines))
    if not inputs["complete"]:
        raise RuntimeError("Engine-expanded input tokens are missing; repair measurement before tuning")
    if not all(check["passed"] for check in result["context_audit"].values()):
        raise RuntimeError("Future frames or missing question contexts invalidate the pilot")


def legacy_regression(args) -> dict:
    """Resume only a completed audit with the same generation code and inputs."""
    from benchmarks.qwen3_omni.history_policy.legacy import run

    audit_path = args.output / "legacy-summary-audit.json"
    if not audit_path.exists():
        return run(args)
    audit = json.loads(audit_path.read_text())
    directory = args.output / "legacy-summary-regression"
    previous = json.loads((directory / "source.json").read_text())
    current = source_manifest()
    generation_files = [
        path for path in current["files"] if path.endswith("legacy.py") or path.startswith("vllm_omni/")
    ]
    previous_deploy = yaml.safe_load((directory / "deploy.yaml").read_text())
    current_deploy = profile({}, "full_history", args.gpus)
    previous_base, current_base = Path(previous_deploy["base_config"]), Path(current_deploy["base_config"])
    if previous_base != current_base and digest(previous_base) == digest(current_base):
        previous_deploy["base_config"] = str(current_base)
    if (
        audit["fixture_sha256"] != digest(args.legacy_fixture)
        or previous["base_revision"] != current["base_revision"]
        or any(previous["files"].get(path) != current["files"][path] for path in generation_files)
        or previous_deploy != current_deploy
        or audit.get("summary_target_tokens") != getattr(args, "summary_target_tokens", 768)
        or audit.get("hard_limits") != list(summary_limits(args))
    ):
        raise ValueError(
            "Legacy generation code, source material, deployment or generation settings changed; use a new output root"
        )
    command = json.loads((directory / "launch.json").read_text())["command"]
    if command[command.index("serve") + 1] != args.model:
        raise ValueError("Legacy model weights changed; use a new output root")
    return audit


def tune(args) -> dict:
    limits = summary_limits(args)
    manifest_path = args.data_root / "calibration.json"
    manifest = json.loads(manifest_path.read_text())
    legacy_path = args.output / "legacy-summary-audit.json"
    legacy = json.loads(legacy_path.read_text()) if legacy_path.exists() else None
    if legacy is not None:
        if any(str(limit) not in legacy["by_hard_limit"] for limit in limits):
            raise ValueError("Legacy audit is missing a requested summary hard limit; run its regression first")
        if legacy.get("summary_target_tokens") != getattr(args, "summary_target_tokens", 768):
            raise ValueError("Legacy audit used a different requested summary target")
    probes = [run_once(args, "capacity-c8", {}, "full_history", manifest_path, 8)]
    prefixes = freeze_prefixes(manifest, probes)
    prefix_path = args.output / "calibration-prefixes.json"
    write_json(prefix_path, prefixes)
    reference = run_once(args, "baseline-c8", {}, "full_history", manifest_path, 8, prefixes=prefix_path)
    trials = []

    def trial(name, options):
        options = {**options, "summary_target_tokens": getattr(args, "summary_target_tokens", 768)}
        if getattr(args, "summary_during_audio", False):
            options = {**options, "history_summary_during_audio": True}
        directory = run_once(args, name, options, "incremental", manifest_path, 8, prefixes=prefix_path)
        result = compare(manifest, reference, directory, prefixes)
        audit = args.output / "legacy-summary-audit.json"
        if audit.exists():
            result["legacy_regression"] = json.loads(audit.read_text())["by_hard_limit"][
                str(options.get("summary_tokens", DEFAULT["summary_tokens"]))
            ]
        write_json(directory / "comparison.json", result)
        value = {"name": name, "options": {**DEFAULT, **options}, "comparison": result}
        trials.append(value)
        write_json(args.output / "tuning-results.json", trials)
        return value

    # Real-clock 1024-token trials failed across all four batch configurations.
    # Change only the hard limit first, keeping the batch and prompt goal fixed.
    for index, summary in enumerate(limits):
        chunk, images = DEFAULT["chunk_tokens"], DEFAULT["visual_chunk_images"]
        if legacy is not None and not legacy["by_hard_limit"][str(summary)]["passed"]:
            excluded_path = args.output / "legacy-excluded-configurations.json"
            excluded = json.loads(excluded_path.read_text()) if excluded_path.exists() else []
            rejection = {
                "name": f"reliability-{index:02d}-c8",
                "options": {"summary_tokens": summary, "chunk_tokens": chunk, "visual_chunk_images": images},
                "reason": "repeated_truncation_in_captured_failure_material",
                "evidence_sha256": digest(legacy_path),
            }
            if rejection not in excluded:
                excluded.append(rejection)
                write_json(excluded_path, excluded)
            continue
        trial(
            f"reliability-{index:02d}-c8",
            {"summary_tokens": summary, "chunk_tokens": chunk, "visual_chunk_images": images},
        )

    def ordered(values, *, require_quality=True):
        return sorted(
            (
                value
                for value in values
                if (eligible(value["comparison"]) if require_quality else value["comparison"]["gates"]["reliability"])
            ),
            key=lambda value: (
                value["comparison"]["worst_performance_ratio"] or float("inf"),
                value["comparison"]["observation"]["completed_output_tokens"] or float("inf"),
            ),
        )

    # Batch screening establishes progress; precision is checked after the
    # recent-window sweep, before retention finalists can be selected.
    leaders = ordered(trials, require_quality=False)[:2]
    if not leaders:
        raise RuntimeError("No reliable batch configuration; inspect rejection and coverage evidence")
    second = []
    for index, (leader, recent, group) in enumerate(itertools.product(leaders, (4096, 7680, 11520), (3, 5))):
        second.append(
            trial(f"trigger-{index:02d}-c8", {**leader["options"], "recent_tokens": recent, "visual_mid_group": group})
        )
    leaders = ordered(second)[:2]
    if not leaders:
        raise RuntimeError("Trigger calibration produced no eligible candidate")
    final = []
    for index, (leader, retained) in enumerate(itertools.product(leaders, (15, 30))):
        options = {**leader["options"], "visual_max_long": retained}
        result = trial(f"retention-{index:02d}-c8", options)
        if eligible(result["comparison"]):
            final.append(
                {
                    "options": options,
                    "worst_performance_ratio": result["comparison"]["worst_performance_ratio"],
                    "trials": [result["name"]],
                }
            )
    if not final:
        raise RuntimeError("No candidate passed eight-concurrent calibration")
    write_json(args.output / "prefix-finalists.json", final)
    replays = []
    for index, candidate in enumerate(sorted(final, key=lambda value: value["worst_performance_ratio"])):
        directory = run_once(
            args, f"complete-replay-{index:02d}-c8", candidate["options"], "incremental", manifest_path, 8
        )
        result = extended_replay(manifest, directory, prefixes)
        write_json(directory / "extended-replay.json", result)
        checks = [{"concurrency": 8, **result}]
        replays.append({"options": candidate["options"], "runs": checks})
        write_json(args.output / "complete-replay-results.json", replays)
        if result["passed"]:
            write_json(args.output / "chosen-parameters.json", candidate)
            return candidate["options"]
    raise RuntimeError("Prefix finalists failed complete causal replay; inspect progress and omitted sources")


def evaluation_plan(args) -> dict:
    """Freeze workload limits independently from candidate parameters."""
    plan = {
        "clock": "realtime",
        "tuning_concurrency": 8,
        "tuning_videos": 8,
        "formal_video_counts": {"1": 8, "8": 64},
        "final_repeats": getattr(args, "final_repeats", 2),
        "automatic_extension": False,
        "summary_token_limits": list(summary_limits(args)),
        "summary_target_tokens": getattr(args, "summary_target_tokens", 768),
    }
    path = args.output / "evaluation-plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Evaluation workload changed; use a new experiment output root")
    write_json(path, plan)
    return plan


def formal_cohort(args, concurrency: int) -> Path:
    """Use eight held-out videos for C1 and the frozen 64 for C8."""
    path = args.data_root / "formal.json"
    manifest = json.loads(path.read_text())
    if len(manifest["cases"]) != 64:
        raise ValueError("Eight-concurrent final testing requires exactly 64 frozen videos")
    if concurrency == 8:
        return path
    if concurrency != 1:
        raise ValueError("Final concurrency must be 1 or 8")
    # This cohort is selected before candidate scoring for late questions and
    # cross-turn/current/episodic coverage, and already has frozen speech.
    selected = json.loads(realtime_cohort(args).read_text())
    original = {case["id"]: case for case in manifest["cases"]}
    if len(selected["cases"]) != 8 or any(original.get(case["id"]) != case for case in selected["cases"]):
        raise ValueError("Single-concurrent final cohort must be eight unchanged held-out videos")
    path = args.output / "formal-c1-cohort.json"
    if path.exists() and json.loads(path.read_text()) != selected:
        raise ValueError("Refusing to change the frozen single-concurrent final cohort")
    write_json(path, selected)
    return path


def formal(args, options):
    plan = evaluation_plan(args)
    label = "formal"
    comparisons = []
    pairs = {1: [], 8: []}
    quality = {}
    for concurrency in (1, 8):
        manifest_path = formal_cohort(args, concurrency)
        manifest = json.loads(manifest_path.read_text())
        probe = run_once(args, f"{label}-capacity-c{concurrency}", {}, "full_history", manifest_path, concurrency)
        prefixes = freeze_prefixes(manifest, [probe])
        prefix_path = args.output / f"{label}-c{concurrency}-prefixes.json"
        write_json(prefix_path, prefixes)
        for repeat in range(plan["final_repeats"]):
            directories = {}
            for mode in ("full_history", "incremental") if repeat % 2 == 0 else ("incremental", "full_history"):
                directories[mode] = run_once(
                    args,
                    f"{label}-c{concurrency}-r{repeat}-{mode}",
                    options,
                    mode,
                    manifest_path,
                    concurrency,
                    prefixes=prefix_path,
                )
            result = compare(manifest, directories["full_history"], directories["incremental"], prefixes)
            comparisons.append(
                {"concurrency": concurrency, "repeat": repeat, "cohort_videos": len(manifest["cases"]), **result}
            )
            pairs[concurrency].append((directories["full_history"], directories["incremental"]))
            write_json(args.output / f"{label}-results.json", comparisons)
        quality[str(concurrency)] = pooled_quality(manifest, pairs[concurrency], prefixes)
        write_json(args.output / f"{label}-pooled-quality.json", quality)
    return comparisons


def realtime_cohort(args):
    manifest = json.loads((args.data_root / "formal.json").read_text())
    available = [
        case
        for case in manifest["cases"]
        if case["duration_s"] >= 600
        and max(q["time_s"] for q in case["questions"]) >= 540
        # Leave room for a complete spoken question/options in one audio stream.
        # Actual WAV intervals are checked again before cache reuse and serving.
        and all(b["time_s"] - a["time_s"] >= 60 for a, b in zip(case["questions"], case["questions"][1:]))
    ]
    available.sort(key=lambda case: (case["id"] != "sqa-17", case["id"]))
    selected = [case for case in available if case["subset"] == "sqa"][:2]
    for ability in ("working memory", "episodic memory"):
        selected.extend(
            [
                case
                for case in available
                if case["subset"] == "real"
                and case not in selected
                and any(q["ability"] == ability for q in case["questions"])
            ][:3]
        )
    if len(selected) != 8:
        raise ValueError(
            "Real-time cohort needs two conversational, three current-visual and three episodic "
            "long videos with late questions"
        )
    result = {**manifest, "cases": selected}
    path = args.output / "realtime-cohort.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError("Refusing to change the frozen real-time cohort")
    write_json(path, result)
    return path


@contextlib.contextmanager
def asr_service(args):
    root = Path("/data/models/hub/models--Qwen--Qwen3-ASR-1.7B")
    revision = (root / "refs/main").read_text().strip()
    model = root / "snapshots" / revision
    if not (model / "config.json").exists():
        raise ValueError("Pinned local Qwen3-ASR model is unavailable")
    directory = args.output / "speech-audit"
    directory.mkdir(exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model),
        "--served-model-name",
        "history-asr",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port + 1),
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "16",
        "--kv-cache-memory-bytes",
        "1073741824",
        "--attention-backend",
        "FLASH_ATTN",
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--mm-processor-cache-gb",
        "0",
        "--generation-config",
        "vllm",
        "--override-generation-config",
        json.dumps({"max_new_tokens": 512}),
    ]
    write_json(directory / "launch.json", {"command": command, "model_revision": revision})
    with (directory / "server.log").open("w") as log:
        process = subprocess.Popen(command, cwd=CHECKOUT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 600
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Independent ASR service exited; inspect speech-audit/server.log")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port + 1}/v1/models", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("ASR startup exceeded its deadline")
                time.sleep(2)
            yield f"http://127.0.0.1:{args.port + 1}/v1/audio/transcriptions"
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)


def prepare_speech(args):
    from benchmarks.qwen3_omni.history_policy.speech import prepare, speech_timeline, verified_recordings

    path = realtime_cohort(args)
    manifest = json.loads(path.read_text())
    if verified_recordings(manifest, args.data_root / "speech"):
        write_json(args.output / "speech-timeline-audit.json", speech_timeline(manifest, args.data_root / "speech"))
        write_json(
            args.output / "speech-cache-check.json",
            {
                "speech_manifest_sha256": digest(args.data_root / "speech" / "manifest.json"),
                "questions": sum(len(case["questions"]) for case in manifest["cases"]),
                "checks": "Frozen bytes, full question text and independently recognized options/time cues",
            },
        )
        return
    with asr_service(args) as url:
        result = prepare(manifest, args.data_root / "speech", asr_url=url, asr_model="history-asr")
    if not result["all_verified"]:
        raise RuntimeError(
            "Some spoken questions failed their independent ASR audit; do not claim spoken-input acceptance"
        )
    if not verified_recordings(manifest, args.data_root / "speech"):
        raise RuntimeError("The selected spoken questions are not fully verified")
    write_json(args.output / "speech-timeline-audit.json", speech_timeline(manifest, args.data_root / "speech"))


def realtime(args, options):
    manifest_path = realtime_cohort(args)
    speech = {"sha256": digest(args.data_root / "speech" / "manifest.json")}
    frozen = args.output / "realtime-frozen-speech.json"
    if frozen.exists() and json.loads(frozen.read_text()) != speech:
        raise ValueError("Spoken questions changed after real-time acceptance began")
    write_json(frozen, speech)
    manifest = json.loads(manifest_path.read_text())
    selected = [case["id"] for case in manifest["cases"]]
    results = []
    for concurrency, repeat in itertools.product((1, 8), range(getattr(args, "final_repeats", 2))):
        directories = {}
        for mode in ("full_history", "incremental") if repeat % 2 == 0 else ("incremental", "full_history"):
            prefix = "realtime-reference" if mode == "full_history" else "realtime"
            directories[mode] = run_once(
                args,
                f"{prefix}-c{concurrency}-r{repeat}",
                {} if mode == "full_history" else options,
                mode,
                manifest_path,
                concurrency,
                clock="realtime",
                modality="speech",
                videos=selected[:concurrency],
            )
        baseline, directory = directories["full_history"], directories["incremental"]
        cohort = json.loads((directory / "cohort.json").read_text())
        compared = {**manifest, "cases": manifest["cases"][:concurrency]}
        result = compare(compared, baseline, directory)
        results.append(
            {
                "concurrency": concurrency,
                "repeat": repeat,
                "cohort": cohort,
                "comparison": result,
                "observation": observations(directory),
            }
        )
        write_json(args.output / "realtime-results.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--port", type=int, default=18981)
    parser.add_argument(
        "--phase",
        choices=("legacy", "smoke", "pilot", "fixed", "run", "tune", "formal", "speech", "realtime", "all"),
        default="smoke",
    )
    parser.add_argument("--legacy-fixture", type=Path)
    parser.add_argument("--formal-size", type=int, choices=(64,), default=64)
    parser.add_argument("--final-repeats", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--summary-token-limits", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--summary-target-tokens", type=int, default=768)
    parser.add_argument("--schedule-runs", action="store_true", help="Acquire GPUs per bounded cohort")
    parser.add_argument("--gpu-wait", default="30m")
    parser.add_argument("--gpu-ids", default="")
    parser.add_argument("--gpu-memory-threshold", type=int, default=100)
    parser.add_argument("--run-request", type=Path)
    parser.add_argument(
        "--summary-during-audio",
        action="store_true",
        help="Opt in to private Thinker work after foreground Thinker completion during calibration",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.execute:
        options = {"history_summary_during_audio": True} if args.summary_during_audio else {}
        write_json(args.output / "candidate-deploy.json", profile(options, "incremental", args.gpus))
        print("Deployment written. Use gpu run and --execute to load the model.")
        return
    for name in ("calibration.json", "formal.json"):
        path = args.data_root / name
        if path.exists():
            manifest = json.loads(path.read_text())
            if manifest.get("version") != MANIFEST_VERSION or "source_identity" not in manifest:
                raise ValueError("Data predate the content/source audit; use a new frozen data directory")
    environment_path = args.output / (
        "speech-environment.json"
        if args.phase == "speech"
        else "controller-environment.json"
        if args.schedule_runs
        else "environment.json"
    )
    environment = {
        "python": sys.version,
        "model": args.model,
        "gpus": args.gpus,
        "hardware_alias": "Host-reported L20X is H200, as confirmed by the host owner",
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("vllm", "vllm-omni", "torch", "transformers", "nvidia-cutlass-dsl")
        },
        "gpu_mapping": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "platform": os.uname()._asdict() if hasattr(os.uname(), "_asdict") else list(os.uname()),
    }
    if environment_path.exists():
        previous_environment = json.loads(environment_path.read_text())
        for field in ("model", "gpus", "packages"):
            if previous_environment.get(field) != environment[field]:
                raise ValueError(f"Experiment {field} changed; use a new output root")
    write_json(environment_path, environment)
    if args.phase == "legacy":
        if args.legacy_fixture is None:
            raise ValueError("Legacy regression requires captured failed source material")
        legacy_regression(args)
        return
    if args.phase == "smoke":
        directory = run_once(
            args, "smoke", DEFAULT, "incremental", args.data_root / "calibration.json", 8, max_questions=1
        )
        if not json.loads((directory / "cohort.json").read_text())["passed"]:
            raise RuntimeError("GPU smoke did not complete all expected text/audio responses")
        return
    if args.phase == "speech":
        prepare_speech(args)
        return
    frozen = source_manifest()
    frozen_path = args.output / "frozen-source.json"
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
        raise ValueError("Implementation changed after calibration began; use a new output root")
    write_json(frozen_path, frozen)
    input_path = args.output / "frozen-inputs.json"
    inputs = json.loads(input_path.read_text()) if input_path.exists() else {}
    for name in ("calibration.json", "formal.json"):
        path = args.data_root / name
        if path.exists():
            checksum = digest(path)
            if name in inputs and inputs[name] != checksum:
                raise ValueError("Frozen data changed; use a new experiment output root")
            inputs[name] = checksum
    write_json(input_path, inputs)
    patch_path = args.output / "source.patch"
    if not patch_path.exists():
        patch_path.write_bytes(source_patch())
    if args.phase == "run":
        request = json.loads(args.run_request.read_text())
        if (
            request["source_sha256"] != frozen["sha256"]
            or digest(Path(request["manifest"])) != request["manifest_sha256"]
        ):
            raise ValueError("Scheduled source or manifest changed")
        kwargs = request["kwargs"]
        if kwargs.get("prefixes"):
            kwargs["prefixes"] = Path(kwargs["prefixes"])
        run_once(
            args,
            request["name"],
            request["options"],
            request["mode"],
            Path(request["manifest"]),
            request["concurrency"],
            **kwargs,
        )
        return
    if args.phase == "pilot":
        pilot(args)
        return
    evaluation_plan(args)
    if args.phase == "fixed":
        if args.legacy_fixture is not None:
            if args.schedule_runs:
                raise ValueError("Run fixed comparison inside one phase-wide gpu run")
            legacy_regression(args)
        fixed(args)
        write_json(args.output / "status.json", {"phase": "fixed", "state": "completed"})
        return
    chosen_path = args.output / "chosen-parameters.json"
    if args.phase in ("tune", "all"):
        if args.legacy_fixture is not None and not args.schedule_runs:
            # A phase-wide gpu run owns this process. Qualify the current
            # compressor before streaming, without releasing that allocation.
            legacy_regression(args)
        options = tune(args)
    elif chosen_path.exists():
        options = json.loads(chosen_path.read_text())["options"]
    else:
        raise ValueError("Freeze calibration parameters before formal acceptance")
    if args.phase in ("formal", "all"):
        formal(args, options)
    if args.phase in ("realtime", "all"):
        prepare_speech(args)
        realtime(args, options)
    from benchmarks.qwen3_omni.history_policy.report import generate

    generate(args.output)
    write_json(args.output / "status.json", {"phase": args.phase, "state": "completed"})


if __name__ == "__main__":
    main()
