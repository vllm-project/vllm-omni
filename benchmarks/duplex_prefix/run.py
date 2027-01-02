# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run a local, serial MiniCPM-o 5.5 first-action A/B on one NVIDIA GPU or a TP2 pair."""

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import yaml

from . import POLICY
from .preflight import collect_peaks, gpu_metadata, select_devices
from .replay import CASES, pcm, question_pcm, trial, wav
from .results import measured_rows, report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def assets(args, dest):
    q = args.question
    if q is None:
        q = dest / "instruction.wav"
        synth = shutil.which("espeak-ng") or shutil.which("espeak")
        if not synth:
            raise RuntimeError("Install espeak-ng or provide --question with 'Click the red square.'")
        subprocess.run([synth, "-v", "en-us", "-s", "150", "-w", str(q), "Click the red square."], check=True)
    speech = question_pcm(q)
    ref = args.reference or next(
        (p for p in (args.model / "assets/ref_audio_en.wav", args.model / "assets/ref_audio_zh.wav") if p.is_file()),
        None,
    )
    if not ref:
        raise RuntimeError("No reference asset found. Pass --reference mono.wav")
    a = pcm(ref)
    if args.alternate:
        b = pcm(args.alternate)
        size = min(len(a), len(b))
        a, b = a[:size], b[:size]
        for path, audio in ((ref, a), (args.alternate, b)):
            if not any(audio):
                raise ValueError(f"{path} contains no audio after trimming")
    else:
        shift = len(a) // 4 * 2
        b = a[-shift:] + a[:-shift]
    if a == b:
        raise ValueError("Provide a different --alternate WAV")
    return speech, wav(a), wav(b)


def revision():
    if not (ROOT / ".git").exists():
        return "unknown"
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def configs(dest, context, util, tp=1):
    if tp not in (1, 2):
        raise ValueError("Choose one GPU or a TP2 pair")
    cfg = yaml.safe_load((HERE / "thinker.yaml").read_text())
    stage = cfg["stages"][0]
    stage.update(
        max_model_len=context,
        gpu_memory_utilization=util,
        tensor_parallel_size=tp,
        devices=",".join(map(str, range(tp))),
    )
    for arm in ("off", "on"):
        cfg["enable_prefix_caching"] = arm == "on"
        (dest / f"{arm}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


def cli():
    p = argparse.ArgumentParser(prog="python -m benchmarks.duplex_prefix", description=__doc__)
    p.add_argument(
        "--checkpoint",
        "--model",
        dest="model",
        metavar="DIR",
        default=os.getenv("MINICPMO_5_5_MODEL_PATH") or os.getenv("MODEL_PATH"),
        help="Trusted local directory with fc_protocol.py (or MINICPMO_5_5_MODEL_PATH / MODEL_PATH). No Hub download.",
    )
    p.add_argument(
        "--gpus", help="One CUDA ID or an ordered pair, e.g. 0 or 2,3. Defaults to CUDA_VISIBLE_DEVICES or 0."
    )
    p.add_argument("--out", type=Path, default=Path("duplex-prefix-runs") / time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument(
        "--mode",
        choices=["check-inputs", "prepare", "preflight", "smoke", "full"],
        default="smoke",
        help="Validate local files, write profiles on CPU, check GPUs, or run a smoke (default) or full comparison.",
    )
    p.add_argument("--rounds", type=int, help="Default 1 smoke, 10 full (140 measured sessions)")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--seed", type=int, default=13173)
    p.add_argument("--context", type=int, choices=[4096, 8192], default=8192)
    p.add_argument("--util", type=float, help="Per GPU, default 0.95 for TP1, 0.90 for TP2")
    p.add_argument(
        "--extra-instructions",
        type=Path,
        help="Optional UTF-8 shared system instructions for longer-prefix diagnostics",
    )
    p.add_argument("--question", type=Path, help="Mono PCM16 WAV saying 'Click the red square.'")
    p.add_argument("--reference", type=Path)
    p.add_argument("--alternate", type=Path)
    p.add_argument("--tail", type=float, default=7, help="Seconds of trailing silence")
    p.add_argument("--grace", type=float, default=3)
    p.add_argument("--startup", type=int, default=2100, help="Seconds allowed per server launch")
    p.add_argument("--order", choices=["off,on", "on,off"], default="off,on", metavar="off,on|on,off")
    a = p.parse_args()
    if not a.model or not a.model.strip():
        p.error("Provide --checkpoint DIR, --model DIR, MINICPMO_5_5_MODEL_PATH or MODEL_PATH")
    a.model = Path(a.model).expanduser().resolve()
    if not a.model.is_dir():
        p.error(f"Expected a local checkpoint directory, got {a.model}")
    if a.mode == "check-inputs":
        return a
    try:
        a.gpus = select_devices(a.gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))
    except ValueError as e:
        p.error(str(e))
    a.tp = len(a.gpus)
    if a.util is None:
        a.util = 0.95 if a.tp == 1 else 0.90
    a.out = a.out.resolve()
    if a.rounds is None:
        a.rounds = 10 if a.mode == "full" else 1
    if not (
        0.5 <= a.util <= 0.98
        and a.rounds >= 1
        and 1 <= a.tail <= 60
        and 0 < a.grace <= 60
        and a.startup > 0
        and 1024 <= a.port <= 65535
    ):
        p.error("Invalid utilization, timing, port or round count")
    return a


def check_snapshot(model):
    if not (model / "config.json").is_file():
        raise ValueError("Missing config.json in the local checkpoint directory")
    cfg = json.loads((model / "config.json").read_text())
    text = cfg.get("text_config") or cfg.get("llm_config") or {}
    if (
        cfg.get("text_model_type", text.get("model_type")) not in (None, "qwen3_5_moe_text")
        or cfg.get("downsample_mode", "16x") != "16x"
    ):
        raise ValueError("Unexpected text backbone or vision downsampling")
    if not (model / "fc_protocol.py").is_file():
        raise ValueError("Missing fc_protocol.py for native tool calling")
    files = list(model.glob("*.safetensors")) or list(model.glob("pytorch_model*.bin"))
    if not files or any(not f.is_file() or f.stat().st_size < 1024 for f in files):
        raise ValueError("Missing weight files or unresolved LFS pointers")
    for p in model.glob("*.index.json"):
        for name in set(json.loads(p.read_text()).get("weight_map", {}).values()):
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Expected a relative shard path inside the checkpoint")
            if not (model / name).is_file():
                raise ValueError(f"Missing shard {name}")
            if (model / name).stat().st_size < 1024:
                raise ValueError(f"Missing data or unresolved LFS pointer for shard {name}")
    return dict(
        config_sha256=hashlib.sha256((model / "config.json").read_bytes()).hexdigest(),
        bytes_on_disk=sum(f.stat().st_size for f in files),
        shards=len(files),
    )


def preflight(args, env):
    path = args.out / "preflight.log"
    cmd = [sys.executable, "-m", "benchmarks.duplex_prefix.preflight", str(args.out)]
    with path.open("w") as log:
        try:
            subprocess.run(cmd, env=env, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=300)
            ids = ",".join(d["uuid"] for d in gpu_metadata(args.out))
            query = "--query-gpu=uuid,name,driver_version,memory.total"
            subprocess.run(
                ["nvidia-smi", "-i", ids, query, "--format=csv"],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            print(path.read_text(errors="replace")[-1200:], file=sys.stderr)
            raise RuntimeError(f"Preflight failed. See {path}") from exc
    check_port(args.port)


def stop(p):
    if p is None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=25)
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError):
        os.killpg(p.pid, signal.SIGKILL)
    p.wait()


def check_port(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


@contextlib.contextmanager
def server(args, arm, env):
    check_port(args.port)
    folder = args.out / arm
    folder.mkdir()
    command = [sys.executable, "-m", "benchmarks.duplex_prefix.serve", "serve", str(args.model), "--omni"]
    command += ["--host", "127.0.0.1", "--trust-remote-code", "--port", str(args.port)]
    command += ["--stage-init-timeout", str(args.startup), "--init-timeout", str(args.startup)]
    command += ["--deploy-config", str(args.out / f"{arm}.yaml")]
    devices = gpu_metadata(args.out)
    (folder / "command.json").write_text(json.dumps(command))
    proc = None
    monitors = []
    samples = folder / "gpu.csv"
    with (folder / "server.log").open("w") as log, contextlib.ExitStack() as stack:
        try:
            for device in devices:
                data = stack.enter_context((folder / f"gpu-rank-{device['rank']}.csv").open("w"))
                monitors.append(
                    subprocess.Popen(
                        [
                            "nvidia-smi",
                            "-i",
                            device["uuid"],
                            "--query-gpu=timestamp,uuid,memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits",
                            "-lms",
                            "500",
                        ],
                        stdout=data,
                        stderr=log,
                        start_new_session=True,
                    )
                )
            start = time.monotonic()
            proc = subprocess.Popen(
                command,
                cwd=ROOT,
                env=dict(env, DUPLEX_BENCH_DIR=str(folder)),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            print(f"{arm} waiting for /health. Log: {folder / 'server.log'}", flush=True)
            while time.monotonic() - start < args.startup:
                if proc.poll() is not None or any(m.poll() is not None for m in monitors):
                    raise RuntimeError(f"Server or nvidia-smi exited early. Inspect {folder / 'server.log'}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(f"Startup timeout. Inspect {folder / 'server.log'}")
            (folder / "startup_seconds.txt").write_text(str(time.monotonic() - start))
            yield folder
            if proc.poll() is not None or any(m.poll() is not None for m in monitors):
                raise RuntimeError(f"Service or GPU monitor stopped during {arm}")
        finally:
            stop(proc)
            for monitor in monitors:
                stop(monitor)
    samples.write_text("\n".join(path.read_text() for path in sorted(folder.glob("gpu-rank-*.csv"))))
    peaks = collect_peaks(samples, devices)
    (folder / "peak_by_rank_MiB.json").write_text(json.dumps(peaks) + "\n")
    (folder / "peak_device_MiB.txt").write_text(str(max(peaks.values())) + "\n")


async def bench(args, folder, arm, media, cases):
    with (args.out / "raw.jsonl").open("a") as log:
        for i in range(-1, args.rounds):
            for case in ("cold",) if i < 0 else cases:
                r = await asyncio.wait_for(
                    trial(args, folder, arm, i, case, media), timeout=150 + args.tail + args.grace
                )
                log.write(json.dumps(r) + "\n")
                log.flush()
                t = r["trace"]
                print(
                    f"{arm} {r['id']} reused={t['reused']} prefill_ms={t['prefill_ms']:.2f} "
                    f"correct_ms={r['correct_ms']}",
                    flush=True,
                )
                if t.get("tp") != args.tp:
                    raise RuntimeError(f"Scheduler reports TP{t.get('tp')}, expected TP{args.tp}")
                if t.get("declared_policy") != POLICY or t.get("policy") != (POLICY if arm == "on" else None):
                    raise RuntimeError("Unexpected Stage 0 scheduler prefix policy. See raw.jsonl")
                if t["enabled"] != (arm == "on") or t["active"] != (arm == "on") or not t.get("audio"):
                    raise RuntimeError("Wrong engine/cache mode or missing context. See raw.jsonl")
                if t["reset_ok"] is False:
                    raise RuntimeError("Cache still held by a previous request. No valid cold baseline.")
                await asyncio.sleep(0.35)


def main():
    args = cli()
    meta = check_snapshot(args.model)
    meta["revision"] = revision()
    args.shared = args.extra_instructions.read_text(encoding="utf-8") if args.extra_instructions else ""
    if len(args.shared) > 12000:
        raise ValueError("Use a shorter instructions file")
    if args.mode == "check-inputs":
        with tempfile.TemporaryDirectory() as tmp:
            media = assets(args, Path(tmp))
        meta["media_sha256"] = [hashlib.sha256(x).hexdigest() for x in media]
        print(json.dumps(meta, indent=2))
        print("Local file and audio checks passed. No model code or weights loaded.")
        return 0
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"TP{args.tp} on {','.join(args.gpus)}, results in {args.out}", flush=True)
    media = assets(args, args.out)
    configs(args.out, args.context, args.util, args.tp)
    cases = {"smoke": CASES[:2], "full": CASES}.get(args.mode, ())
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(args.gpus),
        VLLM_NO_USAGE_STATS="1",
        HF_HUB_OFFLINE="1",
        VLLM_OMNI_MINICPMO_5_5_SESSION_MODE="thinker",
        PYTHONUNBUFFERED="1",
    )
    meta.update(
        args={k: v for k, v in vars(args).items() if k != "shared"},
        cases=cases,
        warmups_per_arm=int(bool(cases)),
        measured_per_arm=len(cases) * args.rounds,
        gpu=env["CUDA_VISIBLE_DEVICES"],
        batch_invariant=env.get("VLLM_BATCH_INVARIANT", "0"),
        instructions_sha256=hashlib.sha256(args.shared.encode()).hexdigest(),
        media_sha256=[hashlib.sha256(x).hexdigest() for x in media],
        script_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(HERE.glob("*.py"))},
    )
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2, default=str))
    if args.mode == "prepare":
        print("Wrote the manifest and deployment profiles. No GPU or model loaded.")
        return 0
    preflight(args, env)
    if args.mode == "preflight":
        print("Preflight passed. Weights have not been loaded.")
        return 0
    for arm in args.order.split(","):
        with server(args, arm, env) as folder:
            asyncio.run(bench(args, folder, arm, media, cases))
    rows = list(measured_rows(args.out / "raw.jsonl", meta["args"], cases))
    verdict = report(args.out, rows, cases, args.rounds)
    print(verdict, args.out / "summary.md")
    return {"PASS": 0, "FAIL": 1, "NO_HIT": 2}[verdict]
