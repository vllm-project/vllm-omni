# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import mimetypes
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import regex as re
import requests

from vllm_omni.clients import minimax_h3_long_video as planner

RESERVED_EXTRA = (
    "continue_from",
    "continue_into",
    "continue_overlap_frames",
    "continue_return_overlap",
    "continuation_pin",
    "duration",
    "duration_seconds",
    "target",
    "long_video",
    "long_video_mode",
    "task",
)
RESERVED_FIELDS = ("prompt", "num_frames", "seconds", "fps", "seed", "extra_params")
CROSSFADE_SECONDS = 0.015
HARD_CUT_CROSSFADE_SECONDS = 0.03
LOSSLESS_CLIPS = {"crf": "0", "preset": "ultrafast", "threads": "0"}
ASPECT_RATIOS = {"21:9": 21 / 9, "16:9": 16 / 9, "4:3": 4 / 3, "1:1": 1.0, "3:4": 3 / 4, "9:16": 9 / 16}
MAX_REFERENCE_VIDEO_BYTES = 50 * 1024 * 1024
DEFAULT_BASE_URL = "http://localhost:8091"


class RequestRefusedError(RuntimeError):
    pass


def ffmpeg(*args: str) -> bytes:
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", *args], check=True, capture_output=True
    ).stdout


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-show_streams", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {stream["codec_type"]: stream for stream in json.loads(out)["streams"]}


def video_frames(path: Path) -> int:
    return int(probe(path)["video"]["nb_read_packets"])


def normalize_reference(src: Path, dst: Path, fps: int) -> int:
    audio = ["-c:a", "aac", "-ar", "48000", "-ac", "2"] if "audio" in probe(src) else ["-an"]
    ffmpeg("-i", str(src), "-vf", f"fps={fps},format=yuv420p", "-c:v", "libx264", "-crf", "15", *audio, str(dst))
    return video_frames(dst)


def cut_reference(src: Path, dst: Path, start: int, end: int, frames: int, fps: int) -> None:
    graph = f"[0:v]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS,tpad=stop=-1:stop_mode=clone,"
    graph += f"trim=end_frame={frames}[v]"
    maps = ["-map", "[v]"]
    if "audio" in probe(src):
        graph += f";[0:a]atrim=start={start / fps:.6f}:end={end / fps:.6f},asetpts=PTS-STARTPTS,"
        graph += f"apad=whole_dur={frames / fps:.6f}[a]"
        maps += ["-map", "[a]", "-c:a", "aac", "-ar", "48000", "-ac", "2"]
    ffmpeg("-i", str(src), "-filter_complex", graph, *maps, "-c:v", "libx264", "-crf", "15", "-r", str(fps), str(dst))


def parse_scene_times(log: str, fps: int) -> list[int]:
    return sorted({round(float(t) * fps) for t in re.findall(r"pts_time:([0-9.]+)", log)})


def detect_cuts(path: Path, fps: int, threshold: float) -> list[int]:
    select = f"select='gt(scene,{threshold})',showinfo"
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-an", "-vf", select, "-f", "null", "-"]
    return parse_scene_times(subprocess.run(command, check=True, capture_output=True, text=True).stderr, fps)


def decode_audio(path: Path, sample_rate: int) -> np.ndarray:
    if "audio" not in probe(path):
        return np.zeros((2, 0), np.float32)
    pcm = ffmpeg("-i", str(path), "-vn", "-ac", "2", "-ar", str(sample_rate), "-f", "f32le", "-")
    return np.frombuffer(pcm, np.float32).reshape(-1, 2).T


def crossfade_samples(plan: dict, piece: dict, sample_rate: int) -> int:
    if not piece["crossfade"]:
        return 0
    hard_cut = plan["hops"][piece["hop"]]["parent"] is None
    return round((HARD_CUT_CROSSFADE_SECONDS if hard_cut else CROSSFADE_SECONDS) * sample_rate)


def film_audio(plan: dict, pieces: list[dict], clips: list[Path], sample_rate: int) -> np.ndarray:
    fades = [crossfade_samples(plan, piece, sample_rate) for piece in pieces]
    total = round(plan["film_frames"] / plan["geometry"]["fps"] * sample_rate)
    film = np.zeros((2, total + max(fades, default=0)), np.float32)
    for j, (piece, clip) in enumerate(zip(pieces, clips)):
        start, end = (round(t * sample_rate) for t in piece["audio"])
        offset = round(piece["audio_offset"] * sample_rate)
        length = end - start + (fades[j + 1] if j + 1 < len(pieces) else 0)
        pcm = decode_audio(clip, sample_rate)[:, offset : offset + length]
        pcm = np.pad(pcm, ((0, 0), (0, length - pcm.shape[1])))
        fade = fades[j]
        if fade:
            ramp = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)
            pcm[:, :fade] = film[:, start : start + fade] * (1 - ramp) + pcm[:, :fade] * ramp
        film[:, start : start + length] = pcm
    return film[:, :total]


def write_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(pcm.shape[0])
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").T.tobytes())


def splice(out_dir: Path) -> Path:
    manifest = load_manifest(out_dir)
    unmade = unmade_hops(manifest)
    if unmade:
        raise ValueError(f"no up-to-date clip for hop {', '.join(map(str, unmade))}: finish the film with run --resume")
    plan = manifest["plan"]
    pieces = planner.splice_pieces(plan, planner.Geometry(**manifest["geometry"]))
    clips = [out_dir / manifest["hops"][piece["hop"]]["file"] for piece in pieces]
    sample_rate = int(probe(clips[0]).get("audio", {}).get("sample_rate", 48000))
    wav = out_dir / "film.wav"
    inputs = [arg for clip in clips for arg in ("-i", str(clip))]
    graph = ";".join(
        f"[{j}:v]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS[v{j}]"
        for j, (a, b) in enumerate(piece["frames"] for piece in pieces)
    )
    graph += ";" + "".join(f"[v{j}]" for j in range(len(pieces))) + f"concat=n={len(pieces)}:v=1:a=0[v]"
    film = out_dir / manifest["film"]
    partial = film.with_name(f"{film.stem}.partial{film.suffix}")
    fps = plan["geometry"]["fps"]
    video = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(fps)]
    audio = ["-c:a", "aac", "-b:a", "192k"]
    maps = ["-filter_complex", graph, "-map", "[v]", "-map", f"{len(pieces)}:a"]
    try:
        write_wav(wav, film_audio(plan, pieces, clips, sample_rate), sample_rate)
        ffmpeg(*inputs, "-i", str(wav), *maps, *video, *audio, str(partial))
        frames = video_frames(partial)
        if frames != plan["film_frames"]:
            raise RuntimeError(f"{film} has {frames} frames, the plan has {plan['film_frames']}")
        partial.replace(film)
    finally:
        wav.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    return film


def unmade_hops(manifest: dict) -> list[int]:
    entries, unmade = manifest["hops"], []
    for index, entry in enumerate(entries):
        parent = manifest["plan"]["hops"][index]["parent"]
        current = (
            parent is None
            or entry.get("continue_from") == entries[parent].get("video_id")
            or entries[parent].get("continue_into") == entry.get("video_id")
        )
        if not entry.get("file") or parent in unmade or not current:
            unmade.append(index)
    return unmade


def load_manifest(out_dir: Path) -> dict:
    return json.loads((out_dir / "manifest.json").read_text())


def save_manifest(out_dir: Path, manifest: dict) -> None:
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    tmp.replace(out_dir / "manifest.json")


def find_continuation(capabilities: dict) -> dict | None:
    for model in capabilities.get("models", []):
        for profile in model.get("operations", {}).get("video_generation", {}).get("profiles", []):
            for route in profile.get("routes", []):
                block = route.get("request", {}).get("continuation")
                if route.get("path") == "/v1/videos" and block is not None:
                    return block
    return None


def server_geometry(base_url: str) -> planner.Geometry:
    try:
        response = requests.get(f"{base_url}/v1/omni/capabilities", timeout=30)
    except requests.RequestException as exc:
        raise RuntimeError(f"cannot read {base_url}/v1/omni/capabilities: {exc}") from None
    block = None
    if response.status_code != 404:
        if not response.ok:
            raise RuntimeError(f"GET /v1/omni/capabilities returned {response.status_code}: {response.text}")
        block = find_continuation(response.json())
    if block is None:
        print("no declared continuation geometry: using the built-in MiniMax H3 geometry", file=sys.stderr)
        return planner.Geometry()
    return planner.Geometry.from_capabilities(block)


def submit(base_url: str, fields: dict, files: list[Path]) -> str:
    with contextlib.ExitStack() as stack:
        parts: list[tuple[str, tuple]] = [(key, (None, value)) for key, value in fields.items()]
        parts += [
            (
                "input_references",
                (path.name, stack.enter_context(path.open("rb")), mimetypes.guess_type(path.name)[0] or "video/mp4"),
            )
            for path in files
        ]
        response = requests.post(f"{base_url}/v1/videos", files=parts, timeout=600)
    if response.status_code >= 400:
        error = RequestRefusedError if response.status_code < 500 else RuntimeError
        raise error(f"POST /v1/videos returned {response.status_code}: {response.text}")
    return response.json()["id"]


def wait(base_url: str, video_id: str, poll_seconds: float, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while True:
        response = requests.get(f"{base_url}/v1/videos/{video_id}", timeout=60)
        try:
            job = response.json()
        except ValueError:
            response.raise_for_status()
            raise
        if job.get("status") == "failed":
            error = job.get("error") or {}
            code = error.get("code")
            refused = isinstance(code, int) and 400 <= code < 500
            raise (RequestRefusedError if refused else RuntimeError)(
                f"{video_id} failed ({code}): {error.get('message')}"
            )
        response.raise_for_status()
        status = job.get("status")
        if status == "completed":
            return
        if status not in ("queued", "in_progress"):
            raise RuntimeError(f"{video_id} has an unknown status: {status!r}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"{video_id} is still {status} after {timeout:g} s")
        time.sleep(poll_seconds)


def download(base_url: str, video_id: str, path: Path) -> None:
    with requests.get(f"{base_url}/v1/videos/{video_id}/content", stream=True, timeout=600) as response:
        response.raise_for_status()
        with path.open("wb") as out:
            for chunk in response.iter_content(1 << 20):
                out.write(chunk)


def reference_slice(out_dir: Path, manifest: dict, index: int) -> Path:
    plan, request = manifest["plan"], manifest["request"]
    path = out_dir / "refs" / f"hop_{index:03d}.mp4"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        partial = path.with_name(f"{path.stem}.partial.mp4")
        start, end = planner.reference_span(plan, index, request["reference_frames"])
        frames = plan["hops"][index]["reference"]["frames"]
        cut_reference(out_dir / request["reference"], partial, start, end, frames, plan["geometry"]["fps"])
        partial.replace(path)
    size = path.stat().st_size
    if size > MAX_REFERENCE_VIDEO_BYTES:
        raise ValueError(
            f"{path} is {size / 2**20:.1f} MiB, over the server's {MAX_REFERENCE_VIDEO_BYTES >> 20} MiB reference "
            "video limit: scale the reference video down and run again in a new --out-dir"
        )
    return path


def missing_source(message: str, extra: dict) -> tuple[str, str] | None:
    for key in ("continue_from", "continue_into"):
        source = extra.get(key)
        if isinstance(source, str) and (
            f"{key} video {source!r} is unknown" in message or f"no cached latents for {key}={source!r}" in message
        ):
            return key, source
    return None


def generate(
    out_dir: Path,
    manifest: dict,
    index: int,
    args: argparse.Namespace,
    *,
    reroll: int,
    prompt: str | None,
    regenerate: bool,
    window: int | None = None,
    resume: str = "run --resume",
) -> dict:
    plan, request = manifest["plan"], manifest["request"]
    hop = plan["hops"][index]
    fps = plan["geometry"]["fps"]
    video_ids = [entry.get("video_id") for entry in manifest["hops"]]
    body = planner.hop_request(
        plan,
        index,
        video_ids,
        reroll=reroll,
        prompt=prompt,
        regenerate=regenerate,
        window=window,
        continue_into=manifest["geometry"]["continue_into"],
    )
    files = [] if hop["reference"] is None else [reference_slice(out_dir, manifest, index)]
    extra = request["extra_params"]
    if extra.get("task") == "fl2va" and index:
        extra = {**extra, "task": "t2va"}
    else:
        files += [Path(image) for image in request["images"]]
    fields = {
        **request["fields"],
        "prompt": body["prompt"],
        "num_frames": str(body["num_frames"]),
        "fps": str(fps),
        "seed": str(body["seed"]),
        "extra_params": json.dumps({**extra, **body["extra_params"]}),
    }
    pending = manifest["hops"][index].get("pending")
    entry = {key: value for key, value in manifest["hops"][index].items() if key != "pending"}
    job = {"base_url": manifest["base_url"], "fields": fields}
    try:
        if pending is not None and {key: pending[key] for key in job} == job:
            video_id = pending["video_id"]
        else:
            video_id = submit(manifest["base_url"], fields, files)
            manifest["hops"][index] = {**entry, "pending": {"video_id": video_id, **job}}
            save_manifest(out_dir, manifest)
        print(f"hop {index}: {video_id} ({body['num_frames']} frames, seed {body['seed']})", flush=True)
        try:
            wait(manifest["base_url"], video_id, args.poll_seconds, args.timeout)
        except BaseException as exc:
            gone = isinstance(exc, requests.HTTPError) and getattr(exc.response, "status_code", None) == 404
            if not gone and isinstance(exc, (TimeoutError, KeyboardInterrupt, requests.RequestException)):
                print(
                    f"{video_id} keeps running: {resume} waits for it instead of submitting it again", file=sys.stderr
                )
            else:
                manifest["hops"][index] = entry
                save_manifest(out_dir, manifest)
            raise
    except RequestRefusedError as exc:
        missing = missing_source(str(exc), body["extra_params"])
        if missing is not None:
            key, source = missing
            owner = video_ids.index(source) if source in video_ids else None
            start = index if key == "continue_into" else owner
            where = "" if owner is None else f", the clip of hop {owner},"
            how = "" if start is None else f"; regenerate from hop {start} with regen --hop {start} --onward"
            first = start
            while first is not None and plan["hops"][first]["parent"] is not None:
                first = plan["hops"][first]["parent"]
            if first != start:
                how += f" (from hop {first}, the shot's first hop, if hop {start}'s own source is gone too)"
            raise RuntimeError(
                f"{exc}\nthe server holds no completed {source}{where} because its latents expired, were evicted "
                f"or deleted, or are not finished{how}"
            ) from None
        if "continue_into" in body["extra_params"]:
            raise RuntimeError(f"{exc}\nthe server refused continue_into: regenerate with --onward instead") from None
        raise
    name = f"hop_{index:03d}_r{reroll}.mp4"
    download(manifest["base_url"], video_id, out_dir / name)
    frames, expected = video_frames(out_dir / name), planner.clip_frames(plan, index)
    if frames != expected:
        hint = ""
        if body["extra_params"].get("continue_return_overlap") and frames == hop["num_frames"]:
            hint = "; the server trimmed the overlap, so plan this film with --no-return-overlap"
        raise RuntimeError(f"hop {index}: {video_id} returned {frames} frames, the plan expects {expected}{hint}")
    manifest["hops"][index] = entry
    sources = {
        key: body["extra_params"][key] for key in ("continue_from", "continue_into") if key in body["extra_params"]
    }
    return {"video_id": video_id, "file": name, "reroll": reroll, "prompt": body["prompt"], **sources}


def replaced(old: dict, new: dict) -> dict:
    if old.get("file"):
        new["history"] = [*old.get("history", []), {key: old[key] for key in ("video_id", "file", "reroll", "prompt")}]
    return new


def job_task(args: argparse.Namespace) -> str:
    if args.task:
        return args.task
    if args.reference_video:
        return "ref2va"
    return "fl2va" if getattr(args, "image", None) else "t2va"


def check_first_frame(plan: dict, request: dict) -> None:
    extra = request["extra_params"]
    if extra.get("task") != "fl2va" or len(plan["hops"]) == 1:
        return
    if len(request["images"]) != 1 or {"frame_index", "frame_indices"} & set(extra):
        raise ValueError("an FL2VA plan of several hops takes one first-frame image; later hops continue as T2VA")
    later_shot = any(hop["parent"] is None for hop in plan["hops"][1:])
    sized = {"width", "height"} <= set(request["fields"])
    if not sized and (later_shot or "aspect_ratio" in {**request["fields"], **extra}):
        raise ValueError(
            "an FL2VA plan of several hops needs --size when it has a later shot or an aspect_ratio: "
            "those T2VA hops may not get the canvas of the first frame"
        )


def make_plan(args: argparse.Namespace, work: Path, geometry: planner.Geometry) -> tuple[dict, Path | None, int | None]:
    fps = geometry.fps
    reference = None
    reference_frames = None
    if args.reference_video:
        reference = work / "reference.mp4"
        reference_frames = normalize_reference(Path(args.reference_video), reference, fps)
    segments = None
    if args.storyboard:
        storyboard = json.loads(Path(args.storyboard).read_text())
        if storyboard.get("type") != "segments" or not isinstance(storyboard.get("segments"), list):
            raise ValueError('the storyboard must be {"type": "segments", "segments": [{"duration", "prompt"}, ...]}')
        segments = storyboard["segments"]
    frames = args.frames
    if frames is None and args.duration is not None:
        frames = round(args.duration * fps)
    if frames is None and segments is None:
        frames = reference_frames
    cuts = [int(c) for c in args.cuts.split(",")] if args.cuts else []
    if args.detect_cuts:
        if reference is None:
            raise ValueError("--detect-cuts needs --reference-video")
        cuts += detect_cuts(reference, fps, args.cut_threshold)
    prompt = Path(args.prompt_file).read_text() if args.prompt_file else args.prompt or ""
    plan = planner.plan(
        frames,
        prompt=prompt,
        segments=segments,
        cuts=cuts,
        reference_frames=reference_frames,
        task=job_task(args),
        split=args.split,
        hop_logic=args.hop_logic,
        hop_frames=args.hop_frames,
        hops=[int(h) for h in args.hops.split(",")] if args.hops else None,
        cut_mode=args.cut_mode,
        overlap_frames=args.overlap_frames,
        pin_head=args.pin_head,
        connect_point=args.connect_point,
        return_overlap=not args.no_return_overlap,
        seed=args.seed,
        seed_stride=args.seed_stride,
        opening=args.opening or "",
        geometry=geometry,
    )
    return plan, reference, reference_frames


def aspect_ratio(width: int, height: int) -> str:
    return min(ASPECT_RATIOS, key=lambda name: abs(math.log(width / height / ASPECT_RATIOS[name])))


def request_template(args: argparse.Namespace) -> dict:
    extra = json.loads(args.extra_params) if args.extra_params else {}
    if not isinstance(extra, dict):
        raise ValueError("--extra-params must be a JSON object")
    clash = sorted(set(extra) & set(RESERVED_EXTRA))
    if clash:
        raise ValueError(f"--extra-params may not set {', '.join(clash)}: the planner owns them")
    extra["task"] = job_task(args)
    extra.setdefault("video_codec_options", LOSSLESS_CLIPS)
    fields = {}
    for field in args.field:
        key, sep, value = field.partition("=")
        if not key or not sep:
            raise ValueError(f"--field takes KEY=VALUE, got {field!r}")
        fields[key] = value
    clash = sorted(set(fields) & set(RESERVED_FIELDS))
    if clash:
        raise ValueError(f"--field may not set {', '.join(clash)}: the planner owns them")
    if args.size:
        fields["width"], fields["height"] = args.size.lower().split("x")
        if extra["task"] != "ref2va" and "aspect_ratio" not in {**fields, **extra}:
            fields["aspect_ratio"] = aspect_ratio(int(fields["width"]), int(fields["height"]))
    return {"fields": fields, "extra_params": extra, "images": [str(Path(image).resolve()) for image in args.image]}


def cmd_plan(args: argparse.Namespace) -> None:
    geometry = server_geometry(args.base_url.rstrip("/")) if args.base_url else planner.Geometry()
    with tempfile.TemporaryDirectory() as work:
        plan = make_plan(args, Path(work), geometry)[0]
    print(json.dumps(plan, indent=1))


def cmd_run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    if args.resume:
        manifest = load_manifest(out_dir)
        if args.base_url:
            manifest["base_url"] = args.base_url.rstrip("/")
            save_manifest(out_dir, manifest)
    elif (out_dir / "manifest.json").exists():
        raise SystemExit(f"{out_dir / 'manifest.json'} exists: pass --resume or use another --out-dir")
    else:
        request = request_template(args)
        base_url = (args.base_url or DEFAULT_BASE_URL).rstrip("/")
        geometry = server_geometry(base_url)
        out_dir.mkdir(parents=True, exist_ok=True)
        plan, reference, reference_frames = make_plan(args, out_dir, geometry)
        check_first_frame(plan, request)
        for warning in plan["warnings"]:
            print(f"warning: {warning}", file=sys.stderr)
        request["reference"] = reference.name if reference else None
        request["reference_frames"] = reference_frames
        manifest = {
            "base_url": base_url,
            "geometry": dataclasses.asdict(geometry),
            "plan": plan,
            "request": request,
            "hops": [{} for _ in plan["hops"]],
            "film": "film.mp4",
        }
        save_manifest(out_dir, manifest)
    for index, hop in enumerate(manifest["plan"]["hops"]):
        if hop["reference"] is not None:
            reference_slice(out_dir, manifest, index)
    for index in range(len(manifest["hops"])):
        if index in unmade_hops(manifest):
            old = manifest["hops"][index]
            new = generate(
                out_dir, manifest, index, args, reroll=next_reroll(old), prompt=old.get("prompt"), regenerate=False
            )
            manifest["hops"][index] = replaced(old, new)
            save_manifest(out_dir, manifest)
    print(splice(out_dir))


def next_reroll(entry: dict) -> int:
    return max((entry.get("reroll", -1), *(old["reroll"] for old in entry.get("history", []))), default=-1) + 1


def cmd_regen(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    manifest = load_manifest(out_dir)
    if args.base_url:
        manifest["base_url"] = args.base_url.rstrip("/")
        save_manifest(out_dir, manifest)
    hops = manifest["plan"]["hops"]
    if not 0 <= args.hop < len(hops):
        raise ValueError(f"--hop {args.hop} is outside the plan's hops 0 to {len(hops) - 1}")
    if hops[args.hop]["parent"] in unmade_hops(manifest):
        raise ValueError(
            f"hop {args.hop} continues hop {hops[args.hop]['parent']}, which has no up-to-date clip: "
            "finish the film with run --resume first"
        )
    end = args.hop + 1
    while args.onward and end < len(hops) and hops[end]["parent"] == end - 1:
        end += 1
    missing = [index for index in range(args.hop, end) if not manifest["hops"][index].get("file")]
    if missing and (missing[0] == args.hop or not args.onward):
        raise ValueError(f"hop {missing[0]} has no clip yet: finish the film with run --resume first")
    made = manifest["hops"][args.hop]
    if args.reroll is not None and args.reroll in {made["reroll"], *(old["reroll"] for old in made.get("history", []))}:
        raise ValueError(f"hop {args.hop} already has a clip of re-roll {args.reroll}: pick another --reroll")
    for index in range(args.hop, end):
        old = manifest["hops"][index]
        first = index == args.hop
        new = generate(
            out_dir,
            manifest,
            index,
            args,
            reroll=args.reroll if first and args.reroll is not None else next_reroll(old),
            prompt=args.prompt if first and args.prompt is not None else old.get("prompt"),
            regenerate=not args.onward,
            window=args.window if first else None,
            resume="the same regen" if first else "run --resume",
        )
        manifest["hops"][index] = replaced(old, new)
        save_manifest(out_dir, manifest)
    unmade = unmade_hops(manifest)
    if unmade and not args.no_splice:
        hops_left = ", ".join(map(str, unmade))
        print(
            f"not spliced: no up-to-date clip for hop {hops_left}; finish the film with run --resume", file=sys.stderr
        )
    elif not args.no_splice:
        print(splice(out_dir))


def cmd_splice(args: argparse.Namespace) -> None:
    print(splice(Path(args.out_dir)))


def add_planner_args(parser: argparse.ArgumentParser) -> None:
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--frames", type=int, help="Film length in frames")
    length.add_argument("--duration", type=float, help="Film length in seconds")
    text = parser.add_mutually_exclusive_group()
    text.add_argument("--prompt", help="One prompt for every hop")
    text.add_argument("--prompt-file", help="Read the prompt for every hop from a file")
    parser.add_argument("--storyboard", help='JSON {"type": "segments", "segments": [{"duration", "prompt"}, ...]}')
    parser.add_argument("--cuts", help="Comma-separated cut frames")
    parser.add_argument("--reference-video", help="Reference video that drives the motion (sliced per hop)")
    parser.add_argument("--detect-cuts", action="store_true", help="Add the reference video's scene cuts")
    parser.add_argument("--cut-threshold", type=float, default=0.3, help="ffmpeg scene score for --detect-cuts")
    parser.add_argument(
        "--task",
        choices=("t2va", "fl2va", "ref2va"),
        help="Default: ref2va with --reference-video, fl2va with --image, else t2va",
    )
    parser.add_argument("--split", choices=planner.SPLIT, default="auto")
    parser.add_argument("--hop-logic", choices=planner.HOP_LOGIC, default="auto")
    parser.add_argument(
        "--hop-frames", type=int, help="Window of every hop (default 124 tracking, 175 FL2VA, else 277)"
    )
    parser.add_argument("--hops", help="Comma-separated window lengths for --hop-logic custom")
    parser.add_argument("--cut-mode", choices=planner.CUT_MODES, default="hard")
    parser.add_argument("--overlap-frames", type=int, help="Overlap of every hop (default: the server's, 22 for H3)")
    parser.add_argument("--pin-head", choices=planner.PINS, default="video")
    parser.add_argument("--connect-point", type=int, help="Overlap frame where hops are spliced (default overlap // 2)")
    parser.add_argument(
        "--no-return-overlap", action="store_true", help="Concatenate trimmed clips at the overlap end instead"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seed-stride", type=int, default=10007)
    parser.add_argument("--opening", help="Text added to the first hop's prompt only")


def add_server_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=3600.0, help="Seconds to wait for one hop")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plan, generate, regenerate and splice MiniMax H3 long videos")
    sub = parser.add_subparsers(dest="command", required=True)
    plan_cmd = sub.add_parser("plan", help="Print the hop plan as JSON; generates nothing")
    add_planner_args(plan_cmd)
    plan_cmd.add_argument("--base-url", help="Read the continuation geometry from this server")
    plan_cmd.set_defaults(func=cmd_plan)
    run = sub.add_parser("run", help="Generate every hop and splice the film")
    add_planner_args(run)
    add_server_args(run)
    run.add_argument(
        "--base-url", help=f"Server URL (default {DEFAULT_BASE_URL}); with --resume, replaces the manifest's"
    )
    run.add_argument("--out-dir", required=True)
    run.add_argument(
        "--resume",
        action="store_true",
        help="Make the hops an existing manifest lacks or that continue a replaced clip, waiting for recorded jobs",
    )
    run.add_argument(
        "--image", action="append", default=[], help="Ref2VA reference image for every hop, or the FL2VA first frame"
    )
    run.add_argument("--size", help="WIDTHxHEIGHT for every hop")
    run.add_argument("--field", action="append", default=[], help="Extra form field KEY=VALUE for every hop")
    run.add_argument("--extra-params", help="JSON object merged into every hop's extra_params")
    run.set_defaults(func=cmd_run)
    regen = sub.add_parser("regen", help="Regenerate one hop in place and splice again")
    add_server_args(regen)
    regen.add_argument("--out-dir", required=True)
    regen.add_argument("--base-url", help="Replaces the manifest's server URL")
    regen.add_argument("--hop", type=int, required=True)
    regen.add_argument("--prompt")
    regen.add_argument(
        "--reroll", type=int, help="Re-roll number (default: one past the highest re-roll the hop has used)"
    )
    regen.add_argument("--window", type=int, help="Refused unless it equals the hop's window")
    regen.add_argument(
        "--onward", action="store_true", help="Also regenerate every later hop of the shot, without continue_into"
    )
    regen.add_argument("--no-splice", action="store_true")
    regen.set_defaults(func=cmd_regen)
    splice_parser = sub.add_parser("splice", help="Splice the film again from the manifest")
    splice_parser.add_argument("--out-dir", required=True)
    splice_parser.set_defaults(func=cmd_splice)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr or ""
        raise SystemExit(f"error: {exc}\n{stderr.strip()[-2000:]}".strip()) from None
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from None


if __name__ == "__main__":
    main()
