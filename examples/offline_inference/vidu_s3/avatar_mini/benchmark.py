# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Input and media checks for the Avatar Mini streaming benchmark."""

import json
import os
import subprocess
import wave
from fractions import Fraction
from pathlib import Path

CASES = {"smoke": (25, "384"), "long": (241, "512"), "official-full": (721, "512")}


def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def read_json(path):
    return json.loads(path.read_text())


def check_inputs(root, assets, frames, variant="mini"):
    required = [
        root / name for name in (
            "model_index.json", "lightvae/decoder.safetensors", "audio_vae/config.json",
            "audio_vae/model.safetensors", "local/video_vae/Wan2.2_VAE.pth",
            "local/wav2vec/config.json", "local/wav2vec/preprocessor_config.json",
            "local/wav2vec/model.safetensors", "local/text_encoder/config.json",
            "local/text_encoder/tokenizer_config.json", "local/text_encoder/tokenizer.json",
        )
    ]
    for folder, kind in (
        (root / f"avatar-{variant}/backbone/quantized", variant),
        (root / "refiner/avatar/quantized", "refiner"),
    ):
        manifest = read_json(folder / "export_manifest.json")
        config = read_json(folder / "config.json")
        index = read_json(folder / "model.safetensors.index.json")["weight_map"]
        shards = set(manifest["shards"])
        if not shards or shards != set(index.values()):
            raise ValueError(f"Shard index does not match the manifest: {folder}")
        precision = "w4a8" if kind == "pro" else "int8"
        if manifest["kind"] != kind or any(
            row["task"] != "avatar" or row.get("precision", row.get("gemm_backend")) != precision
            for row in (manifest, config)
        ):
            raise ValueError(f"Expected the Avatar {kind} {precision} export: {folder}")
        required.extend(folder / name for name in shards)
    text = root / "local/text_encoder"
    text_index = read_json(text / "model.safetensors.index.json")["weight_map"]
    shards = {name for key, name in text_index.items() if key.removeprefix("model.").startswith("encoder.")}
    if not shards:
        raise ValueError(f"No T5Gemma encoder tensors in {text}")
    required.extend(text / name for name in shards)
    image, audio, prompt_path = (assets / f"avatar_example_{name}" for name in ("image.png", "audio.wav", "prompt.json"))
    required.extend((image, audio, prompt_path))
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    with wave.open(str(audio), "rb") as stream:
        if Fraction(stream.getnframes(), stream.getframerate()) < Fraction(frames - 1, 24):
            raise ValueError(f"Official audio does not cover {frames} frames")
    prompt = read_json(prompt_path)
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("Expected the official nonempty prompt timeline")
    return image, audio, json.dumps(prompt, ensure_ascii=False)


def verify_output(path, frames):
    env = {**os.environ}
    env["LD_LIBRARY_PATH"] = ":".join(
        part for part in env.get("LD_LIBRARY_PATH", "").split(":") if part and "/modules/ai-agent" not in part
    )
    result = subprocess.check_output(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries",
         "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,sample_rate",
         "-of", "json", str(path)], text=True, env=env,
    )
    streams = json.loads(result)["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    audio = next(s for s in streams if s["codec_type"] == "audio")
    if (
        video["codec_name"] != "h264" or int(video["nb_read_frames"]) != frames
        or Fraction(video["avg_frame_rate"]) != 24
        or audio["codec_name"] != "aac" or int(audio["sample_rate"]) != 48000
    ):
        raise ValueError(f"Unexpected Avatar media format: {streams}")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
        env=env, check=True,
    )
    return streams
