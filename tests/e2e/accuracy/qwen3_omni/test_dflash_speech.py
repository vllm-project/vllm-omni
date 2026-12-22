# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Weekly regression for committed Thinker spans reaching the Talker under DFlash."""

import base64
import io
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import imageio_ffmpeg
import numpy as np
import pytest
import soundfile as sf
import yaml
from prometheus_client.parser import text_string_to_metric_families

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServer
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.benchmarks.data_modules.daily_omni_dataset import ensure_daily_omni_hub_videos_dir
from vllm_omni.platforms import current_omni_platform

_MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
_DRAFT = "yuekai/qwen3_omni_30b_a3b_instruct_dflash_block8"
# Fixed Daily-Omni video IDs and offsets in seconds, shared with the regression reproducer.
_CLIPS = [
    ("Fibq4aA-GVc", 40),
    ("Pf1hNFndi60", 50),
    ("3RZlNwEv3XI", 0),
    ("0AkRWunFZPk", 20),
    ("FYqSATdr62Q", 35),
    ("0crG6jzAUpE", 0),
    ("OCTekmo_szs", 35),
    ("4V6G0qYVoBg", 35),
    ("S1nUMsPC1-0", 25),
    ("SRqr72NAIP8", 20),
    ("HeEyJo838PA", 0),
    ("ZIptSTddEco", 20),
    ("3Ev_k__U3Io", 5),
    ("SB4NLADmT_k", 50),
    ("3m29MQ-qPfg", 15),
    ("04xLK7R5wNA", 15),
]
_PROMPT = (
    "Watch the video and listen to the audio carefully. Provide a detailed narration of the scene, "
    "including the environment, people, actions, objects, spoken content and background sounds. "
    "Describe events in chronological order and explain how the visual and audio information relate "
    "to each other. Write approximately 200-300 words in natural, continuous sentences suitable for "
    "spoken narration. Do not invent details that are not present."
)


def _clip(root: Path, video_id: str, start: int, tmp_path: Path) -> list[dict]:
    source = root / video_id
    video = tmp_path / f"{video_id}.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-ss",
            str(start),
            "-i",
            str(source / f"{video_id}_video.mp4"),
            "-t",
            "10",
            "-an",
            "-vf",
            "fps=1,scale=336:224:force_original_aspect_ratio=decrease,pad=336:224:(ow-iw)/2:(oh-ih)/2",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
        timeout=60,
    )
    samples, rate = sf.read(source / f"{video_id}_audio.wav", start=start * 16000, frames=160000, always_2d=True)
    assert rate == 16000 and len(samples) == 160000
    audio = io.BytesIO()
    sf.write(audio, samples.mean(axis=1), rate, format="WAV")
    content = []
    for kind, ext, data in (("video", "mp4", video.read_bytes()), ("audio", "wav", audio.getvalue())):
        url = f"data:{kind}/{ext};base64," + base64.b64encode(data).decode()
        content.append({"type": kind + "_url", kind + "_url": {"url": url}})
    return [*content, {"type": "text", "text": _PROMPT}]


def _spec_counts(client: httpx.Client) -> dict[str, float]:
    metrics = client.get("/metrics").raise_for_status().text
    return {
        sample.name: sample.value
        for family in text_string_to_metric_families(metrics)
        for sample in family.samples
        if sample.labels.get("stage") == "0"
        and sample.name in ("vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_accepted_tokens_total")
    }


def _stream(client: httpx.Client, content: list[dict], output: Path) -> tuple[str, bool]:
    body = dict(
        model=_MODEL,
        temperature=0,
        seed=42,
        stream=True,
        max_tokens=512,
        modalities=["text", "audio"],
        messages=[{"role": "user", "content": content}],
    )
    text, chunks = [], []
    overlap = False
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            event = json.loads(line[6:])
            assert "error" not in event, event
            for choice in event["choices"]:
                value = choice["delta"].get("content")
                if not value:
                    continue
                if event.get("modality") == "audio":
                    data, rate = sf.read(io.BytesIO(base64.b64decode(value)), dtype="float32")
                    if data.size:
                        chunks.append(data)
                else:
                    overlap |= bool(chunks)
                    text.append(value)
        else:
            pytest.fail(f"{output.stem}: missing stream terminator")
    assert text and len(chunks) > 1, (output.stem, len(text), len(chunks))
    pcm = np.concatenate(chunks)
    assert np.isfinite(pcm).all() and np.any(pcm), output.stem
    sf.write(output, pcm, rate)
    return "".join(text), overlap


def _check_wer(results: dict[Path, str]) -> None:
    import jiwer
    import whisper
    from scipy.signal import resample_poly
    from whisper.normalizers import EnglishTextNormalizer

    model = whisper.load_model("small", device="cpu" if current_omni_platform.is_npu() else "cuda")
    normalize = EnglishTextNormalizer()
    refs, hyps = [], []
    for path, text in results.items():
        samples, rate = sf.read(path, dtype="float32")
        transcript = model.transcribe(
            resample_poly(samples, 16000, rate),
            language="en",
            temperature=0,
            condition_on_previous_text=False,
            verbose=None,
        )
        refs.append(normalize(text))
        hyps.append(normalize(transcript["text"]))
        assert refs[-1], path.stem
    scores = {p.stem: jiwer.wer(r, h) for p, r, h in zip(results, refs, hyps, strict=True)}
    overall = jiwer.process_words(refs, hyps).wer
    print(f"DFlash speech WER: {overall:.2%}, per clip: {scores}")
    assert overall < 0.05 and max(scores.values()) <= 0.50, scores


@pytest.mark.slow
@pytest.mark.omni
@hardware_test(res={"cuda": ["H100", "B200"], "npu": "A3"}, num_cards={"cuda": 2, "npu": 3})
def test_qwen3_omni_dflash_resumable_speech_e2e(tmp_path):
    local = os.getenv("VLLM_DAILY_OMNI_VIDEO_DIR")
    root = Path(local) if local else ensure_daily_omni_hub_videos_dir("liarliar/Daily-Omni")
    clips = {tmp_path / f"{v}.wav": _clip(root, v, start, tmp_path) for v, start in _CLIPS}
    platform = current_omni_platform.device_name
    # Only CUDA colocates the downstream stages with the TP2 Thinker.
    stages: list[dict[str, object]] = [
        dict(
            stage_id=i,
            enable_prefix_caching=False,
            async_scheduling=False,
            max_num_seqs=4,
            enforce_eager=True,
        )
        for i in range(3)
    ]
    if platform == "cuda":
        for stage, fraction in zip(stages, (0.68, 0.25, 0.08), strict=True):
            stage["gpu_memory_utilization"] = fraction
    stages[0].update(
        devices="0,1",
        tensor_parallel_size=2,
        max_model_len=8192,
        mm_processor_cache_gb=0,
        speculative_config=dict(method="dflash", model=_DRAFT, num_speculative_tokens=4, enforce_eager=True),
    )
    config = tmp_path / "deploy.yaml"
    config.write_text(
        yaml.safe_dump(
            dict(
                base_config=str(get_deploy_config_path("qwen3_omni_moe.yaml")),
                session_mode="turn",
                async_chunk=True,
                platforms={platform: {"stages": stages}},
            )
        )
    )
    args = ["--deploy-config", str(config), "--trust-remote-code", "--stage-init-timeout", "1800"]
    results = {}
    with (
        OmniServer(_MODEL, args, startup_timeout=2400) as server,
        httpx.Client(base_url=f"http://{server.host}:{server.port}", timeout=600, trust_env=False) as client,
    ):
        paths = list(clips)
        for path in paths[:2]:
            _stream(client, clips[path], tmp_path / "warmup.wav")
        for concurrency, batch in [(1, paths[:8]), (4, paths[8:])]:
            before = _spec_counts(client)
            with ThreadPoolExecutor(concurrency) as pool:
                futures = {path: pool.submit(_stream, client, clips[path], path) for path in batch}
                overlap = False
                for path, future in futures.items():
                    results[path], interleaved = future.result()
                    overlap |= interleaved
            assert overlap, f"C{concurrency}: no text was streamed after the first audio chunk"
            after = _spec_counts(client)
            print(f"C{concurrency} speculative counters: {before} -> {after}")
            assert len(after) == 2 and all(after[k] > before[k] for k in after)
    # Load Whisper only after OmniServer has released the model workers.
    _check_wer(results)
