# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Duplex WER via the shipped request function, capturing audio from its probe.

`async_request_openai_realtime_duplex` already returns a settled turn (verified
6/6 on this host); it just does not hand back PCM. Patching `configure` records
the probe it builds, so the same `events.audio_bytes(response_id)` the function
uses internally is readable afterwards.
"""

import asyncio
import json
import os
import sys
import wave

sys.path.insert(0, "/data/y00514534/wt-034")
os.environ["PYTHONPATH"] = "/data/y00514534/wt-034"

import aiohttp  # noqa: E402
import jiwer  # noqa: E402

import vllm_omni.benchmarks.patch.patch as patch_mod  # noqa: E402
from vllm_omni.benchmarks.patch.patch import (  # noqa: E402
    RequestFuncInput,
    async_request_openai_realtime_duplex,
)

MODEL = "/data/models/hub/models--openbmb--MiniCPM-o-4_5/snapshots/503e754207c94da6bb26850b4469f367c9ea3582"
ROOT = "/data/datasets/seed-tts-eval/en"
PORT = 8191
N = int(os.environ.get("N", "6"))

Probe = patch_mod._RealtimeTTSProbe
_SEEN = []
_WM = None

_orig_configure = Probe.configure


async def _configure(self, *a, **kw):
    _SEEN.append(self)
    return await _orig_configure(self, *a, **kw)


async def _unpaced(self, *, seconds, chunk_ms=200, until=None):
    """Same silence units, no simulated capture time."""
    assert self._client is not None
    fmt = self._client.config.input_audio
    chunk = bytes(max(fmt.byte_count(chunk_ms), fmt.bytes_per_sample))
    cs = fmt.duration_ms(len(chunk)) / 1000.0
    s = 0.0
    while s < seconds and not (until is not None and until()):
        await self._client.append_audio(chunk, is_speech=False)
        s += cs
        await asyncio.sleep(0)
    return s


Probe.configure = _configure
Probe.stream_silence = _unpaced


def asr(pcm, rate):
    global _WM
    if _WM is None:
        import whisper

        _WM = whisper.load_model("base")
    path = f"/tmp/_dw3_{os.getpid()}.wav"
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return _WM.transcribe(path, language="en", fp16=False).get("text", "").strip()


def texts(n):
    out = []
    with open(f"{ROOT}/meta.lst", encoding="utf-8") as fh:
        for line in fh:
            p = line.strip().split("|")
            if len(p) >= 4:
                out.append(p[3])
            if len(out) >= n:
                break
    return out


async def one(text, session):
    _SEEN.clear()
    req = RequestFuncInput(
        model=MODEL,
        model_name=MODEL,
        prompt=text,
        api_url=f"http://127.0.0.1:{PORT}/v1/realtime",
        prompt_len=len(text),
        output_len=512,
    )
    req.seed_tts_speech_extra = {"clock": "input"}
    req.seed_tts_system_prompt = None
    req.seed_tts_turns = ()
    req.seed_tts_silence_seconds = 60.0
    out = await asyncio.wait_for(async_request_openai_realtime_duplex(req, session), timeout=300)
    if not getattr(out, "success", False):
        return {"text": text, "err": (getattr(out, "error", "") or "request failed")[:120]}
    if not _SEEN:
        return {"text": text, "err": "probe not captured"}
    events = _SEEN[-1].events
    ids = list(events.response_ids)
    if not ids:
        return {"text": text, "err": "no response ids"}
    pcm = events.audio_bytes(ids[-1])
    rate = events.output_sample_rate_hz
    if not pcm:
        return {"text": text, "err": "no audio bytes"}
    hyp = await asyncio.to_thread(asr, pcm, rate)
    return {
        "text": text,
        "hyp": hyp,
        "wer": round(jiwer.wer(text.lower(), hyp.lower()), 4),
        "audio_s": round(len(pcm) / 2 / rate, 2),
    }


async def main():
    items = texts(N)
    results = []
    async with aiohttp.ClientSession() as s:
        for t in items:
            try:
                results.append(await one(t, s))
            except Exception as exc:
                results.append({"text": t, "err": f"{type(exc).__name__}: {exc}"[:140]})
    ws = [r["wer"] for r in results if "wer" in r]
    print(
        "SUMMARY "
        + json.dumps(
            {
                "path": "duplex",
                "n": len(items),
                "scored": len(ws),
                "wer_mean": round(sum(ws) / len(ws), 4) if ws else None,
                "audio_s_mean": round(sum(r.get("audio_s", 0) for r in results) / max(1, len(results)), 2),
            }
        )
    )
    for r in results[:3]:
        print(json.dumps(r)[:240])


asyncio.run(main())
