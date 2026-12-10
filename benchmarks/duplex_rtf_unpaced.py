# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Duplex with an input clock and no real-time pacing.

`stream_silence` sleeps `chunk_s` per unit, so the shipped duplex benchmark can
never measure an RTF below 1: the client feeds model time at 1.0x. Under
`clock: "input"` the session acknowledges each append, so the client may push
units as fast as the acks return. This drives the same request function but
paces on acknowledgements instead of the wall clock.
"""

import asyncio
import json
import os
import sys
import time

sys.path.insert(0, "/data/y00514534/wt-034")
os.environ["PYTHONPATH"] = "/data/y00514534/wt-034"

import aiohttp  # noqa: E402

import vllm_omni.benchmarks.patch.patch as patch_mod  # noqa: E402
from vllm_omni.benchmarks.patch.patch import (  # noqa: E402
    RequestFuncInput,
    async_request_openai_realtime_duplex,
)

MODEL = "/data/models/hub/models--openbmb--MiniCPM-o_4_5/snapshots/503e754207c94da6bb26850b4469f367c9ea3582"
ROOT = "/data/datasets/seed-tts-eval/en"
PORT = int(os.environ.get("PORT", "8191"))
N = int(os.environ.get("N", "4"))
CONC = int(os.environ.get("CONC", "1"))

_ORIGINAL = patch_mod._RealtimeTTSProbe.stream_silence


async def _stream_silence_unpaced(self, *, seconds: float, chunk_ms: int = 200, until=None):
    """Same units as the shipped version, but no real-time sleep."""
    assert self._client is not None
    fmt = self._client.config.input_audio
    chunk = bytes(max(fmt.byte_count(chunk_ms), fmt.bytes_per_sample))
    chunk_s = fmt.duration_ms(len(chunk)) / 1000.0
    streamed_s = 0.0
    while streamed_s < seconds and not (until is not None and until()):
        await self._client.append_audio(chunk, is_speech=False)
        streamed_s += chunk_s
        # Yield to the loop so acknowledgements can arrive, but do not
        # simulate capture time: the model is what we are measuring.
        await asyncio.sleep(0)
    return streamed_s


patch_mod._RealtimeTTSProbe.stream_silence = _stream_silence_unpaced


def rows(n):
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
    req.seed_tts_silence_seconds = float(os.environ.get("SILENCE_S", "60"))
    return await async_request_openai_realtime_duplex(req, session)


async def main():
    texts = rows(N)
    sem = asyncio.Semaphore(CONC)
    results = []
    t0 = time.monotonic()

    async with aiohttp.ClientSession() as session:

        async def task(text):
            async with sem:
                try:
                    out = await asyncio.wait_for(one(text, session), timeout=300)
                    results.append(
                        {
                            "ok": bool(getattr(out, "success", False)),
                            "rtf": getattr(out, "audio_rtf", None),
                            "ttfp": getattr(out, "audio_ttfp", None),
                            "audio_s": getattr(out, "audio_duration", None),
                            "err": (getattr(out, "error", "") or "")[:200],
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    results.append({"ok": False, "err": f"{type(exc).__name__}: {exc}"[:200]})

        await asyncio.gather(*(task(t) for t in texts))

    wall = time.monotonic() - t0
    ok = [r for r in results if r["ok"]]
    rtfs = [r["rtf"] for r in ok if r.get("rtf")]
    audio = sum(r["audio_s"] or 0 for r in ok)

    def pct(v, q):
        if not v:
            return None
        sx = sorted(v)
        return sx[min(len(sx) - 1, int(len(sx) * q))]

    print(
        "SUMMARY "
        + json.dumps(
            {
                "mode": "input-clock-unpaced",
                "n": len(texts),
                "ok": len(ok),
                "concurrency": CONC,
                "rtf_mean": round(sum(rtfs) / len(rtfs), 4) if rtfs else None,
                "rtf_p50": round(pct(rtfs, 0.5), 4) if rtfs else None,
                "rtf_p95": round(pct(rtfs, 0.95), 4) if rtfs else None,
                "ttfp_p50": round(pct([r["ttfp"] for r in ok if r.get("ttfp")], 0.5), 3) or None,
                "audio_s": round(audio, 2),
                "wall_s": round(wall, 2),
                "frames_per_s": round(audio * 25 / wall, 1) if wall else None,
            }
        )
    )
    failed = [r for r in results if not r["ok"]]
    if failed:
        print("FIRST_FAIL " + json.dumps(failed[0]))


asyncio.run(main())
