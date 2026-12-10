# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""C1/C8 RTF and WER on the ref_audio voice-clone path.

This is the Seed-TTS convention: the reference utterance conditions the voice,
the target text is synthesized, and WER compares an ASR transcript against the
target text.
"""

import asyncio
import base64
import io
import json
import os
import time
import urllib.request
import wave

import jiwer

PORT = 8191
MODEL = "/data/models/hub/models--openbmb--MiniCPM-o-4_5/snapshots/503e754207c94da6bb26850b4469f367c9ea3582"
ROOT = "/data/datasets/seed-tts-eval/en"
CONC = int(os.environ.get("CONC", "1"))
N = int(os.environ.get("N", "8"))
WER = os.environ.get("WER", "0") == "1"
TAG = os.environ.get("TAG", "ref")


def rows(n):
    out = []
    with open(f"{ROOT}/meta.lst", encoding="utf-8") as fh:
        for line in fh:
            p = line.strip().split("|")
            if len(p) >= 4:
                out.append((p[1], p[2], p[3]))
            if len(out) >= n:
                break
    return out


def data_url(path):
    with open(path, "rb") as fh:
        return "data:audio/wav;base64," + base64.b64encode(fh.read()).decode()


def synth(ref_text, ref_wav, text):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "ref_audio": data_url(ref_wav),
        "ref_text": ref_text,
        "chat_template_kwargs": {"use_tts_template": True, "enable_thinking": False},
        "max_tokens": 2048,
        "temperature": 0,
        "modalities": ["text", "audio"],
        "stream": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    chunks, ttfa = [], None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            try:
                o = json.loads(p)
            except Exception:
                continue
            for c in o.get("choices") or []:
                cont = (c.get("delta") or {}).get("content") or ""
                if "UklGR" in cont:
                    if ttfa is None:
                        ttfa = time.monotonic() - t0
                    chunks.append(cont)
    gen = time.monotonic() - t0
    # Each streamed chunk carries its own WAV header, so measure and merge them
    # one by one. Concatenating first and opening once would report only the
    # first chunk's duration (0.84 s of a 2.5 s utterance).
    secs = 0.0
    pcm = bytearray()
    params = None
    for chunk in chunks:
        raw_b = base64.b64decode(chunk + "=" * (-len(chunk) % 4))
        try:
            with wave.open(io.BytesIO(raw_b)) as w:
                if params is None:
                    params = (w.getnchannels(), w.getsampwidth(), w.getframerate())
                secs += w.getnframes() / float(w.getframerate())
                pcm += w.readframes(w.getnframes())
        except Exception:
            secs += len(chunk) * 3 / 4 / 2 / 24000
    merged = b""
    if params and pcm:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setnchannels(params[0])
            out.setsampwidth(params[1])
            out.setframerate(params[2])
            out.writeframes(bytes(pcm))
        merged = buf.getvalue()
    return {"gen_s": gen, "audio_s": secs, "ttfa_s": ttfa, "wav": merged}


_WM = None


def asr(wav_bytes):
    global _WM
    if _WM is None:
        import whisper

        _WM = whisper.load_model("base")
    path = f"/tmp/_w_{os.getpid()}.wav"
    with wave.open(path, "wb") as out:
        src = wave.open(io.BytesIO(wav_bytes))
        out.setnchannels(src.getnchannels())
        out.setsampwidth(src.getsampwidth())
        out.setframerate(src.getframerate())
        out.writeframes(src.readframes(src.getnframes()))
    return _WM.transcribe(path, language="en", fp16=False).get("text", "").strip()


def one(args):
    ref_text, ref_rel, text = args
    r = synth(ref_text, f"{ROOT}/{ref_rel}", text)
    rec = {
        "text": text,
        "gen_s": round(r["gen_s"], 3),
        "audio_s": round(r["audio_s"], 3),
        "rtf": round(r["gen_s"] / r["audio_s"], 4) if r["audio_s"] else None,
        "ttfa_s": round(r["ttfa_s"], 3) if r["ttfa_s"] else None,
    }
    if WER and r["wav"]:
        hyp = asr(r["wav"])
        rec["hyp"] = hyp
        rec["wer"] = round(jiwer.wer(text.lower(), hyp.lower()), 4)
    return rec


async def main():
    items = rows(N)
    sem = asyncio.Semaphore(CONC)

    async def task(a):
        async with sem:
            return await asyncio.to_thread(one, a)

    t0 = time.monotonic()
    res = await asyncio.gather(*(task(a) for a in items))
    wall = time.monotonic() - t0

    ok = [r for r in res if r.get("rtf")]
    rtfs = [r["rtf"] for r in ok]
    ttfa = [r["ttfa_s"] for r in ok if r["ttfa_s"]]
    audio = sum(r["audio_s"] for r in ok)

    def pct(v, q):
        if not v:
            return None
        s = sorted(v)
        return s[min(len(s) - 1, int(len(s) * q))]

    out = {
        "tag": TAG,
        "concurrency": CONC,
        "n": len(items),
        "ok": len(ok),
        "rtf_mean": round(sum(rtfs) / len(rtfs), 4) if rtfs else None,
        "rtf_p50": round(pct(rtfs, 0.5), 4) if rtfs else None,
        "rtf_p95": round(pct(rtfs, 0.95), 4) if rtfs else None,
        "ttfa_p50": round(pct(ttfa, 0.5), 3) if ttfa else None,
        "audio_s": round(audio, 2),
        "wall_s": round(wall, 2),
        "frames_per_s": round(audio * 25 / wall, 1) if wall else None,
    }
    if WER:
        ws = [r["wer"] for r in ok if "wer" in r]
        out["wer_mean"] = round(sum(ws) / len(ws), 4) if ws else None
    print("SUMMARY " + json.dumps(out))
    with open(f"/data/y00514534/wt-034/ref_c{CONC}_{TAG}.json", "w") as fh:
        json.dump({"summary": out, "rows": res}, fh, indent=2)


asyncio.run(main())
