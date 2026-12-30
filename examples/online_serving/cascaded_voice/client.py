# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay one voice turn against realtime ASR, Chat Completions and Omni TTS."""

import argparse
import asyncio
import json
import time
from contextlib import aclosing
from pathlib import Path

import httpx
import numpy as np

if __package__:
    from .audio_input import transcribe
    from .draft import Drafts
else:
    from audio_input import transcribe
    from draft import Drafts


def new_detector(args):
    from vllm_omni.engine.duplex.vad import SileroStreamingVAD, SileroVADBackendProvider, SileroVADConfig

    provider = SileroVADBackendProvider(model_path=args.vad_model)
    provider.get()
    return SileroStreamingVAD(
        SileroVADConfig(silence_duration_ms=args.endpoint_ms),
        backend_provider=provider,
    )


async def chat_phrases(http, url, request):
    pending = ""
    async with asyncio.timeout(60), http.stream("POST", url, json=request) as response:
        response.raise_for_status()
        if "text/event-stream" not in response.headers.get("content-type", ""):
            raise ValueError("Expected a streaming chat response")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                if pending.strip():
                    yield pending.strip()
                return
            packet = json.loads(data)
            if "error" in packet:
                raise RuntimeError(f"Chat failed: {packet['error']}")
            for choice in packet.get("choices", []):
                reason = choice.get("finish_reason")
                if reason in ("error", "content_filter", "tool_calls", "length"):
                    raise RuntimeError(f"Chat did not finish the spoken answer ({reason})")
                pending += choice["delta"].get("content") or ""
                for i in reversed(range(len(pending))):
                    if pending[i] in "!?。！？\n":
                        phrase, pending = pending[: i + 1].strip(), pending[i + 1 :]
                        if phrase:
                            yield phrase
                        break
    raise ValueError("Chat stream closed before [DONE]")


async def write_speech(http, args, phrase, out, timings):
    request = {
        "model": args.tts_model,
        "voice": args.voice,
        "input": phrase,
        "response_format": "pcm",
        "stream": True,
        "stream_format": "audio",
    }
    if args.language:
        request["language"] = args.language
    timings.setdefault("tts_submit_ms", time.monotonic())
    async with http.stream("POST", args.tts_url, json=request) as response:
        response.raise_for_status()
        mime = response.headers.get("content-type", "").partition(";")[0].lower()
        if mime not in {"audio/pcm", "application/octet-stream", "audio/raw", "audio/x-raw"}:
            raise ValueError(f"Expected raw PCM, received {mime}")
        if response.headers.get("X-Audio-Channels", "1") != "1":
            raise ValueError("Expected mono PCM from speech endpoint")
        carry = b""
        count = 0
        async for chunk in response.aiter_bytes():
            if not chunk:
                continue
            received = time.monotonic()
            timings.setdefault("first_pcm_ms", received)
            out.write(chunk)
            count += len(chunk)
            if "first_non_silent_pcm_ms" not in timings:
                buf = carry + chunk
                end = len(buf) & ~1
                samples = np.frombuffer(buf[:end], dtype="<i2")
                if np.any((samples >= 256) | (samples <= -256)):
                    timings["first_non_silent_pcm_ms"] = received
                carry = buf[end:]
        if not count or count % 2:
            raise ValueError("Empty or incomplete PCM from speech endpoint")


async def run(args, detector=None):
    if args.output.exists():
        raise FileExistsError(args.output)
    detector = new_detector(args) if detector is None else detector
    system = "Answer the user's question in the same language, in one short spoken sentence."

    def make_request(text):
        return {
            "model": args.chat_model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "stream": True,
            "temperature": 0,
            "seed": 7,
            "max_tokens": 48,
            **({"chat_template_kwargs": args.chat_template_kwargs} if args.chat_template_kwargs else {}),
        }

    timings = {}
    spoken = []
    async with httpx.AsyncClient(timeout=60) as http:

        def phrases(request):
            return chat_phrases(http, args.chat_url, request)

        drafts = Drafts(make_request, phrases, args.draft_after_ms, args.stable_ms)
        try:
            final, last_speech, endpoint = await transcribe(
                args.wav, args.asr_url, args.asr_model, detector, drafts.partial, drafts.frame, args.endpoint_ms
            )
            if not final.strip():
                raise ValueError("ASR returned an empty final transcript")
            out = args.output.open("xb")
            try:
                with out:
                    async with aclosing(drafts.commit(final)) as reply:
                        async for phrase in reply:
                            spoken.append(phrase)
                            await write_speech(http, args, phrase, out, timings)
            except BaseException:
                args.output.unlink(missing_ok=True)
                raise
        finally:
            await drafts.close()
    return {
        "final_text": final,
        "spoken": spoken,
        "started": drafts.started,
        "discarded": drafts.discarded,
        "reused": drafts.reused,
        "endpoint_ms_after_speech": round((endpoint - last_speech) * 1000, 1),
        **{
            key: round((timings[key] - last_speech) * 1000, 1) if key in timings else None
            for key in ("tts_submit_ms", "first_pcm_ms", "first_non_silent_pcm_ms")
        },
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="16 kHz mono PCM16 WAV")
    for service in ("asr", "chat", "tts"):
        parser.add_argument(f"--{service}-url", required=True)
        parser.add_argument(f"--{service}-model", required=True)
    parser.add_argument("--voice", required=True)
    parser.add_argument("--language", help="Optional speech endpoint language")
    parser.add_argument(
        "--output", type=Path, required=True, help="New file for mono s16le PCM at the TTS model's rate"
    )
    parser.add_argument(
        "--draft-after-ms", type=int, default=0, help="Start a draft during a pause, e.g. 200 (0 = off)"
    )
    parser.add_argument("--stable-ms", type=int, default=120, help="Minimum time since the last ASR change")
    parser.add_argument("--endpoint-ms", type=int, default=960, help="Silero silence required to commit the turn")
    parser.add_argument("--vad-model", required=True, help="Path to the pinned Silero ONNX file")
    parser.add_argument("--chat-template-kwargs", type=json.loads, default={})
    args = parser.parse_args(argv)
    if args.endpoint_ms <= 0 or not 0 <= args.draft_after_ms < args.endpoint_ms or args.stable_ms < 0:
        parser.error("Require 0 <= draft-after-ms < endpoint-ms and stable-ms >= 0")
    if not isinstance(args.chat_template_kwargs, dict):
        parser.error("--chat-template-kwargs must be a JSON object")
    return args


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run(parse_args())), ensure_ascii=False))
