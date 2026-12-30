# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise response.cancel and a new spoken or text-only reply on the same 5.5 WebSocket."""

import argparse
import asyncio
from pathlib import Path

from vllm_omni.clients.duplex import DuplexClient, EventCollector, read_pcm16_wav
from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config


async def probe(
    args: argparse.Namespace,
    tools: bool,
    *,
    modalities: tuple[str, ...] = ("text", "audio"),
) -> None:
    weather = {"type": "function", "name": "weather", "parameters": {"type": "object", "properties": {}}}
    config = create_duplex_session_config(
        modalities=modalities,
        temperature=0.0,
        max_output_tokens=8,
        instructions="Answer in detail, using at least three sentences.",
        extra_body={
            "force_listen_count": 2,
            "ls_speak_threshold": 0.0,
            **({"realtime_tools": [weather]} if tools else {}),
        },
    )
    seen = EventCollector()
    async with DuplexClient(args.url, model=args.model, config=config, reconnect=None) as client:
        events = client.events()

        async def until(kind: str):
            async for event in events:
                raw = event.raw
                seen.add(raw)
                if raw["type"] == "error":
                    raise RuntimeError(raw["error"])
                if raw["type"] == kind:
                    print(f"tools={tools} {kind} {raw['response'].get('status')}")
                    return raw["response"]
            raise AssertionError(f"Session ended before {kind}")

        async def ask(path: Path):
            await client.stream_pcm(read_pcm16_wav(path), chunk_ms=1000, realtime=False)
            await client.commit(create_response=False)

        async def interrupt():
            response = await until("response.created")
            await client.cancel_response(response["id"])

        await asyncio.gather(interrupt(), ask(args.question_wav))
        first = seen.response_ids[0]
        cancelled = await until("response.done")
        assert cancelled["id"] == first and cancelled["status"] == "cancelled", cancelled["status"]

        await ask(args.interrupt_wav)
        reply = await until("response.done")
        assert reply["id"] != first and reply["status"] == "completed", reply["status"]
        if "audio" in modalities:
            pcm = b"".join(seen.response_audio[reply["id"]])
            assert seen.output_sample_rate_hz == 24000 and any(pcm)
            print(f"tools={tools} cancelled={first} completed={reply['id']} samples={len(pcm) // 2}")
        else:
            text = seen.response_text(reply["id"]).strip()
            assert text, reply
            print(f"tools={tools} cancelled={first} completed={reply['id']} chars={len(text)}")
        await client.close()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8099/v1/realtime")
    parser.add_argument("--model", required=True)
    parser.add_argument("--question-wav", type=Path, required=True)
    parser.add_argument("--interrupt-wav", type=Path, required=True)
    args = parser.parse_args()
    for tools in (False, True):
        await asyncio.wait_for(probe(args, tools), timeout=55)


if __name__ == "__main__":
    asyncio.run(main())
