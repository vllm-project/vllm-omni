# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay microphone audio through AsyncOmni Thinker and the native streaming Talker."""

import argparse
import asyncio
import wave
from contextlib import aclosing
from pathlib import Path

import numpy as np
from transformers import AutoConfig, AutoTokenizer

import vllm_omni
from vllm_omni import AsyncOmni
from vllm_omni.model_executor.models.llada3_live.audio import SAMPLES
from vllm_omni.model_executor.models.llada3_live.session import ThinkerSession
from vllm_omni.model_executor.models.llada3_live.talker import LiveTalker


async def microphone(source, silence_blocks):
    # Pace playback so a fast offline Thinker cannot cancel an entire reply
    # before the first frame has had a chance to reach the playback device.
    while raw := source.readframes(SAMPLES):
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        yield np.pad(samples, (0, SAMPLES - len(samples))), ""
        await asyncio.sleep(0.4)
    for _ in range(silence_blocks):
        yield np.zeros(SAMPLES, dtype=np.float32), ""
        await asyncio.sleep(0.4)


async def main(args):
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Use a separate output file")
    path = args.root / "thinker"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    session = ThinkerSession(config, tokenizer, capacity=4096)
    deploy = Path(vllm_omni.__file__).parent / "deploy/llada3_live_thinker_only.yaml"
    with wave.open(str(args.input), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected 16 kHz mono PCM16 WAV")
        if args.thinker == "native":
            engine = AsyncOmni(model=str(path), deploy_config=str(deploy))
        else:
            from vllm_omni.model_executor.models.llada3_live.self_spec import CheckpointThinker

            engine = CheckpointThinker.from_pretrained(path, args.thinker)
        try:
            talker = LiveTalker.from_pretrained(args.root / "talker", device=args.talker_device)
            chunks = microphone(source, args.silence_blocks)
            with wave.open(str(args.output), "wb") as sink:
                sink.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                async with aclosing(talker.stream(engine, "speech", session, chunks)) as events:
                    async for event in events:
                        if event.pcm is not None:
                            sink.writeframesraw((np.clip(event.pcm, -1, 1) * 32767).astype("<i2").tobytes())
                        else:
                            print(event.epoch, event.state, event.text, flush=True)
        finally:
            if args.thinker == "native":
                engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--thinker", choices=("native", "ar", "self_spec"), default="native")
    parser.add_argument("--talker-device", default="cpu")
    parser.add_argument("--silence-blocks", type=int, default=8)
    asyncio.run(main(parser.parse_args()))
