# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare checkpoint greedy decoding at equal AR prefixes, one JSON row per 400 ms."""

import argparse
import json
import time
import wave
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from vllm_omni.model_executor.models.llada3_live.self_spec import CheckpointThinker


@torch.inference_mode()
def compare(engine, tokenizer, path):
    spec = CheckpointThinker(engine.model)
    with wave.open(str(path), "rb") as src, engine.open(tokenizer, 4096) as ar, spec.open(tokenizer, 4096) as draft:
        if (src.getframerate(), src.getnchannels(), src.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected 16 kHz mono PCM16")
        if ar.prompt != draft.prompt:
            raise ValueError("Session prompts differ")
        while len(raw := src.readframes(6400)) == 12800:
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
            # Copy only committed state. Each session consumes identical audio.
            prefix = ar.cache.length
            draft.protocol.tags = deepcopy(ar.protocol.tags)
            draft.cache.length = prefix
            draft.cache.offset.copy_(ar.cache.offset)
            draft.cache.kv[:, :prefix].copy_(ar.cache.kv[:, :prefix])
            draft.cache.state.copy_(ar.cache.state)
            draft.cache.conv.copy_(ar.cache.conv)
            row = {"source": str(path), "prefix": prefix}
            for session in (ar, draft) if ar.audio.seen % 2 == 0 else (draft, ar):
                torch.accelerator.synchronize()
                start = time.perf_counter()
                result = session.step(samples)
                torch.accelerator.synchronize()
                elapsed = time.perf_counter() - start
                row[session.mode] = dict(
                    ms=elapsed * 1000,
                    state=result["state"],
                    ids=result["token_ids"],
                    length=result["cache_tokens"],
                    accepted=result["stats"]["accepted"],
                )
            if row["ar"]["ids"] == row["self_spec"]["ids"]:
                assert ar.cache.length == draft.cache.length
                n = ar.cache.length
                for name in ("conv", "state", "kv"):
                    a, b = getattr(ar.cache, name), getattr(draft.cache, name)
                    if name == "kv":
                        a, b = a[:, prefix:n], b[:, prefix:n]
                    row[name] = (a.float() - b.float()).abs().max().item()
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    path = args.root / "thinker"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    engine = CheckpointThinker.from_pretrained(path, "ar")
    engine.model.prepare_duplex_audio()
    for source in args.inputs:
        compare(engine, tokenizer, source)
