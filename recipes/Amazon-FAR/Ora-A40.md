# Ora robot sessions on NVIDIA A40

## Summary

- Vendor: Amazon FAR
- Model: `Amazon-FAR/Ora-BF16`
- Task: robot policy over a bounded episode; each control step appends one observation and returns one `(5, 20)` bimanual end-effector action chunk
- Mode: offline, one resumable request per robot
- Hardware: 1x NVIDIA A40, single device, no interconnect
- Maintainer: Community

## When to use this recipe

Use it to keep one Ora session open for an episode, so that a control step
computes only the new observation instead of the whole history. For a single
observation without history, use the [single-step recipe](Ora-AMD.md).

Nothing is evicted from the history. An episode therefore ends when the next
observation does not fit in `max_model_len`. Ora was trained with selective
attention eviction, so a session without it shows the model more history than
training did. The [evidence below](#qualification-evidence) compares a session
with a full re-prefill of its history. It does not cover policy quality.

## Supported model contract

| Task | Entrypoint | Input | Output |
| --- | --- | --- | --- |
| One control step | `OraSession.step` | 3 RGB images in the order `base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb`; a 20-dim state | `(5, 20)` action chunk, as in the [single-step recipe](Ora-AMD.md#supported-model-contract) |
| One episode | `OraEpisode`, `OraSession` on `AsyncLLM.generate` | one instruction, sent with the first observation | `OraEpisodeFullError` when the next observation does not fit; the session stays open until `close()` |

Once an observation is submitted, a step that fails or is cancelled ends the
session. An observation that is refused before that, such as one that does not
fit, changes nothing. A session runs one step at a time; cancel and await a
running step before closing.

## References

- Model card: [Amazon-FAR/Ora-BF16](https://huggingface.co/Amazon-FAR/Ora-BF16)
- Official implementation: [amazon-far/Ora](https://github.com/amazon-far/Ora)
- Support table: [supported models](../../docs/models/supported_models.md)
- Issue: [#12957](https://github.com/vllm-project/vllm-omni/issues/12957)

## Hardware

- Accelerator model and per-device memory: NVIDIA A40, 48 GB
- Number of devices: 1
- Device interconnect: none
- Qualification scope: runtime-qualified for the command below

## Software environment

| Component | Version |
| --- | --- |
| NVIDIA driver | 595.112.13 |
| Python | 3.12 |
| vLLM | `0.36.0` |
| PyTorch | `2.14.0+cu130` |
| Transformers | `5.25.1` |
| `Amazon-FAR/Ora-BF16` revision | `88b958391af7f29bcbbd166727d104d45391b713` |

## Command

```bash
hf download Amazon-FAR/Ora-BF16 --revision 88b958391af7f29bcbbd166727d104d45391b713 --local-dir Ora-BF16
```

```python
import asyncio

import numpy as np
from PIL import Image
from transformers import AutoImageProcessor
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM

from vllm_omni.model_executor.models.ora import OraPolicyIO
from vllm_omni.model_executor.models.ora.session import OraEpisode, OraEpisodeFullError, OraSession


async def main():
    ckpt = "Ora-BF16"
    llm = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=ckpt,
            dtype="bfloat16",
            max_model_len=131072,
            max_num_seqs=8,
            gpu_memory_utilization=0.92,
            enable_prefix_caching=False,
            limit_mm_per_prompt={"image": 3, "video": 0},
            logits_processors=["vllm_omni.model_executor.models.ora.action_logits:OraActionLogitsProcessor"],
        )
    )
    episode = OraEpisode(
        OraPolicyIO(ckpt),
        llm.get_tokenizer(),
        AutoImageProcessor.from_pretrained(ckpt),
        "Uncap the pen.",
        llm.model_config.max_model_len,
    )
    session = OraSession(llm.generate, episode, "robot-0")
    images = [Image.open(p).convert("RGB") for p in ("base.jpg", "left_wrist.jpg", "right_wrist.jpg")]
    state = np.zeros(20, dtype=np.float32)
    try:
        for _ in range(10):
            actions = await session.step(images, state)
            print(episode.num_steps, episode.num_tokens, actions.shape)
    except OraEpisodeFullError:
        print("episode full: reset the robot and open a new session")
    finally:
        await session.close()
        llm.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
```

The script sends the same images and a zero state ten times. On a robot, pass
each step's camera images and the measured 20-dim state.

### Number of sessions

A session that waits for its next observation keeps its KV cache and recurrent
state, and the engine does not preempt it. When waiting sessions fill the KV
cache, the next step waits without an error. `asyncio.timeout` around `step`
bounds that wait, and a timeout ends the session. Keep both of these true, with the
KV cache size that the engine logs at startup:

```text
sessions * max_model_len <= KV cache size in tokens
sessions <= max_num_seqs
```

Keep prefix caching and speculative decoding off. Speculative decoding can
compute past the fifth action token, which the recurrent state cannot undo.
Do not use the shared-memory multimodal processor cache: the engine cannot
resend those images after a preemption.

The engine process keeps every image of an open session in host memory. In the
run below it grew by about 5.7 MiB per step.

## Verification

The script prints ten lines. The token count grows by the same amount on every
line after the first, and each action chunk has shape `(5, 20)`.

## Qualification evidence

One run on 1x A40, `bfloat16`, CUDA graphs and async scheduling on, with images
cropped from the official repository's `docs/media` and synthetic states.

The command above ran as written. Its token count grew by 1,076 on each line:
1,072 tokens for a new observation and the 4 action tokens that the engine
already holds.

To compare a session with a full re-prefill, each turn's whole history was sent
as a fresh request that replays the session's five action tokens. `d` is the
largest log-probability difference for those tokens. The bound, 0.198, is twice
the difference between two fresh requests with different prefill chunk sizes,
fixed in an earlier run on vLLM 0.35.0.

| Session | Turns compared | `d` | Within the bound |
| --- | --- | --- | --- |
| One session, one turn preempted and recomputed | 24 | 0.087 | yes |
| Two interleaved sessions, beside a third whose step is cancelled | 16 | 0.137 | yes |

At 1 of the 200 token positions the fresh request ranks another token first, by
0.125, which is one `bfloat16` step. The session scores the two tokens equally
there. An earlier run on vLLM 0.35.0 had 3 such positions. Exact token equality
with a re-prefill is therefore not guaranteed at near ties.

In every uninterrupted turn the engine computed only the new tokens and four of
the five action tokens. After the cancelled step and the `close()` calls,
neither `AsyncLLM` nor the engine's scheduler held a request.

| Step | Time, with log-probabilities recorded |
| --- | --- |
| Session step, 1,078 to 25,826 tokens in context | 0.39 s to 0.50 s, one step at 1.59 s |
| Session step while another session also steps, up to 8,613 tokens in context | 0.53 s to 1.17 s |
| Session step that is preempted and recomputed, 13,990 tokens | 2.54 s |
| Full re-prefill, 25,826 tokens | 5.46 s |

These times do not meet a 7.5 Hz control loop on this GPU.

## Supported features

| Feature | Status on A40 | Guide |
| --- | --- | --- |
| `bfloat16` | Tested | |
| Several sessions at once | Tested with 2 | |
| Attention eviction | Not implemented | [#12957](https://github.com/vllm-project/vllm-omni/issues/12957) |
| Reasoning (`<think>`) turns in a session | Not implemented | [vllm#75149](https://github.com/vllm-project/vllm/issues/75149) |
| Online serving | Not implemented | |
