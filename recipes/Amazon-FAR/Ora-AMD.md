# Ora single-step robot actions on AMD Instinct

## Summary

- Vendor: Amazon FAR
- Model: `Amazon-FAR/Ora-BF16`
- Task: robot policy, three camera images, proprioceptive state and an instruction to one `(5, 20)` bimanual end-effector action chunk
- Mode: offline, one observation per request
- Hardware: 1x AMD Instinct MI325X, single device, no interconnect
- Maintainer: Community

## When to use this recipe

Use it to run Ora's action head offline on one observation: build the prompt from
camera frames and state, generate the five action tokens with vLLM, and decode
them into motions. Ora-BF16 is a stock `Qwen3_5ForConditionalGeneration`
checkpoint, so vLLM's own Qwen3.5 implementation runs the model;
`vllm_omni.model_executor.models.ora` adds the prompt, the action-turn constraint
and the action decoder. Reasoning turns, multi-turn sessions with Ora's
selective attention eviction, and online serving are not covered yet
([#12957](https://github.com/vllm-project/vllm-omni/issues/12957)).

## Supported model contract

| Task | Entrypoint | Input | Output |
| --- | --- | --- | --- |
| Single-step action | `vllm.LLM` with `OraActionLogitsProcessor`, `OraPolicyIO` | 3 RGB images in the order `base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb` (trained at 540×960, 360×640, 360×640); a 20-dim state; one instruction | 5 action tokens decoded to a `(5, 20)` chunk: per arm 3 translation, 6 rot6d and 1 gripper value, relative to the measured end-effector pose |

Deployment profile: 1x MI325X, `bfloat16`, CUDA graphs on (default), batch 1 to 8.

An action turn must use `max_tokens=5` and `extra_args={"ora_action_turn": True}`;
other values are rejected at request admission. The action window holds 4096
token ids, more than the 1024 that `SamplingParams.allowed_token_ids` accepts on
Model Runner V2, which is why the constraint is a logits processor.

## References

- Model card: [Amazon-FAR/Ora-BF16](https://huggingface.co/Amazon-FAR/Ora-BF16)
- Official implementation: [amazon-far/Ora](https://github.com/amazon-far/Ora)
- Support table: [supported models](../../docs/models/supported_models.md)
- Issue: [#12957](https://github.com/vllm-project/vllm-omni/issues/12957)

## Hardware

- Accelerator model and per-device memory: AMD Instinct MI325X (`gfx942`), 256 GiB
- Number of devices: 1
- Device interconnect: none
- Qualification scope: runtime-qualified for the command below

## Software environment

| Component | Version |
| --- | --- |
| Image | `rocm/vllm-omni:cd8e04ebe5da7bce9113536ccd406e62798ef27a` |
| OS | Ubuntu 22.04.5 LTS |
| Python | 3.12.16 |
| vLLM | `0.35.0` |
| PyTorch | `2.13.0+rocm10.0.0` |
| Transformers | `5.22.0` |
| `Amazon-FAR/Ora-BF16` revision | `88b958391af7f29bcbbd166727d104d45391b713` |

## Command

Download the checkpoint to a local directory; the action decoder reads
`action_tokenizer.pt` and `norm_stats.json` from it.

```bash
hf download Amazon-FAR/Ora-BF16 --local-dir Ora-BF16
```

```python
from PIL import Image
import numpy as np
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from vllm_omni.model_executor.models.ora import OraPolicyIO


def main():
    ckpt = "Ora-BF16"
    io = OraPolicyIO(ckpt)
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    llm = LLM(
        model=ckpt,
        dtype="bfloat16",
        max_model_len=8192,
        limit_mm_per_prompt={"image": 3, "video": 0},
        logits_processors=["vllm_omni.model_executor.models.ora.action_logits:OraActionLogitsProcessor"],
    )
    images = [Image.open(p).convert("RGB") for p in ("base.jpg", "left_wrist.jpg", "right_wrist.jpg")]
    state = np.zeros(20, dtype=np.float32)  # measured state of the 20-dim embodiment
    params = SamplingParams(temperature=0.0, max_tokens=5, extra_args={"ora_action_turn": True})
    out = llm.generate(io.build_prompt(tokenizer, images, state, "Uncap the pen."), params)
    actions = io.decode_actions(out[0].outputs[0].token_ids)
    print(actions.shape, actions[:, [9, 19]].min(), actions[:, [9, 19]].max())


if __name__ == "__main__":
    main()
```

The `__main__` guard is required: the engine starts its worker with `spawn`.

## Verification

The script prints `(5, 20)` followed by the smallest and largest gripper value
(columns 9 and 19), both within `[0, 1]`.

## Qualification evidence

One bounded run on 1x MI325X, `bfloat16`, against the official adapter
(`amazon-far/Ora@851ec44`) driving HF transformers `Qwen3_5ForConditionalGeneration`
with greedy decoding restricted to the action window. Eight observations: three
images cropped from the official repository's `docs/media` to the trained camera
sizes, states drawn uniformly within the checkpoint's q01–q99, four instructions.

| Check | Result |
| --- | --- |
| Prompt token ids (1074–1078 tokens with image placeholders) | identical 8/8 |
| Decode of the same five tokens | bitwise equal to the official decoder |
| Greedy action tokens, compared up to the first divergence | 30/33 equal; the 3 divergences are at a reference top-2 log-prob gap of 0.0625 (one bf16 step) and pick the reference's second choice |

Observation to actions (prompt construction, image preprocessing, generation and
decoding), warm, second pass over the same 8 observations with prefix and
multimodal caches disabled:

| Path | Median | Min | Max |
| --- | --- | --- | --- |
| vLLM, batch 1 | 277.5 ms | 221.6 ms | 299.5 ms |
| HF transformers reference, batch 1 | 518.0 ms | 442.6 ms | 540.3 ms |
| vLLM, 8 observations in one call | 1494.9 ms wall | | |

The HF reference peaked at 18.3 GiB allocated. vLLM ran with
`gpu_memory_utilization=0.5`; its footprint is set by the KV cache budget.

## Notes

- Key flags: `logits_processors` above; `limit_mm_per_prompt={"image": 3}`.
- Known limitations: images above Ora's 2,097,152-pixel budget are not resized the way the official processor configuration does; the trained camera sizes are well below it. Only the action turn is supported; reasoning turns and episode memory come with later phases of #12957.

## Supported features

| Feature | Status on MI325X | Guide |
| --- | --- | --- |
| `bfloat16` | Tested | |
| Batched observations (8) | Tested | |
| Reasoning (`<think>`) turns | Not implemented | [#12957](https://github.com/vllm-project/vllm-omni/issues/12957) |
| Multi-turn episodes with attention eviction | Not implemented | [#12957](https://github.com/vllm-project/vllm-omni/issues/12957) |
| Online serving | Not implemented | |
