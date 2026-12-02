# Routed experts for Qwen3-Omni Thinker

The Qwen3-Omni Thinker can return the logical expert IDs it selected for
tokens processed during a text rollout. Enable capture when creating the
engine and read `result.outputs[0].routed_experts` from the finished Python completion.
Capture is disabled by default, in which case this field is `None`.

## Enable capture

This example uses the bundled single-stage Thinker profile with one GPU. Run
it in an async Python session. Capture requires prefix caching, which the
profile enables. Keep `hf_numerics` disabled because its router bypasses
expert-ID capture. See
[HF numerics for RL rollouts](../features/hf_numerics.md).

```python
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm_omni import AsyncOmni

engine = AsyncOmni(
    model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
    deploy_config="qwen3_omni_moe_thinking.yaml",
    stage_overrides={"0": {"devices": "0", "tensor_parallel_size": 1}},
    dtype="bfloat16",
    max_model_len=2048,
    enable_return_routed_experts=True,
)
params = SamplingParams(
    max_tokens=16,
    output_kind=RequestOutputKind.FINAL_ONLY,
    routed_experts_prompt_start=0,
)
try:
    async for result in engine.generate(
        prompt="Name a primary color.",
        request_id="color",
        sampling_params_list=[params],
        output_modalities=["text"],
    ):
        completion = result.outputs[0]
        if completion.finish_reason in ("stop", "length"):
            routes = completion.routed_experts
            print(routes.shape, routes.dtype)
finally:
    engine.shutdown()
```

## Align rows with tokens

Let `P` be the length of `result.prompt_token_ids`, `G` the number of generated
token IDs retained at completion, and `S` the request's
`routed_experts_prompt_start` (default `0`, inclusive range `0` to `P`).
For a completed rollout with at least one generated token, the NumPy array
has shape `(P + G - 1 - S, layers, top_k)`. Row `i` belongs to position
`S + i` in the prompt followed by the generated tokens. The last forward
pass *samples* the final token. Routing that token itself would require the
next forward pass.

For example, with four prompt tokens and three generated tokens, `S = 0`
returns positions 0 through 5. Setting `S = 2` returns positions 2 through 5.
With `S = P`, only the first `G - 1` generated tokens have rows. If `G = 1`
as well, the result is an empty array with shape `(0, layers, top_k)`.
Within a row, the IDs retain the router's layer and top-k order. The dtype
is `uint8` for up to 256 experts and `uint16` for larger expert counts.

## Streaming and termination

All three output modes return the full array on the terminal completion.
Earlier updates have `routed_experts=None`.

| `RequestOutputKind` | How to count the generated token IDs (`G`) |
| --- | --- |
| `FINAL_ONLY` | The only update contains all generated IDs in `completion.token_ids`. |
| `CUMULATIVE` | Each update contains all generated IDs so far. Use `completion.token_ids` from the terminal update. |
| `DELTA` | Each update contains only new IDs. Concatenate the updates or use the terminal `completion.cumulative_token_ids`. |

The table shows the modes as used by `AsyncOmni`. For LLM stages,
synchronous `Omni.generate()` keeps an explicit `DELTA` and converts
`CUMULATIVE` to `FINAL_ONLY`, so a request using `CUMULATIVE` receives
only the terminal update from that stage.

A stop token or stop string can end generation partway through a step. The
returned rows follow the retained token IDs, including when the stop string
is omitted from the displayed text. An abort may return zero or partial
tokens. Use completions with finish reason `stop` or `length` for replay.
Missing required worker rows raise an error when capture is enabled.

## Validation scope

Routing was checked on the single-stage `Qwen/Qwen3-Omni-30B-A3B-Instruct`
Thinker with BF16 weights, prefix caching and pipeline parallel size 1.
At tensor parallel sizes 1 and 2, the returned expert IDs matched the IDs
observed on each rank during the same forward passes. The checks covered
synchronous and asynchronous scheduling in eager mode and with decode CUDA
graphs. With one GPU, a 14-token prompt and one generated token returned
an array of shape `(14, 48, 8)` with `S = 0`.
