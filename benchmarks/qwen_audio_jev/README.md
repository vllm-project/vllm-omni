# Qwen-Audio-3.1-Jev-Tiny parity and benchmark

Validation scripts for the `Qwen-Audio-3.1-Jev-Tiny` structured decisions
integration (`POST /v1/systemone`).

## Online serving latency

Start the server:

```bash
vllm serve FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --omni \
  --deploy-config vllm_omni/deploy/qwen_audio_jev.yaml \
  --attention-backend TRITON_ATTN \
  --port 18000
```

Measure end-to-end request latency with three questions (noul, choice, score):

```bash
python benchmarks/qwen_audio_jev/bench_server.py \
  --model FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --audio tests/assets/minicpmo_4_5/response_required_16k.wav \
  --warmup 3 --repeat 10 \
  --response-out benchmarks/qwen_audio_jev/results/server_three_questions.json \
  > benchmarks/qwen_audio_jev/results/bench_server_three_questions.json
```

The default question set has three questions; on the recorded RTX 5070 Ti
environment it measured 0.149 s median HTTP end-to-end latency (range
0.121-0.174 s, 385 input tokens, 0 output tokens). To measure the single
`noul` question used in the recipe:

```bash
python benchmarks/qwen_audio_jev/bench_server.py \
  --model FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --audio tests/assets/minicpmo_4_5/response_required_16k.wav \
  --questions benchmarks/qwen_audio_jev/questions_single_noul.json \
  --warmup 3 --repeat 10 \
  --response-out benchmarks/qwen_audio_jev/results/server_single_noul.json \
  > benchmarks/qwen_audio_jev/results/bench_server_single_noul.json
```

Pass any other `--questions questions.json` mapping to benchmark a different
question set. The script prints warmup count, latency statistics, token usage,
and the last response's answers as JSON; `--response-out` saves the raw
response payload.

## Hugging Face reference parity and latency

Run the checkpoint's own `modeling_jev.py` (`trust_remote_code=True`) with the
native JSON request prompt and the same audio clip:

```bash
python benchmarks/qwen_audio_jev/reference_hf.py \
  --model FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --audio tests/assets/minicpmo_4_5/response_required_16k.wav \
  --warmup 3 --repeat 10 \
  > benchmarks/qwen_audio_jev/results/reference_hf.json
```

The script prints frames, audio tokens, prompt lengths, per-question
forward-only latency statistics, GPU memory, and the reference decoder outputs
as JSON. Use the same question JSON and audio clip for both scripts when
comparing values. Saved raw responses and benchmark records live in
[`results/`](results/README.md).

For the RTX 5070 Ti environment recorded in
[the recipe](../../recipes/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-RTX-5070-Ti.md),
the server's probabilities match the reference within 0.0013 on the test clip.
