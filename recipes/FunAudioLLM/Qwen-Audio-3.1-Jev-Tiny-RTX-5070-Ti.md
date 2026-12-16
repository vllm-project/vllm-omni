# Qwen-Audio-3.1-Jev-Tiny — RTX 5070 Ti

## Summary

- Vendor: FunAudioLLM (QwenAudio)
- Model: `FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny`
- Task: Audio decisions (choice, noul, score) through the structured decisions API
- Mode: Online serving (`POST /v1/systemone`)
- Hardware: 1x NVIDIA GeForce RTX 5070 Ti 16GB
- Maintainer: xubo245

## When to use this recipe

Use this recipe to ask short questions about one or two audio clips and read
back probabilities instead of generated text: pick one of 2-64 candidate labels
(`choice`), score a proposition (`noul`), or rate an ordered 2-10 level scale
(`score`). The model combines a ~160M audio encoder with a Qwen3.5-0.8B dense
backbone and three decision heads, so it fits on a single consumer GPU.

## Supported model contract

| Item | Contract |
| --- | --- |
| Architecture | `JevForAudioDecision` (pooling runner, task `token_classify`) |
| Pretrained checkpoint | `FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny` (0.9B parameters, BF16, HF revision `c39349550131635bbef1220c9d754f99b7f84eac`) |
| Pipeline | `qwen_audio_jev` (`vllm_omni/deploy/qwen_audio_jev.yaml`) |
| API | `POST /v1/systemone` (vLLM structured decisions API) |
| Inputs | 1-2 audio clips (mono, any sample rate accepted and resampled to 16 kHz; URL or `data:audio/wav;base64,...`); JSON `state` (empty or `{"audio": [{"id": "audio_0", "role": "input"}]}`; roles `input`, `reference`, `comparison`); 1-64 questions |
| Question types | `choice` (2-64 options, optional descriptions), `noul` (proposition probability; optional `true`/`false` descriptions), `score` (2-10 ordered level names) |
| Output | `answers` map with choice probabilities, noul probability, or expected score plus level probabilities; `usage.input_tokens` counts all questions after 16-mel-frame-per-token audio expansion; `usage.output_tokens` is `0` |
| Context | 2048 tokens total; 16 mel frames per audio token; `window_size=6000` mel frames per encoder window (about 60 s); longer clips are encoded window by window |
| Task coverage | Complete-audio decisions only; the checkpoint's 160 ms streaming mode is not exposed by this endpoint |
| Features | Online serving; one GPU per stage; no tensor/pipeline parallelism; prefix caching and chunked prefill disabled for the pooling stage |

## References

- Upstream model card: <https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny> and <https://www.modelscope.cn/models/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny>
- Reference implementation: <https://github.com/QwenAudio/Qwen-Audio-Jev>
- Validation scripts: [benchmarks/qwen_audio_jev/README.md](../../benchmarks/qwen_audio_jev/README.md)
- Related docs: [Model Integration](../../docs/design/module/model_integration.md), [Supported Models](../../docs/models/supported_models.md)

## Hardware

- Accelerator model and per-device memory: 1x NVIDIA GeForce RTX 5070 Ti 16GB
- Number of devices: 1
- Device interconnect: PCIe (not relevant for a single stage)
- Host memory: 32GB for WSL2, model loading, and audio preprocessing
- Qualification scope: online serving on one RTX 5070 Ti (BF16, `enforce_eager: true`, `gpu_memory_utilization: 0.3`)

## Software environment

- OS: Ubuntu 20.04 (WSL2) on Windows 11
- Python: 3.12.16
- Driver / runtime: NVIDIA driver 590.57 / 591.86 (CUDA 13.1 API); PyTorch 2.14.0+cu130; transformers 5.25.1
- vLLM version: 0.35.0
- vLLM-Omni version or commit: `feat/qwen-audio-jev` based on vLLM-Omni `main` at `4eaa7d244`

Install vLLM-Omni from source with the matching vLLM release:

```bash
git clone https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
uv pip install --torch-backend=cu130 -e . vllm==0.35.0
```

## Command

```bash
vllm serve FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --omni \
  --deploy-config vllm_omni/deploy/qwen_audio_jev.yaml \
  --attention-backend TRITON_ATTN \
  --port 18000
```

`vllm_omni/deploy/qwen_audio_jev.yaml` sets the pooling task, disables chunked
prefill and prefix caching, and caps the model context at 2048 tokens. On this
WSL2 host the prebuilt FlashAttention v2 extension failed with a PTX toolchain
mismatch, so the validation run forced `--attention-backend TRITON_ATTN`.
Omit that flag on stacks where the default FlashAttention backend loads
cleanly. The first launch compiles FlashInfer GDN kernels and warms the engine
for about 17 s; warm startup measured 8-9 s.

## Verification

Send one audio clip and one question of each type:

```bash
python - <<'PY'
import base64, json, pathlib, requests

audio = base64.b64encode(pathlib.Path("clip.wav").read_bytes()).decode()
response = requests.post(
    "http://127.0.0.1:18000/v1/systemone",
    json={
        "model": "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny",
        "state": {},
        "audio": [f"data:audio/wav;base64,{audio}"],
        "questions": {
            "speech_present": {
                "type": "noul",
                "instructions": "Does the audio contain human speech?",
            },
            "top_sound": {
                "type": "choice",
                "instructions": "Is the main sound in audio_0 human speech or music?",
                "criteria": {"speech": "spoken language", "music": "music"},
            },
            "clarity": {
                "type": "score",
                "instructions": "Rate the clarity of the speech in audio_0.",
                "criteria": ["unintelligible", "partly intelligible", "clearly intelligible"],
            },
        },
    },
    timeout=120,
)
response.raise_for_status()
print(json.dumps(response.json()["answers"], indent=2))
PY
```

Expected facts for a clear speech clip:

- `answers.speech_present.noul > 0.5` (about 0.999 on the test clip).
- `answers.top_sound.choice == "speech"` with probabilities over `speech` and
  `music` summing to 1.
- `answers.clarity.score` is the probability-weighted level index in `[0, 2]`.
- `usage.output_tokens` is `0`: the model returns decision probabilities, not
  generated tokens.

## Validation

Reference parity on `tests/assets/minicpmo_4_5/response_required_16k.wav`
(546 mel frames, 35 audio tokens, 132 prompt tokens for a single question):
the checkpoint's own Hugging Face implementation (`trust_remote_code=True`,
BF16, native JSON prompt protocol) versus the vLLM-Omni server with the same
questions.

| Question | HF reference | vLLM-Omni server | Difference |
| --- | --- | --- | --- |
| `noul` speech present | 0.999245 | 0.999290 | 0.000046 |
| `choice` speech / music | 0.989909 / 0.010091 | 0.990064 / 0.009936 | 0.000155 |
| `score` expected level | 1.196224 | 1.195009 | 0.001215 |
| `score` levels 0 / 1 / 2 | 0.004651 / 0.794474 / 0.200875 | 0.004622 / 0.795747 / 0.199631 | <= 0.0013 |
| `noul` both speech (two clips, default `input`/`input`) | 0.999938 | 0.999938 | 0.000000 |

Performance and memory records from checked-in artifacts in
[benchmarks/qwen_audio_jev/results](../../benchmarks/qwen_audio_jev/results/README.md)
on the same host, BF16, `enforce_eager: true`, max 2048 context, single GPU,
batch size 1, same 16 kHz clip, 3 warmup iterations followed by 10 timed
iterations:

| Measurement | Median latency | Range | GPU memory |
| --- | --- | --- | --- |
| HF reference, single `noul` question (forward only) | 0.046 s | 0.036-0.065 s | 1.76 GiB live / 1.77 GiB peak |
| vLLM-Omni `/v1/systemone`, single `noul` question (HTTP end-to-end) | 0.055 s | 0.044-0.102 s | 1.77 GiB weights; 4.78 GiB reserved at `gpu_memory_utilization: 0.3` |
| vLLM-Omni `/v1/systemone`, `noul` + `choice` + `score` (HTTP end-to-end) | 0.149 s | 0.121-0.174 s | 1.77 GiB weights; 4.78 GiB reserved at `gpu_memory_utilization: 0.3` |

The HF reference forward-only timings and the vLLM-Omni HTTP end-to-end
timings measure different scopes and are reported separately, not as a
speedup claim. The raw response payloads, benchmark records, and exact
commands are in the results directory.

## Notes

- Memory usage: model weights load in 1.77 GiB; `gpu_memory_utilization: 0.3`
  reserves about 4.8 GiB for weights, KV cache, and activations on a 16 GB
  card. The 6000-frame audio encoder peak is processed outside the LM sequence.
- Key flags: `pipeline: qwen_audio_jev` pins the single-stage pooling topology;
  `runner: pooling` and `default_pooling_params.task: token_classify` select
  the pooling model path. Keep `enable_chunked_prefill: false`,
  `enable_prefix_caching: false`, `async_scheduling: false`, and
  `max_num_batched_tokens >= max_model_len` so each decision prompt reaches the
  pooler in one prefill step and `<decide>` is present in the prompt token ids.
- Key flags: the bundled `QwenAudioJevConfig` registers `qwen_audio_jev` with
  `AutoConfig` and exposes the Qwen3.5 hybrid text backbone config, so
  `trust_remote_code: false` works and no remote model code is executed.
- Known limitations: only the Tiny (dense Qwen3.5-0.8B) variant is supported;
  the 35B MoE Jev checkpoint, checkpoints with adaptor attention layers, and
  the streaming 160 ms mode are rejected by this integration.
- Known limitations: each question in a request runs its own forward pass
  (questions do not share a joint read); at most two audio clips are accepted
  per request; audio longer than 2048 expanded tokens is rejected.
- Known limitations: the model is an audio decision model and returns no text;
  `choice`, `noul`, and `score` are the only question types.
- License: model weights are `cc-by-nc-sa-4.0`; reference model code is MIT
  with the NVIDIA/Megatron BSD-style audio encoder attribution in
  `vllm_omni/model_executor/models/qwen_audio_jev/NOTICE`.

## Supported features

| Feature | Status |
| --- | --- |
| Online structured decisions (`/v1/systemone`) | Supported (CUDA BF16, eager) |
| Complete-audio `choice` / `noul` / `score` | Supported |
| One or two audio clips (`input` / `reference` / `comparison` roles) | Supported |
| Streaming decisions (160 ms windows) | Not supported |
| Tensor/pipeline parallelism | Not supported (single GPU per stage) |
| Prefix caching / chunked prefill | Not supported on the pooling stage |
| CUDA graphs / torch.compile | Disabled (`enforce_eager: true`) |
| Quantization / LoRA | Not validated |
