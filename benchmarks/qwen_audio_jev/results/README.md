# Qwen-Audio-3.1-Jev-Tiny validation artifacts

Environment: RTX 5070 Ti 16GB, WSL2 Ubuntu 20.04, Python 3.12.16, NVIDIA driver
590.57 / 591.86 (CUDA 13.1 API), PyTorch 2.14.0+cu130, transformers 5.25.1,
vLLM 0.35.0, vLLM-Omni base `4eaa7d244` + this PR's model-support commit.
Checkpoint: `FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny` at HF revision
`c39349550131635bbef1220c9d754f99b7f84eac` (weight file
`part-00001.safetensors`, sha256
`72fbe9eac8c61e70bbb814a6cce835de8ce0e4f0a2b98d03f414bd2166f17560`) using
clip `tests/assets/minicpmo_4_5/response_required_16k.wav` (16 kHz mono, 87507
samples, 546 mel frames, 35 audio tokens).

The local server command matched the recipe, with `--attention-backend
TRITON_ATTN` added for this WSL2 driver/wheel combination:

```bash
vllm serve FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --omni \
  --deploy-config vllm_omni/deploy/qwen_audio_jev.yaml \
  --attention-backend TRITON_ATTN \
  --port 18000
```

Commands that produced the JSON records in this directory:

```bash
python benchmarks/qwen_audio_jev/reference_hf.py \
  --model FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --audio tests/assets/minicpmo_4_5/response_required_16k.wav \
  --warmup 3 --repeat 10 > benchmarks/qwen_audio_jev/results/reference_hf.json

python benchmarks/qwen_audio_jev/bench_server.py \
  --model FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --audio tests/assets/minicpmo_4_5/response_required_16k.wav \
  --warmup 3 --repeat 10 \
  --response-out benchmarks/qwen_audio_jev/results/server_three_questions.json \
  > benchmarks/qwen_audio_jev/results/bench_server_three_questions.json

python benchmarks/qwen_audio_jev/bench_server.py \
  --model FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --audio tests/assets/minicpmo_4_5/response_required_16k.wav \
  --questions benchmarks/qwen_audio_jev/questions_single_noul.json \
  --warmup 3 --repeat 10 \
  --response-out benchmarks/qwen_audio_jev/results/server_single_noul.json \
  > benchmarks/qwen_audio_jev/results/bench_server_single_noul.json
```

`server_two_audio.json` is a raw `POST /v1/systemone` response for two copies
of the same clip with empty state (the protocol default roles are
`input`/`input`) and a single `both_speech` noul question. It was generated
with:

```bash
python - <<'PY'
import base64, json, pathlib, requests
clip = pathlib.Path("tests/assets/minicpmo_4_5/response_required_16k.wav")
audio = "data:audio/wav;base64," + base64.b64encode(clip.read_bytes()).decode()
body = {
    "model": "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny",
    "state": {},
    "audio": [audio, audio],
    "questions": {
        "both_speech": {"type": "noul", "instructions": "Do both audio clips contain human speech?"}
    },
}
response = requests.post("http://127.0.0.1:18000/v1/systemone", json=body, timeout=120)
pathlib.Path("benchmarks/qwen_audio_jev/results/server_two_audio.json").write_text(
    json.dumps(response.json(), indent=2) + "\n", encoding="utf-8"
)
PY
```

Its HF counterpart is generated with:

```bash
python benchmarks/qwen_audio_jev/reference_hf.py \
  --model FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny \
  --audio tests/assets/minicpmo_4_5/response_required_16k.wav \
  --audio tests/assets/minicpmo_4_5/response_required_16k.wav \
  --questions benchmarks/qwen_audio_jev/questions_two_audio.json \
  --warmup 3 --repeat 10 \
  > benchmarks/qwen_audio_jev/results/reference_hf_two_audio.json
```

## Result files

| File | Contents |
| --- | --- |
| `reference_hf.json` | Native HF reference answers, prompt lengths, per-question latency statistics, GPU memory |
| `reference_hf_two_audio.json` | Native HF reference answer for the default two-clip `input`/`input` request |
| `bench_server_three_questions.json` | Server benchmark timing and answers for `noul` + `choice` + `score` |
| `bench_server_single_noul.json` | Server benchmark timing and answer for one `noul` question |
| `server_three_questions.json` | Raw `/v1/systemone` response for the three-question request |
| `server_single_noul.json` | Raw `/v1/systemone` response for the single `noul` request |
| `server_two_audio.json` | Raw `/v1/systemone` response for the two-clip request |

Timing scopes differ: `reference_hf.json` times one synchronous
`model.forward` call on CUDA (`torch.accelerator.synchronize()` around the
call), while the `bench_server_*` records time complete HTTP requests to
`/v1/systemone` including media preprocessing, one engine forward per
question, and response serialization. The parity comparison uses the same
question JSON and clip; absolute latencies are reported separately for each
runtime rather than as a speedup claim.
