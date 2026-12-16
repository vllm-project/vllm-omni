# Fish Audio Realtime1-Mini (Full-Duplex Speech-to-Speech)

> Online serving for decoupled control-plane full-duplex voice interaction over `/v1/realtime?duplex=1`

## Summary

- Vendor: FishAudio
- Models:
    - Thinker (Stage 0): `fishaudio/realtime1-mini-thinker` (35B-A3B Qwen3.5 MoE + causal audio encoder + 1L MTP)
    - Turn Controller Sidecar (Stage 1): `fishaudio/realtime1-mini-atd` (4B Qwen3.5 hybrid + 320 ms audio turn detection)
    - Default Talker + Vocoder (Stages 2–3): `fishaudio/s2-pro` (Fish Speech S2 Pro 4B dual-AR + 44.1 kHz DAC)
    - Optional Talker + Vocoder (Stages 2–3): `fishaudio/drama-3` (35B-A3B MoE + 10-codebook tower + 44.1 kHz DAC) or `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (24 kHz)
- Mode: Full-duplex WebSocket (`/v1/realtime?duplex=1`)

## Architecture

```text
16 kHz client PCM ──┬──► Stage 1: Fish ATD (turn_controller sidecar, 320 ms cadence, reverse asst_playing)
                    │         │ (silent / speak / backchannel / taken / eager_end / resumed / turn_end)
                    │         ▼
                    └──► Stage 0: Fish Thinker (streaming 1s audio chunks + KV/GDN HybridStateCheckpoint)
                              │ (strips <think>, guards <tool_call>, streams spoken clauses)
                              ▼
                         Stage 2: Talker (default: Fish Speech S2 Pro 4B | optional: Drama 3 | Qwen3-TTS)
                              │ (async codec chunks over SharedMemoryConnector + CUDA MPS)
                              ▼
                         Stage 3: Vocoder (Fish DAC 44.1 kHz | Qwen3-TTS Code2Wav 24 kHz)
```

## Deploy Profiles & GPU Sizing

| Profile | Talker Model | Default Layout | Output Rate | Notes |
| --- | --- | --- | --- | --- |
| `fish_realtime_duplex_s2_pro.yaml` (**Default**) | `fishaudio/s2-pro` (4B) | **2× 96 GB** (GPU 0: Thinker; GPU 1: ATD + S2-Pro + DAC) or **1× B200 180 GB** | 44.1 kHz | Recommended all-Fish-Audio deployment |
| `fish_realtime_duplex_drama3.yaml` (Optional) | `fishaudio/drama-3` (35B-A3B) | **3× 96 GB** (GPU 0: Thinker; GPU 1: ATD; GPU 2: Drama 3 + DAC) or **2× H200/B200** | 44.1 kHz | Higher VRAM footprint; Drama 3 V2 serving is experimental |
| `fish_realtime_duplex_qwen3_tts.yaml` (Optional) | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | **2× 96 GB** (GPU 0: Thinker; GPU 1: ATD + Qwen3-TTS + Code2Wav) | 24 kHz | Streamed-text Talker alternative |

## Launch Commands

### 1. Default All-Fish-Audio Stack (Fish Speech S2 Pro Talker, 2× 96 GB GPUs)

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve fishaudio/realtime1-mini-thinker \
    --omni \
    --deploy-config fish_realtime_duplex_s2_pro.yaml \
    --host 0.0.0.0 \
    --port 8091
```

### 2. Optional Drama 3 Stack (3× 96 GB GPUs or 2× H200/B200)

```bash
CUDA_VISIBLE_DEVICES=0,1,2 vllm serve fishaudio/realtime1-mini-thinker \
    --omni \
    --deploy-config fish_realtime_duplex_drama3.yaml \
    --host 0.0.0.0 \
    --port 8091
```

### 3. Optional Qwen3-TTS Stack (2× 96 GB GPUs)

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve fishaudio/realtime1-mini-thinker \
    --omni \
    --deploy-config fish_realtime_duplex_qwen3_tts.yaml \
    --host 0.0.0.0 \
    --port 8091
```

> **Local checkpoints:** When running from local directories instead of Hugging Face Hub IDs, copy the target YAML and replace the `stages[*].model` fields with your local checkpoint paths, then pass `--deploy-config /path/to/custom.yaml`.

### 4. Interactive Browser Voice Frontend

```bash
python -m examples.online_serving.realtime_web.server \
    --profile fish-realtime \
    --host 127.0.0.1 \
    --port 7862 \
    --ws-backend ws://127.0.0.1:8091 \
    --model fishaudio/realtime1-mini-thinker
```

Open `http://127.0.0.1:7862` in a browser to test live full-duplex audio, backchannels, eager drafting, and barge-in.

## Notes

- `--omni` is required.
- `fishaudio/realtime1-mini-thinker` and `fishaudio/realtime1-mini-atd` require Hugging Face access credentials while gated/private (`HF_TOKEN`).
- Stage 2 in `fish_realtime_duplex_s2_pro.yaml` intentionally keeps `enable_chunked_prefill: false`, `async_scheduling: false`, and `max_num_batched_tokens == max_model_len == 16384` to match `vllm_omni/deploy/fish_qwen3_omni.yaml`.
- On a cold Blackwell (`sm_120` / RTX PRO 6000) node without pre-warmed FlashInfer MoE kernels, first-launch JIT compilation for Stage 0 can exceed the default 300 s stage init timeout; pass `--stage-init-timeout 900 --init-timeout 1200` (and persist `FLASHINFER_WORKSPACE_BASE` on fast storage) so subsequent warm starts complete in ~2–3 minutes.
