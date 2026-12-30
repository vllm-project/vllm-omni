# Duo 1.2 (and 1.0) Causal-Base on vLLM-Omni

[Duo](https://github.com/inclusionAI/Duo) is a reciprocal audiovisual world model.
This integration targets the complete BF16 causal-base releases:
`inclusionAI/Duo-1.2-causal-base` (primary) and `inclusionAI/Duo-1.0-causal-base`
(compatibility). Overlay, distilled (DMD), and quantized (FP8/ModelOpt) bundles
are rejected fail-closed.

## Architecture

The `duo` topology chains three stages so each can be placed and budgeted
independently:

| Stage | Pipeline | Role |
| --- | --- | --- |
| 0 — **Intent** | `DuoIntentForConditionalGeneration` | Qwen3-VL-32B (64 layers, hidden 5120, 64Q/8KV) + Intent LoRA (+ pinned `adapters-384.pt` C2 clock on 1.2); emits `<speak>` + text or `<wait>` and hidden states per chunk. |
| 1 — **Realization** | `DuoPipeline` | BF16 MiniMax-H3 DiT (50 layers, hidden 5376) + rank-128 split-QKV student LoRA (merged at load by default via `merge_adapter=True`; opt-out `merge_adapter=False`); 50 Euler steps (`flow_shift=1.0`) + 1 clean KV commit per block. |
| 2 — **Codec** | `DuoCodecPipeline` | FP32 streaming video VAE + reply-rank-only audio VAE performing low-latency block-local 5-latent video decoding (17 frames @ 24 fps) and 32 kHz stereo PCM aligned to video clock boundaries. |

## Release layout and adapter export

```text
Duo-1.2-causal-base/
├── release.json            # complete_bundle=true, dependency=null
├── realization/
│   ├── backbone/           # BF16 H3 config.json + sharded safetensors
│   ├── dcp/                # 635 FP32 models.student.* tensors (317 targets, rank/alpha 128)
│   └── complete.json       # explicit decfg: null (1.2) or ref2va provenance (1.0)
├── intent/                 # Qwen3-VL-32B base weights
├── intent_adapter/         # Intent LoRA + protocol manifest (+ adapters-384.pt on 1.2)
└── codec/                  # video_vae + audio_vae (config-bearing on 1.2; configless on 1.0)
```

Export the released `realization/dcp/` student LoRA into a verified `.safetensors`
file bound to `checkpoint_id` and `source_manifest_sha256` before launch:

```bash
python tools/export_duo_causal_adapter.py \
    /path/to/Duo-1.2-causal-base \
    /path/to/Duo-1.2-causal-base/realization/backbone \
    /path/to/duo12_student_adapter.safetensors
```

## Standalone Realization single-GPU load check

`vllm_omni/deploy/duo_causal.yaml` configures standalone Realization on a single
96 GB GPU (stage 0, TP1, verified on RTX PRO 6000 `sm_120`, `DuoModelRunner`,
`merge_adapter=true`, anchored KV `first_gen_ref_chunks=10`,
`kv_reset_chunks=20`, `num_blocks=480` [479 usable pages], `kv_capacity=15360`;
for multi-GPU TP4, pass `--tensor-parallel-size 4` and scale `num_blocks` /
`kv_capacity` to your VRAM budget):

```bash
python tools/export_duo_causal_adapter.py --check-load \
    /path/to/Duo-1.2-causal-base \
    /path/to/duo12_student_adapter.safetensors
```

## Notes and limitations

- Duo 1.2 ships config-bearing `codec/video_vae` and `codec/audio_vae` (native
  wrapper `model.safetensors`); Duo 1.0 ships weights-only `codec/` and requires
  `codec_components_path` pointing at a MiniMax-H3 component config pack.
- `DuoCodecPipeline` uses low-latency block-local 5-latent video decoding (17
  owned frames per block) rather than cross-block lookahead buffering.
- Any full duplex deployment must configure
  `diffusion_model_runner_cls: vllm_omni.diffusion.models.duo.model_runner.DuoModelRunner`
  on both Realization and Codec stages so session admission and retirement hooks
  run on every epoch.
