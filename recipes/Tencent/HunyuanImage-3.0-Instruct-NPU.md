# HunyuanImage-3.0-Instruct — 4x Ascend 910B2 (64GB)

> 4-NPU BF16 serving for the 80B MoE DiT stage (`TP=4 + EP`, default `TORCH_SDPA` and Ascend FIA paged KV) and AR-only understanding with full ACL graph replay

## Summary

- Vendor: Tencent Hunyuan
- Model: `tencent/HunyuanImage-3.0-Instruct` (ModelScope mirror: `Tencent-Hunyuan/HunyuanImage-3.0-Instruct`)
- Task: Text-to-image generation (DiT stage) and text-to-text understanding (AR stage)
- Mode: Online serving (`/v1/chat/completions`) for DiT T2I; offline inference for AR-only T2T
- Hardware: 4x Huawei Ascend 910B2 (65,536 MiB HBM each, 256 GiB total)
- Maintainer: Community

## When to use this recipe

Use this recipe to run the 80B MoE `tencent/HunyuanImage-3.0-Instruct` checkpoint in BF16 across **4x Ascend 910B2 (64 GiB each)** without quantization. On 4x 64 GiB NPUs, the BF16 weights (~160 GiB) fit comfortably for either standalone DiT text-to-image serving or standalone AR understanding, leaving ~2.7–4.2 GiB of per-card HBM headroom at 1024x1024. Co-resident two-stage AR+DiT deployment requires 8 NPUs (`vllm_omni/deploy/hunyuan_image_3_moe.yaml` maps stage 0 to devices `0,1,2,3` and stage 1 to `4,5,6,7`) and is outside this 4-NPU profile.

For NVIDIA H100/H800 FP8 and B200 mixed FP8/NVFP4 profiles, see [`HunyuanImage-3.0-Instruct.md`](./HunyuanImage-3.0-Instruct.md).

## Supported model contract

| Profile | Task | Entrypoint | Deploy config | Qualified output |
| --- | --- | --- | --- | --- |
| DiT default (`TORCH_SDPA`) | Text-to-image (T2I) | `POST /v1/chat/completions` | `vllm_omni/deploy/hunyuan_image3_dit.yaml` | 1024x1024 RGB PNG, 50 steps, `guidance_scale=5.0` |
| DiT paged KV (Ascend FIA) | Text-to-image (T2I) | `POST /v1/chat/completions` | `vllm_omni/deploy/hunyuan_image3_dit.yaml` + `--stage-overrides` | 1024x1024 RGB PNG, 50 steps, `guidance_scale=5.0` |
| AR-only (A2 ACL graph) | Text-to-text (T2T) | `examples/offline_inference/x_to_text/x_to_text.py` | `vllm_omni/deploy/hunyuan_image3_ar_a2_graph.yaml` | Text completion (`max_model_len=4096`, `cudagraph_mode=FULL`) |

All three profiles use BF16 weights across all four Ascend 910B2 devices (`tensor_parallel_size=4`). Image editing (`IT2I`), image-to-text (`I2T`), and two-stage AR+DiT serving on 4x 910B2 are unvalidated in this recipe.

## References

- Upstream model card: <https://huggingface.co/tencent/HunyuanImage-3.0-Instruct>
- NVIDIA GPU recipe for the same model: [`HunyuanImage-3.0-Instruct.md`](./HunyuanImage-3.0-Instruct.md)
- Ascend NPU installation guide: [`docs/getting_started/installation/npu.md`](../../docs/getting_started/installation/npu.md)
- Scheduler-managed paged KV guide: [`docs/user_guide/diffusion/paged_kv_cache.md`](../../docs/user_guide/diffusion/paged_kv_cache.md)
- DiT deploy config: [`vllm_omni/deploy/hunyuan_image3_dit.yaml`](../../vllm_omni/deploy/hunyuan_image3_dit.yaml)
- AR 4x Atlas A2 graph deploy config: [`vllm_omni/deploy/hunyuan_image3_ar_a2_graph.yaml`](../../vllm_omni/deploy/hunyuan_image3_ar_a2_graph.yaml)
- Shared T2I / IT2I / T2T examples:
    - [`examples/offline_inference/text_to_image/text_to_image.py`](../../examples/offline_inference/text_to_image/text_to_image.py)
    - [`examples/offline_inference/image_to_image/image_edit.py`](../../examples/offline_inference/image_to_image/image_edit.py)
    - [`examples/offline_inference/x_to_text/x_to_text.py`](../../examples/offline_inference/x_to_text/x_to_text.py)
- Community recipe tracker: [vllm-project/vllm-omni#2645](https://github.com/vllm-project/vllm-omni/issues/2645)

## Hardware

- Accelerator model and per-device memory: Huawei Ascend 910B2, 65,536 MiB (64 GiB) HBM per device
- Number of devices: 4 (256 GiB total HBM)
- Device interconnect: Full-mesh HCCS across all 4 NPUs (`npu-smi info -t topo` reported `HCCS` between every pair of visible NPUs 1, 3, 5, and 6)
- Host CPU and memory: 192x Kunpeng-920 (`aarch64`), 2.0 TiB RAM; CPU offload was not used
- Qualification scope: BF16, `TP=4` + `EP` (DiT eager mode, default `TORCH_SDPA` and Ascend FIA `paged_scheduler` with 1 GiB KV pool) at 1024x1024 / 50 steps, batch size 1; AR-only `TP=4` with `VLLM_COMPILE` and `FULL` ACL graph replay

## Software environment

- OS: Ubuntu 22.04.5 LTS (`Linux 5.15.0-25-generic`, `aarch64`)
- Python: 3.12.13
- Driver / firmware / runtime: `npu-smi 25.2.1`, Firmware `7.7.0.9.220`, CANN `9.3.0.P253` (`V100R001C13SPC001B200`)
- PyTorch / `torch_npu`: `torch 2.13.0+cpu`, `torch_npu 2.13.0.post1+dev20261216`
- Transformers / Diffusers: `transformers 5.19.0` / `diffusers 0.42.1`
- Ascend operator packages: `mindiesd 3.3.4`, `cann-shmem 1.9.0.post20261225`, `flash_attn_npu 0.6.0.post2`, `triton-ascend 3.6.0+dev20261215`
- vLLM: `0.35.0` (commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`)
- vLLM-Ascend: `0.35.0rc1` (commit `4ec488863837a0b4562a6217c302c3fa96652d9f`)
- vLLM-Omni: commit `4b5fb0bb0e9be0a05914e564c2fdfc648c3f13ea`

Install system runtime libraries (`ffmpeg`, `libjemalloc2`) and vLLM-Omni NPU dependencies following [`docs/getting_started/installation/npu.md`](../../docs/getting_started/installation/npu.md):

```bash
apt-get update && apt-get install -y --no-install-recommends ffmpeg espeak-ng libglib2.0-0 libgomp1 libjemalloc2
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
VLLM_OMNI_TARGET_DEVICE=npu pip install --no-cache-dir -r requirements/npu.txt
pip install --no-cache-dir -e . --no-deps --no-build-isolation
```

## Command

### Profile A: DiT-only T2I (`TP=4 + EP`, default `TORCH_SDPA`, BF16)

Start the server from the repository root (`vllm_omni/deploy/hunyuan_image3_dit.yaml` automatically applies `platforms.npu` with `devices: "0,1,2,3"`, `tensor_parallel_size: 4`, `enable_expert_parallel: true`, and `gpu_memory_utilization: 0.65`):

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export LD_PRELOAD=libjemalloc.so.2
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HCCL_CONNECT_TIMEOUT=1800

vllm serve tencent/HunyuanImage-3.0-Instruct \
  --omni \
  --host 127.0.0.1 \
  --port 8091 \
  --trust-remote-code \
  --deploy-config vllm_omni/deploy/hunyuan_image3_dit.yaml \
  --dtype bfloat16 \
  --distributed-executor-backend mp \
  --enforce-eager \
  --enable-diffusion-pipeline-profiler \
  --init-timeout 1800 \
  --stage-init-timeout 1200
```

### Profile B: DiT-only T2I with Scheduler-Managed Paged KV (Ascend FIA)

To use scheduler-managed paged KV with `FLASH_ATTN` (resolved to Ascend FIA on NPU), reserve **at least 1 GiB** (`1073741824` bytes) for `kv_cache_memory_bytes` (the 512 MiB value in the CUDA recipe fails BF16 planning at `max_seq_len=22800`, which requires 0.7 GiB):

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export LD_PRELOAD=libjemalloc.so.2
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HCCL_CONNECT_TIMEOUT=1800

vllm serve tencent/HunyuanImage-3.0-Instruct \
  --omni \
  --host 127.0.0.1 \
  --port 8091 \
  --trust-remote-code \
  --deploy-config vllm_omni/deploy/hunyuan_image3_dit.yaml \
  --stage-overrides '{"0":{"diffusion_kv_mode":"paged_scheduler","diffusion_kv_max_rows_per_request":2,"kv_cache_memory_bytes":1073741824,"step_execution":false,"diffusion_attention_backend":"FLASH_ATTN"}}' \
  --dtype bfloat16 \
  --distributed-executor-backend mp \
  --enforce-eager \
  --enable-diffusion-pipeline-profiler \
  --init-timeout 1800 \
  --stage-init-timeout 1200
```

### Profile C: AR-only understanding (`TP=4`, Atlas A2 full ACL graph)

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export LD_PRELOAD=libjemalloc.so.2
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HCCL_CONNECT_TIMEOUT=1800

python3 examples/offline_inference/x_to_text/x_to_text.py \
  --model tencent/HunyuanImage-3.0-Instruct \
  --deploy-config vllm_omni/deploy/hunyuan_image3_ar_a2_graph.yaml \
  --prompt "Explain why the sky appears blue."
```

## Verification

### DiT T2I verification command

After `http://127.0.0.1:8091/health` returns HTTP 200, send a 1024x1024 request and decode the base64 PNG:

```bash
curl -sS --fail-with-body \
  -X POST http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "A cinematic photo of a glass observatory on Mars at sunrise"}
    ],
    "extra_body": {
      "height": 1024,
      "width": 1024,
      "num_inference_steps": 50,
      "guidance_scale": 5.0,
      "seed": 42
    }
  }' -o hunyuan3_response.json

python3 -c "
import base64, json, numpy as np
from PIL import Image

data = json.load(open('hunyuan3_response.json'))
b64 = data['choices'][0]['message']['content'][0]['image_url']['url'].split(',', 1)[1]
open('hunyuan3_t2i.png', 'wb').write(base64.b64decode(b64))
img = Image.open('hunyuan3_t2i.png')
arr = np.asarray(img)
print(f'format={img.format} mode={img.mode} size={img.size} min={arr.min()} max={arr.max()} mean={arr.mean():.2f} std={arr.std():.2f}')
"
```

### Validated results on 4x Ascend 910B2

Independent 500 ms `npu-smi info` polling across all four NPUs (idle OS/CANN baseline before launch: `3,448–3,737 MiB / 65,536 MiB` per device) produced the following results:

| Profile | Run | Steps / Seed | HTTP | Wall time | Per-card peak HBM (`npu-smi`) | Output check |
| --- | --- | --- | ---: | ---: | --- | --- |
| DiT default (`TORCH_SDPA`) | Warmup | 4 / 42 | 200 | 28.907 s | 62,556–62,845 MiB | 1024x1024 RGB PNG, 883,176 B |
| DiT default (`TORCH_SDPA`) | Run 1 (Mars) | 50 / 42 | 200 | 30.607 s | 62,556–62,845 MiB | 1024x1024 RGB PNG, 1,267,311 B, mean 140.47, std 70.12 |
| DiT default (`TORCH_SDPA`) | Run 2 (Mars) | 50 / 42 | 200 | 30.673 s | 62,556–62,844 MiB | 1024x1024 RGB PNG, 1,259,364 B, mean 140.71, std 69.75 |
| DiT default (`TORCH_SDPA`) | Run 3 (Vase) | 50 / 1234 | 200 | 30.547 s | 62,556–62,844 MiB | 1024x1024 RGB PNG, 1,112,096 B, mean 142.45, std 65.09 |
| DiT paged KV (Ascend FIA, 1 GiB) | Warmup | 4 / 42 | 200 | 26.732 s | 63,579–65,448 MiB | 1024x1024 RGB PNG, 859,816 B |
| DiT paged KV (Ascend FIA, 1 GiB) | Run 1 (Mars) | 50 / 42 | 200 | 30.671 s | 60,958–61,247 MiB | 1024x1024 RGB PNG, 1,265,279 B, mean 140.55, std 70.44 |
| DiT paged KV (Ascend FIA, 1 GiB) | Run 2 (Mars) | 50 / 42 | 200 | 30.501 s | 60,950–61,238 MiB | 1024x1024 RGB PNG, 1,262,687 B, mean 140.08, std 69.77 |
| AR-only (`hunyuan_image3_ar_a2_graph.yaml`) | T2T | 1 prompt | — | 7.74 s gen | 60,011–60,299 MiB | Coherent multi-paragraph response, ACL graph active |

Key profiler and startup measurements from server logs:

- **DiT default (`TORCH_SDPA`)**: server ready in `155 s`; post-load idle HBM `48,806–49,095 MiB` (`45,410 MiB` per `vLLM-OmniDiff` worker); `model.forward` `0.533–0.542 s/step`; `vae.decode` `0.679 s`; `HunyuanImage3Pipeline.forward` `29.225 s`; `OmniTiming` `29.62 s`.
- **DiT paged KV (Ascend FIA, 1 GiB)**: server ready in `143 s`; post-load idle HBM `48,806–49,095 MiB`; `model.forward` `0.526–0.536 s/step`; `vae.decode` `0.678 s`; `HunyuanImage3Pipeline.forward` `29.049 s`; `OmniTiming` `29.66 s`.
- **AR-only (4x Atlas A2 graph)**: engine initialized in `214.05 s` (`71.65 s` profile/KV/warmup including `48.08 s` compilation); logged `ACL graph replay is active for the V2 target model`; prompt generation completed in `7.74 s`.
- Generated 1024x1024 PNGs were decoded and visually inspected: both prompts ("glass observatory on Mars at sunrise" and "red ceramic vase with blooming plum blossoms") rendered cleanly with expected subjects, lighting, and zero NaN or corruption artifacts.

## Notes

- **Memory usage**: Loading the 80B MoE weights in BF16 (`TP=4 + EP`) uses ~45.4 GiB per worker (`48.8–49.1 GiB` total device HBM including ~3.4 GiB CANN baseline). During 1024x1024 inference, peak HBM reaches `62.6–62.8 GiB` (~95.5% of 64 GiB) under default `TORCH_SDPA` and drops to `61.0–61.2 GiB` in steady state under Ascend FIA paged KV. Note that the very first warmup request under paged KV transiently spiked to `65,448 MiB` on one NPU before settling to `60.95–61.25 GiB` on steady-state runs.
- **Key flags**:
    - `--dtype bfloat16`: required on Ascend NPU; `vllm_omni/diffusion/models/hunyuan_image3/autoencoder.py` notes FP16 scalar rounding issues on Ascend.
    - `LD_PRELOAD=libjemalloc.so.2`: avoids glibc heap corruption during NPU runtime process shutdown (per `docker/Dockerfile.npu`).
    - `--init-timeout 1800 --stage-init-timeout 1200` and `HCCL_CONNECT_TIMEOUT=1800`: prevents startup timeouts while loading ~169 GB of weights across 4 ranks.
    - `--enforce-eager`: keeps DiT execution deterministic and avoids graph-capture instability; DiT graph mode is unvalidated on 910B2.
    - `kv_cache_memory_bytes: 1073741824` (Profile B): required because BF16 `max_seq_len=22800` needs `0.7 GiB` of KV cache; the 512 MiB setting from the CUDA recipe raises `ValueError` during KV cache planning.
- **Known limitations**:
    - Two-stage co-resident AR+DiT serving (`vllm_omni/deploy/hunyuan_image_3_moe.yaml`) requires 8 NPUs and cannot fit on 4x 64 GiB Ascend 910B2 in BF16.
    - FP8 / NVFP4 quantization paths from the CUDA recipe are unsupported on Ascend 910B2 (no native FP8 tensor cores); BF16 is the qualified precision.
    - `max_num_seqs=1` is required for DiT serving on 64 GiB cards due to tight ~2.7–4.2 GiB HBM headroom.
    - Repeated `seed=42` DiT runs under distributed `TP=4 + EP` BF16 produced visually consistent images with minor byte-level PNG differences (e.g., mean pixel `140.47` vs `140.71`) due to non-deterministic BF16 collective reduction order.
    - First request warmup includes CANN operator compilation (~27–29 s even for 4 denoising steps).

## Supported features

| Feature | Status for this profile | Shared guide |
| --- | --- | --- |
| OpenAI-compatible Chat Completions (image output) | Qualified for DiT-only T2I at 1024x1024 (BF16, `TP=4 + EP`) | [HunyuanImage-3.0 GPU recipe](./HunyuanImage-3.0-Instruct.md) |
| Scheduler-managed paged KV (Ascend FIA) | Qualified with `kv_cache_memory_bytes=1073741824` (`>= 1 GiB`) and `FLASH_ATTN` | [Paged KV Cache](../../docs/user_guide/diffusion/paged_kv_cache.md) |
| AR-only ACL graph replay (`FULL`) | Qualified offline via `hunyuan_image3_ar_a2_graph.yaml` (`TP=4`) | [x_to_text example](../../examples/offline_inference/x_to_text/x_to_text.py) |
| TP=2 + SP=2 / TP=2 + CFG=2 / FP8 / NVFP4 | Unvalidated on 4x 910B2 (FP8/NVFP4 unsupported on 910B2) | [Parallelism overview](../../docs/user_guide/diffusion/parallelism/overview.md) |
| Two-stage co-resident AR + DiT | Unsupported on 4x 64 GiB NPU (requires 8 NPUs in BF16) | [AR+DiT deploy config](../../vllm_omni/deploy/hunyuan_image_3_moe.yaml) |
| CPU / layerwise offload | Not needed for standalone DiT or AR on 4x 64 GiB; unvalidated | [CPU offload](../../docs/user_guide/diffusion/cpu_offload.md) |
