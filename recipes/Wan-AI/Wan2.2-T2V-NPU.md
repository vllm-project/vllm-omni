# Wan2.2 T2V A14B — 4x Ascend 910B2 (64GB)

> 4-NPU HSDP + Ulysses SP=2 + CFG=2 + 4-way VAE patch parallelism for 480p and native 720p text-to-video serving

## Summary

- Vendor: Wan-AI
- Model: `Wan-AI/Wan2.2-T2V-A14B-Diffusers`
- Task: Text-to-video (T2V) generation
- Mode: Online serving with the OpenAI-compatible synchronous Videos API (`POST /v1/videos/sync`)
- Hardware: 4x Huawei Ascend 910B2 (65,536 MiB HBM each, 256 GiB total)
- Maintainer: Community

## When to use this recipe

Use this recipe to serve the official CFG-enabled `Wan-AI/Wan2.2-T2V-A14B-Diffusers` MoE dual-14B checkpoint across **4x Ascend 910B2 (64 GiB each)** without CPU offload. Combining `--use-hsdp` with `--usp 2 --cfg-parallel-size 2` (`usp * cfg = 4`) and `--vae-patch-parallel-size 4 --vae-use-tiling` shards the dual 14B DiT weights across all four NPUs (~31.6 GiB idle HBM per card), executes positive and negative CFG branches in parallel, and keeps peak HBM at `39.9 GiB` (480p) and `43.8 GiB` (720p) with over 21 GiB of headroom per device.

For NVIDIA CUDA and Intel XPU profiles, see [`Wan2.2-T2V.md`](./Wan2.2-T2V.md).

## Supported model contract

| Profile | Required input | Qualified output | Sampling parameters | Endpoint |
| --- | --- | --- | --- | --- |
| 480p T2V | Text prompt (+ negative prompt) | 832x480, 81 frames, 16 fps (5.0625 s), H.264 MP4 | 40 steps, `guidance_scale=3.5`, `guidance_scale_2=4.0`, `boundary_ratio=0.875`, `flow_shift=12.0`, `seed=42` | `POST /v1/videos/sync` |
| 720p T2V | Text prompt (+ negative prompt) | 1280x720, 81 frames, 16 fps (5.0625 s), H.264 MP4 | 40 steps, `guidance_scale=3.5`, `guidance_scale_2=4.0`, `boundary_ratio=0.875`, `flow_shift=5.0`, `seed=42` | `POST /v1/videos/sync` |

Wan video lengths follow the temporal VAE contract (`4k+1` frames). The checkpoint generates video only (no audio track). Both resolutions run on the same server instance with batch size 1.

## References

- Upstream model card: <https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers>
- CUDA and XPU recipe for the same model: [`Wan2.2-T2V.md`](./Wan2.2-T2V.md)
- Ascend NPU installation guide: [`docs/getting_started/installation/npu.md`](../../docs/getting_started/installation/npu.md)
- Videos API guide: [`docs/serving/videos_api.md`](../../docs/serving/videos_api.md)
- Online T2V examples: [`examples/online_serving/text_to_video`](../../examples/online_serving/text_to_video)
- Offline T2V examples: [`examples/offline_inference/text_to_video`](../../examples/offline_inference/text_to_video)
- Community recipe tracker: [vllm-project/vllm-omni#2645](https://github.com/vllm-project/vllm-omni/issues/2645)

## Hardware

- Accelerator model and per-device memory: Huawei Ascend 910B2, 65,536 MiB (64 GiB) HBM per device
- Number of devices: 4 (256 GiB total HBM)
- Device interconnect: Full-mesh HCCS across all 4 NPUs (`npu-smi info -t topo` reported `HCCS` between every pair of visible NPUs 1, 3, 5, and 6)
- Host CPU and memory: 192x Kunpeng-920 (`aarch64`), 2.0 TiB RAM; CPU offload was not used
- Qualification scope: BF16, batch size 1, default Ascend `FLASH_ATTN` (`npu_fusion_attention`), eager mode, `--use-hsdp --usp 2 --cfg-parallel-size 2 --vae-patch-parallel-size 4 --vae-use-tiling`, 480p (`832x480`) and 720p (`1280x720`), 81 frames, 16 fps, 40 steps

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

Start the 4-NPU server from the repository root. Leave `MINDIE_SD_FA_TYPE` unset (see Known Limitations below), and raise both `VLLM_OMNI_DLO_DP_WAVE_TIMEOUT` and `VLLM_OMNI_VIDEO_SYNC_TIMEOUT` to `1800` when serving full 40-step 720p synchronous requests:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export LD_PRELOAD=libjemalloc.so.2
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export MULTI_STREAM_MEMORY_REUSE=2
export HCCL_CONNECT_TIMEOUT=1800
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800
unset MINDIE_SD_FA_TYPE

vllm serve Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --omni \
  --host 127.0.0.1 \
  --port 8093 \
  --use-hsdp \
  --usp 2 \
  --cfg-parallel-size 2 \
  --vae-patch-parallel-size 4 \
  --vae-use-tiling \
  --enforce-eager \
  --init-timeout 1800 \
  --stage-init-timeout 1200
```

### Generate a 480p video (`832x480`, 81 frames, 40 steps)

```bash
curl --fail-with-body -D t2v-480p-headers.txt \
  -X POST http://127.0.0.1:8093/v1/videos/sync \
  -F "prompt=Two anthropomorphic cats in comfortable boxing gear and bright gloves fight intensely on a spotlighted stage, cinematic lighting, smooth motion." \
  -F "negative_prompt=blurry, low quality, static, distorted, artifacts, watermark, text" \
  -F "width=832" -F "height=480" \
  -F "num_frames=81" -F "fps=16" \
  -F "num_inference_steps=40" -F "guidance_scale=3.5" \
  -F "guidance_scale_2=4.0" -F "boundary_ratio=0.875" \
  -F "flow_shift=12.0" -F "seed=42" \
  --output wan22-t2v-a14b-480p.mp4
```

### Generate a 720p video (`1280x720`, 81 frames, 40 steps)

```bash
curl --fail-with-body -D t2v-720p-headers.txt \
  -X POST http://127.0.0.1:8093/v1/videos/sync \
  -F "prompt=Two anthropomorphic cats in comfortable boxing gear and bright gloves fight intensely on a spotlighted stage, cinematic lighting, smooth motion." \
  -F "negative_prompt=blurry, low quality, static, distorted, artifacts, watermark, text" \
  -F "width=1280" -F "height=720" \
  -F "num_frames=81" -F "fps=16" \
  -F "num_inference_steps=40" -F "guidance_scale=3.5" \
  -F "guidance_scale_2=4.0" -F "boundary_ratio=0.875" \
  -F "flow_shift=5.0" -F "seed=42" \
  --output wan22-t2v-a14b-720p.mp4
```

## Verification

Check both generated MP4 files with `ffprobe`:

```bash
for video in wan22-t2v-a14b-480p.mp4 wan22-t2v-a14b-720p.mp4; do
  ffprobe -v error -select_streams v:0 -count_frames \
    -show_entries stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration \
    -of default=noprint_wrappers=1 "$video"
done
```

Expected stream metadata (observed verbatim on 4x Ascend 910B2):

```text
# wan22-t2v-a14b-480p.mp4
codec_name=h264
width=832
height=480
r_frame_rate=16/1
duration=5.062500
nb_read_frames=81

# wan22-t2v-a14b-720p.mp4
codec_name=h264
width=1280
height=720
r_frame_rate=16/1
duration=5.062500
nb_read_frames=81
```

### Validated results on 4x Ascend 910B2

Server initialization with warm local disk completed in `149 s` (`31,640–31,929 MiB` total device HBM per card, `28,249 MiB` per `vLLM-OmniDiff` worker). Independent 500 ms `npu-smi info` polling and synchronous response headers produced:

| Resolution | Run | Steps | HTTP | `X-Inference-Time-S` | Server peak | Per-card device peak (`npu-smi`) | MP4 size |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| 832x480, 81f | Warmup | 2 | 200 | 16.531 s | 31,768 MB | 37,512–37,801 MiB | 1,268,822 B |
| 832x480, 81f | Run 1 | 40 | 200 | 255.434 s | 33,722 MB | 39,629–39,915 MiB | 2,397,116 B |
| 832x480, 81f | Run 2 | 40 | 200 | 255.500 s | 33,636 MB | 39,543–39,829 MiB | 2,397,116 B |
| 1280x720, 81f | Run 1 | 40 | 200 | 1056.089 s | 37,568 MB | 43,475–43,761 MiB | 4,030,354 B |

Output integrity and visual checks:

- **Byte-identical determinism**: both 480p runs with `seed=42` produced the exact same SHA-256 checksum (`27e5076d21eeb25f1f033330fe346898815ced76238a5739b772c5c55cb020b4`).
- **Full frame decode & motion**: OpenCV decoded all 81 frames cleanly for both 480p (`mean=64.52`, `std=72.21`, consecutive-frame `motion_mae_mean=10.411`) and 720p (`mean=39.12`, `std=48.60`, `motion_mae_mean=8.827`).
- **Visual inspection**: extracted mid-frames from both 480p and 720p videos showed two anthropomorphic cats wearing boxing shorts and red/blue gloves fighting on a spotlighted stage with clean lighting and no artifacts.
- **Compute saturation**: during 720p denoising (`~26.3 s/step`), `npu-smi info` observed 98–100% AICore utilization and ~400 W power draw across active NPUs.

## Notes

- **Memory usage**: HSDP shards the dual 14B DiT transformers across all four NPUs so post-load idle memory is `31.6–31.9 GiB` per card (`28,249 MiB` per worker process). Peak HBM reaches `39.9 GiB` at 480p and `43.8 GiB` at 720p, leaving >21 GiB free per card.
- **Key flags and environment variables**:
    - `--use-hsdp --usp 2 --cfg-parallel-size 2`: balances positive/negative CFG across two 2-NPU Ulysses sequence-parallel groups (`usp * cfg = 4`) while sharding weights across all 4 cards.
    - `--vae-patch-parallel-size 4 --vae-use-tiling`: parallelizes 3D VAE decoding across all four NPUs and bounds decode memory.
    - `MULTI_STREAM_MEMORY_REUSE=2`: required on PyTorch NPU when using HSDP/FSDP2 to avoid the multi-stream memory reuse bug ([pytorch/pytorch#147168](https://github.com/pytorch/pytorch/issues/147168)).
    - `VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800` and `VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800`: required for 40-step 720p synchronous requests (~1056 s); with the default 600 s timeout, 720p aborts at step 23/40 with HTTP 504 (`DLO DP collective wave timed out after 600.0s`).
    - `LD_PRELOAD=libjemalloc.so.2`: avoids glibc heap corruption on NPU process shutdown.
    - `flow_shift=12.0` is used for 480p and `flow_shift=5.0` for 720p.
- **Known limitations**:
    - **Do not set `MINDIE_SD_FA_TYPE=ascend_laser_attention` with `mindiesd 3.3.4`**: tested on this checkout and failed at the first diffusion attention call with `RuntimeError: [MIE06E000001] Parameters invalid. The 'layout':BSND is not supported. The list of supported options is ['BNSD']`. Leaving `MINDIE_SD_FA_TYPE` unset routes cleanly to Ascend `FLASH_ATTN` (`npu_fusion_attention`).
    - Starting from denoising step 3, PyTorch NPU logs a harmless fallback warning (`aten::_linalg_solve_ex.result` falls back to CPU in the UniPC multistep scheduler for tiny solver tensors).
    - Compiled mode (omitting `--enforce-eager`), `--usp 4` (distilled no-CFG checkpoints), Cache-DiT/TeaCache, and concurrent batches (`max_num_seqs > 1`) are unvalidated on 4x Ascend 910B2 in this recipe.
    - Output MP4 files contain video only; this checkpoint does not generate audio.

## Supported features

| Feature | Status for this profile | Shared guide |
| --- | --- | --- |
| OpenAI-compatible Videos API | Qualified for synchronous T2V at 480p and 720p | [Videos API](../../docs/serving/videos_api.md) |
| HSDP + Ulysses SP=2 + CFG=2 | Qualified on 4x Ascend 910B2 (`MULTI_STREAM_MEMORY_REUSE=2`) | [Parallelism overview](../../docs/user_guide/diffusion/parallelism/overview.md) |
| VAE patch parallelism + tiling | Qualified with `--vae-patch-parallel-size 4 --vae-use-tiling` | [VAE parallelism and tiling](../../docs/user_guide/diffusion/parallelism/vae_parallelism.md) |
| MindIE-SD Laser Attention | Incompatible on `mindiesd 3.3.4` (`BSND` layout rejected); use default Ascend `FLASH_ATTN` | [Ascend NPU installation](../../docs/getting_started/installation/npu.md) |
| Cache-DiT / TeaCache | Unvalidated on 4x Ascend 910B2 | [Cache-DiT](../../docs/user_guide/diffusion/cache_acceleration/cache_dit.md), [TeaCache](../../docs/user_guide/diffusion/cache_acceleration/teacache.md) |
| CPU or layerwise offload | Not needed on 4x 64 GiB (>21 GiB headroom per card) | [CPU offload](../../docs/user_guide/diffusion/cpu_offload.md) |
