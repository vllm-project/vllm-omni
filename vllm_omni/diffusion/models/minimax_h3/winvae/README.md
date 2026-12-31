# MiniMax-H3 WinVAE Decoder

WinVAE is an opt-in (`default=False`), training-free sliding-window and
grid-register decoder fast path for `MiniMaxH3VideoVAE` (36-layer
`ViT3DDecoder`) and `MiniMaxH3ImageVAE` (24-layer 2D ViT decoder). It runs on
the unmodified stock VAE weights and replaces overlapping 256px spatial
patch-tiling with a single overlap-free pass.

Because WinVAE replaces overlapping tiled decoding with sliding-window
attention, anchored grid registers, and pure-spatial 16px patch-edge
deblocking, it is an **approximate (non-bit-exact)** acceleration path
(~36–43 dB PSNR / 0.982–0.992 SSIM on 50-step hard-case videos; ~33–41 dB PSNR
/ 0.972–0.991 SSIM on 2K/4K images against the tiled reference). The encoder,
audio VAE, `ops/vae/`, and default decode paths are unchanged when disabled.

## Usage

WinVAE is a service-startup setting, not a per-request parameter. Merge the
desired keys into `--additional-config` (following the same `additional_config`
pattern as `lightvae/`):

```bash
# MiniMax-H3 Video VAE
--additional-config '{"video_vae_winvae": true}'

# MiniMax-H3-Image VAE
--additional-config '{"image_vae_winvae": true}'
```

## Configuration options

| `additional_config` key | Default | Description |
| --- | --- | --- |
| `video_vae_winvae` / `image_vae_winvae` | `false` | Enable opt-in WinVAE decoding for Video or Image VAE. |
| `video_vae_winvae_grid_stride` / `image_vae_winvae_grid_stride` | `12` (video) / `8` (image) | Spatial stride (in latent tokens) between Exact-RoPE register anchor boxes. |
| `video_vae_winvae_halo_lat` / `image_vae_winvae_halo_lat` | `4` | Even non-negative seam halo (in latent tokens; `4` = 64px) for multi-GPU 2D split-halo parallelism. |
| `video_vae_winvae_deblock_16px` / `image_vae_winvae_deblock_16px` | `true` | Apply per-frame pure-spatial 16px patch-edge coherent deblocking (zero temporal mixing). |
| `video_vae_winvae_experimental_devices` / `image_vae_winvae_experimental_devices` | `false` | Opt in to experimental `triton_generic` dispatch on unvalidated GPUs (Ada SM89, Blackwell SM100/SM120, ROCm). |

## Decoder selection and precedence

| Configuration | Behavior |
| --- | --- |
| WinVAE omitted / `false` | Preserves the default tiled decoder path unchanged. |
| `video_vae_winvae=true` with stock FP16 decoder | Installs WinVAE on `MiniMaxH3VideoVAE` (works with both resident and file-backed offload; skipped on `encode_only` stages) and skips bundled NVFP4 auto-discovery. |
| `video_vae_winvae=true` with explicit `video_vae_decoder`, MXFP8, or LiteVAE active | Logs a warning and keeps the explicit custom or quantized decoder. |
| `image_vae_winvae=true` | Installs WinVAE 2D on `MiniMaxH3ImageVAE` (replacing tiled CUDA-graph decode for resolutions larger than 256px). |

## Architecture

WinVAE sits alongside `lightvae/` and `vae.py` while keeping `ops/vae/`
dedicated purely to bit-exact fused operators:

- `decoder.py`: `WinVAEConfig`, `resolve_winvae_config`, fused
  norm/RoPE/scaled-residual kernels, single-pass overlap-free `ViT3DDecoder`
  runner, and aspect-aware 2D split-halo multi-GPU `parallel_tiling`
  (`halo_lat=4` = 64px, zero inter-layer communication).
- `image_decoder.py`: Opt-in Image WinVAE runner (`install_h3_image_winvae`,
  default `grid_stride=8`) for `MiniMaxH3ImageVAE`'s 24-layer 2D ViT decoder,
  reusing `_WinVAETransformerBlock`, 2D `t_lat=1` Triton attention, 16px
  deblocking, and 2D split-halo multi-GPU `group` parallelism.
- `attention.py`: Hardware-pluggable 3D clamped `16x16xT` sliding-window +
  Exact-RoPE 4-anchor smoothstep `log(w)` grid-register attention registry
  (`WIN3D_ATTENTION_BACKENDS`), including Hopper SM90 pure-Triton
  (`cuda_sm90_triton` in `attention_sm90.py`), SM80 Triton (`cuda_sm80_triton`),
  cross-GPU Triton (`triton_generic`), and a memory-safe pure-PyTorch fallback
  (`PYTORCH_FALLBACK_BACKEND`).
- `attention_sm90.py`: Hopper SM90 pure-Triton interior-first L1-table 3D
  attention backend (`BLOCK_M=64`, tight `3×3`/`5×2`/`4×3` tiling, 4 CTAs/SM
  at 25% occupancy, 3-stage `cp.async` pipelining, zero external dependencies).
- `deblock.py`: Pure-spatial, per-frame vectorized `16px` patch-edge coherent
  deblocking (`deblock_patch_edges_2d`, `deblock_16px=True`) with automatic
  scale alignment (`transform_rev.std` / `pixel_std`) and zero temporal mixing
  across frames.

## Supported scope and fallback

| Modality | Topology | Validated Hardware & Active Backend | Status |
| --- | --- | --- | --- |
| Video (`t_lat >= 2`) | Single GPU | 1× NVIDIA A100 SM80 (`cuda_sm80_triton`), 1× NVIDIA H200 SM90 (`cuda_sm90_triton`) | Validated |
| Video (`t_lat >= 2`) | Multi-GPU 2D split-halo (`parallel_tiling`) | 2× NVIDIA H200 SM90 (`cuda_sm90_triton`) | Validated |
| Image (`t_lat == 1`) | Single GPU | 1× NVIDIA A100 SM80 (`cuda_sm80_triton`), 1× NVIDIA H200 SM90 (`triton_generic`) | Validated |
| Image (`t_lat == 1`) | Multi-GPU 2D split-halo (`group`) | 2× NVIDIA A100 SM80 (`cuda_sm80_triton`, landscape/portrait/2K/4K + unsupported-split fallback) | Validated |
| Video / Image | Single or Multi-GPU | Unvalidated CUDA SM89+ (Ada/Blackwell) & ROCm (`triton_generic`) | Gated off by default; opt-in via `*_experimental_devices=true` |

- Default installation is gated to validated NVIDIA SM80 and SM90 GPUs. On CPU, SM<80, or unvalidated GPUs (unless `*_experimental_devices=true` is explicitly set), installation declines cleanly and preserves the stock tiled decoder.
- Small frames (`H_lat <= 16` and `W_lat <= 16`), batch sizes `B != 1`, training mode, unfactorizable multi-GPU splits, or non-autocast FP32 video decode fall back automatically to the reference tiled decoder.
- Multi-GPU decoding uses aspect-aware 2D split-halo partitioning (`parallel_tiling` for video; `group` for image) with zero inter-layer communication and a single `all_gather` + 2D feather blend.
