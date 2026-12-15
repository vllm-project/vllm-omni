# SenseNova-U1.5 on AMD Instinct

## Summary

- Vendor: SenseNova
- Model: `sensenova/SenseNova-U1.5-8B-MoT`, with the 8-step distilled LoRA
- Task: text-to-image, image editing, image and text understanding
- Mode: offline examples and `vllm serve --omni`
- Hardware: 1x AMD Instinct MI325X
- Maintainer: Community

This recipe runs [`sensenova/SenseNova-U1.5-8B-MoT`](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT)
and its 8-step distilled LoRA on one AMD Instinct MI325X (`gfx942`, 256 GiB).
The model, commands and request formats are the same as in the
[CUDA recipe](./SenseNova-U1.5.md); this file covers what is specific to ROCm
and the MI325X evidence. MI300X shares the `gfx942` code path; the runs below
were not repeated on it.

Text-to-image, image editing, the 8-step distilled LoRA and online image and
text understanding all run unmodified in BF16. One thing differs from CUDA:
the paged K/V decode path needs vLLM's bundled FlashAttention extension,
which is CUDA-only. On ROCm the pipeline falls back to the regular cache on
its own; `VLLM_OMNI_SENSENOVA_PAGED_DECODE` has no effect.

## Supported model contract

The contract is the one of the [CUDA recipe](./SenseNova-U1.5.md); the table
lists what was run on the MI325X.

| Task | Entrypoint | Input | Output |
| --- | --- | --- | --- |
| Text-to-image | `examples/offline_inference/text_to_image/text_to_image.py` | one prompt | 1024x1024 image (`--width`/`--height`) |
| Text-to-image, distilled LoRA | same, `--lora-path ... --lora-backend distill`, 8 steps, cfg 1.0 | one prompt | 1024x1024 image |
| Image editing | `examples/offline_inference/image_to_image/image_edit.py` | one prompt and one image | 2048x2048 image unless the request sets `height`/`width` |
| Image understanding | `vllm serve --omni`, chat completions | one prompt and one image | text, 512 output tokens by default |
| Text understanding | `vllm serve --omni`, chat completions | one prompt | text, 512 output tokens by default |

Deployment profile: 1x MI325X, BF16, TP=1, eager, batch 1.

## Supported features

| Feature | Status on MI325X | Guide |
| --- | --- | --- |
| BF16 | Tested | |
| 8-step distilled LoRA (`distill` backend) | Tested | [LoRA](../../docs/user_guide/diffusion/lora.md) |
| Think mode | Tested in image editing | |
| Paged K/V decode | Not available: falls back to the regular cache | |
| Online FP8 | Not tested | [ROCm online FP8](../../docs/user_guide/quantization/rocm_online_fp8.md) |
| Multi-GPU (TP/SP/CFG parallel) | Not tested | [Parallelism](../../docs/user_guide/diffusion/parallelism/overview.md) |

## Environment

The runs used the vLLM-Omni AMD CI image with vLLM-Omni at commit
`4fcbae0d9e6fc2e1383c0540ed711b48dcee694b`.

| Component | Version |
| --- | --- |
| Image | `rocm/vllm-omni:e1d3986225697e7761eca14790f59b647bb4f704` |
| OS | Ubuntu 22.04 (container), Linux 6.8 host |
| Host driver | `amdgpu` 6.19.14 |
| vLLM | `0.35.0` |
| PyTorch | `2.13.0+rocm10.0.0` |
| Transformers | `5.22.0` |
| Python | `3.12.16` |
| `sensenova/SenseNova-U1.5-8B-MoT` revision | `4bc5fb9bcaebd7d47985c65c1312fd83f674966f` |
| `sensenova/SenseNova-U1.5-8B-MoT-LoRAs` revision | `ff23360313d9e9b7f290ec4be4fa22863e96c7e3` |

The runs set no ROCm runtime switches: `VLLM_ROCM_USE_AITER` and
`DIFFUSION_ATTENTION_BACKEND` were left unset, as in the image. The diffusion
attention backend resolved to `FLASH_ATTN` by platform default, and layers
that pass a dense 4D mask fall back to SDPA, as the example and server logs
show. Apart from GPU selection and the Hugging Face cache, the runs set only
`VLLM_WORKER_MULTIPROC_METHOD=spawn` and, for the expandable-segments LoRA row
below, the two allocator variables.

See the [ROCm installation guide](../../docs/getting_started/installation/gpu/rocm.inc.md)
for the container setup (`/dev/kfd` and `/dev/dri` passed through).

## Commands

These are the BF16 commands of the [CUDA recipe](./SenseNova-U1.5.md#1x-a800-80gb)
that were run on the MI325X, from the repository root. Online FP8 was not
evaluated on ROCm.

Download the pinned checkpoint and the distilled LoRA, and launch from the downloaded snapshot so a later change on the Hub does not swap the weights:

```bash
MODEL=$(hf download sensenova/SenseNova-U1.5-8B-MoT --revision 4bc5fb9bcaebd7d47985c65c1312fd83f674966f --quiet)
LORA=$(hf download sensenova/SenseNova-U1.5-8B-MoT-LoRAs SenseNova-U1.5-8B-MoT-LoRA-8step.safetensors \
    --revision ff23360313d9e9b7f290ec4be4fa22863e96c7e3 --quiet)
```

Text-to-image. Its output is the input of the editing and `img2text` commands
below:

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
    --model "$MODEL" \
    --prompt "Close portrait of an elderly woman by a farmhouse window, warm natural light." \
    --width 1024 --height 1024 \
    --seed 42 --num-inference-steps 50 --cfg-scale 4.0 \
    --extra-body '{"think": false, "cfg_norm": "none", "timestep_shift": 3.0, "t_eps": 0.02}' \
    --output sensenova_u15_t2i.png
```

Image editing:

```bash
python examples/offline_inference/image_to_image/image_edit.py \
    --model "$MODEL" \
    --prompt "Turn this into an oil painting" \
    --image sensenova_u15_t2i.png --resolution 1024 \
    --seed 42 --num-inference-steps 25 --cfg-scale 4.0 \
    --extra-args '{"think": true, "img_cfg_scale": 1.0, "cfg_norm": "none", "timestep_shift": 3.0}' \
    --output sensenova_u15_edit.png
```

8-step distilled LoRA:

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
    --model "$MODEL" \
    --lora-path "$LORA" --lora-backend distill \
    --prompt "Close portrait of an elderly woman by a farmhouse window, warm natural light." \
    --width 1024 --height 1024 \
    --seed 42 --num-inference-steps 8 --cfg-scale 1.0 \
    --extra-body '{"think": false, "cfg_norm": "none", "timestep_shift": 3.0, "t_eps": 0.02}' \
    --output sensenova_u15_lora8.png
```

Online understanding:

```bash
vllm serve "$MODEL" --omni --port 8091

python examples/online_serving/sensenova_u1/openai_chat_client.py \
    -s http://127.0.0.1:8091 -m img2text -i sensenova_u15_t2i.png -p "Describe this image."
python examples/online_serving/sensenova_u1/openai_chat_client.py \
    -s http://127.0.0.1:8091 -m text2text -p "What is the capital of France? Answer in one word."
```

## Qualification evidence

Each command above ran on one MI325X, BF16, TP=1, eager, batch 1: one warm-up
run, then three measured runs. Every offline run is a fresh process; the online
requests go to one server, one warm-up request then three timed requests per
kind. The model tests `tests/diffusion/models/sensenova_u1/`
gave 134 passed and 5 skipped: four paged-decode tests need the CUDA-only
FlashAttention extension, and `test_cached_vision_grid_has_no_device_scalar_reads`
is gated to NVIDIA and XPU (it passes on the MI325X with the gate removed).

| Case | Latency, mean (min-max) | Device peak (GiB) | Output |
| --- | ---: | ---: | --- |
| Text-to-image, 1024x1024, 50 steps, cfg 4.0, think off | 4.53 s (4.52-4.55) | 35.1 | portrait as prompted |
| Image editing, 25 steps, cfg 4.0, think on | 19.14 s (19.10-19.23) | 38.8-39.3 | same subject and layout, oil-painting style, 2048x2048 |
| 8-step distilled LoRA, 1024x1024, cfg 1.0, default allocator | 0.85 s (0.82-0.91) | 35.1-35.6 | sharp, not blown out |
| 8-step distilled LoRA, same, expandable segments | 0.86 s (0.82-0.87) | 34.9 | same image as the default allocator |
| Online `img2text`, `Describe this image.` | 5.82 s (5.74-5.92) | 35.2 | describes the woman, the log wall and the red house outside; cut at the default 512 output tokens, inside the thinking section |
| Online `text2text`, capital of France | 1.37 s (1.36-1.38) | 35.2 | `Paris` |

Each row runs the command above for its case. Offline latency is the example's
`Total generation time`, online latency the client wall time. Device memory is
the peak of each run above its idle `rocm-smi` reading, sampled every second;
the online rows share one server. The timing and sampling wrapper is `bench.sh`
in the release (see Reproduce).
The two LoRA rows differ only in the allocator: the expandable-segments run
sets both `PYTORCH_HIP_ALLOC_CONF` and `PYTORCH_CUDA_ALLOC_CONF` to
`expandable_segments:True`. Their peaks are similar, and the two settings
produce bitwise-identical images. The generated images are bitwise identical
across the measured runs. The image-editing command passes
`--resolution 1024`, which the SenseNova pipeline does not read: without
`height` and `width` in the request it uses its default 2048x2048 on every
platform.

These numbers come from three measured runs per case on a single MI325X. Pixel
accuracy against a reference, FP8, multi-GPU and think-on long generations were
not evaluated.

### Reproduce

The scripts and raw records are in the
[`sensenova-u15-rocm-evidence` release](https://github.com/ZJLi2013/vllm-omni/releases/tag/sensenova-u15-rocm-evidence):
the generated images, the two understanding answers, the model test log, the
example and server logs and `SHA256SUMS`. `run.sh <gpu>` runs the model tests,
the three offline commands and the online requests with paged decode on and
off; `measure.sh <gpu>` runs the vision-grid test with its gate removed;
`bench.sh <gpu>` produces the table above (warm-up plus three measured runs per
case, its logs, images and `rocm-smi` samples prefixed `e2_`), and
`e2_stats.py` reduces them to `e2_stats.json`. Node paths
in the release are replaced by `<workdir>`, `<HF_HOME>` and `<data>`.
