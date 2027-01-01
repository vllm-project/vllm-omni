# P-Image-OSS for text-to-image — H100

## Summary

- Vendor: PrunaAI
- Model: [`PrunaAI/P-Image-OSS`](https://huggingface.co/PrunaAI/P-Image-OSS), revision `e6030847022639fea1ca0a52cf7f945ba5ae8d07`
- Task: text-to-image (`t2i`)
- Mode: online serving through the OpenAI-compatible Images API, and offline through the shared text-to-image example
- Hardware: one NVIDIA H100 80 GB
- Recommended deployment: one GPU, all weights resident
- Maintainer: @dominicddl

## When to use this recipe

Serve P-Image-OSS text-to-image at its recommended 8 MP sizes on a single
H100. P-Image-OSS is the MiniMax-H3 DiT with a Qwen3-VL text encoder and a
ViT image decoder, distilled to eight steps without classifier-free guidance.

## Supported model contract

| Task | Endpoint | Inputs | Output |
| --- | --- | --- | --- |
| `t2i` | `POST /v1/images/generations` (JSON) | prompt | one image |

| Parameter | Contract |
| --- | --- |
| `prompt` | Required, at most 4096 tokens. Longer prompts return HTTP 400; they are not truncated. |
| `size` | `WxH` with both sides positive multiples of 32; default `2912x2912`. Other sizes return HTTP 400; they are not rounded. |
| `num_inference_steps` | Omit, or `8`. The checkpoint ships a fixed eight-step sigma grid. |
| `guidance_scale` | Omit, or `1`. The model runs without CFG. |
| `negative_prompt` | Not supported. |
| `n` | `1`. |
| `seed` | Optional; random when omitted. `generator_device=cpu` makes the noise independent of the GPU. |

The prompt is rendered as written. The upstream Diffusers pipeline rewrites
every prompt with a Qwen3.5-9B prompt upsampler first; this runtime does not
include the upsampler, so write detailed prompts.

The model card recommends these 8 MP sizes; smaller images show more artifacts
in faces, hands and small details:

| Aspect ratio | 1:1 | 4:3 | 3:4 | 3:2 | 2:3 | 16:9 | 9:16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Size | 2912x2912 | 3360x2496 | 2496x3360 | 3552x2368 | 2368x3552 | 3872x2176 | 2176x3872 |

Image editing is not supported yet.

## References

- Model card: <https://huggingface.co/PrunaAI/P-Image-OSS>
- Design discussion: [vllm-omni#9863](https://github.com/vllm-project/vllm-omni/issues/9863)
- Images API: [`docs/serving/image_generation_api.md`](../../docs/serving/image_generation_api.md)
- Offline example: [`examples/offline_inference/text_to_image`](../../examples/offline_inference/text_to_image/README.md)
- Supported models: [`docs/models/supported_models.md`](../../docs/models/supported_models.md)
- Feature matrix: [`docs/user_guide/diffusion_features.md`](../../docs/user_guide/diffusion_features.md)

## Hardware

- Accelerator: NVIDIA H100 80 GB HBM3, 79.6 GiB per GPU
- Number of devices: 1
- Device interconnect: not used
- Host memory: not material; no weights are offloaded
- Qualification scope: runtime-qualified on one GPU

The weights take 74.1 GiB on the GPU: a 33.1B-parameter DiT and a 4B text
encoder in BF16, plus the image decoder. An 8 MP request leaves about 2.6 GiB
free, so keep other processes off the GPU.

## Software environment

| Item | Version |
| --- | --- |
| OS | Debian GNU/Linux 12 |
| Python | 3.12.10 |
| Driver / CUDA | 620.70.10 / CUDA 13.2 |
| PyTorch | 2.14.0+cu132 |
| vLLM | 0.35.0 |
| Transformers | 5.25.1 |
| Diffusers | 0.42.1 |
| vLLM-Omni | source checkout with P-Image-OSS support |

## Command

Online serving:

```bash
vllm serve PrunaAI/P-Image-OSS --omni \
  --revision e6030847022639fea1ca0a52cf7f945ba5ae8d07 \
  --num-gpus 1 \
  --max-generated-image-size 8479744 \
  --host 0.0.0.0 --port 8000
```

Offline, with the shared example. Its defaults (50 steps, guidance 4.0) do not
apply to this model, so pass `--num-inference-steps 8 --guidance-scale 1.0`:

```bash
python examples/offline_inference/text_to_image/text_to_image.py \
  --model PrunaAI/P-Image-OSS \
  --prompt 'Documentary photograph of a bakery storefront at dawn, a chalkboard sign reading "OPEN", Kodak Portra 400' \
  --height 1024 --width 1024 --seed 42 \
  --num-inference-steps 8 --guidance-scale 1.0 \
  --output p_image_oss.png
```

The offline example takes no revision; it uses the revision your Hugging Face
cache resolves for `main`.

## Verification

```bash
curl -s http://localhost:8000/v1/models | jq -r '.data[].id'
# PrunaAI/P-Image-OSS

curl -s http://localhost:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model": "PrunaAI/P-Image-OSS",
       "prompt": "Documentary photograph of a bakery storefront at dawn, a chalkboard sign reading \"OPEN\", Kodak Portra 400",
       "seed": 42, "response_format": "b64_json"}' \
  | jq -r '.data[0].b64_json' | base64 -d > check.png
```

`check.png` should be a 2912×2912 image of the prompt.

## Notes

- Memory usage: 77.0 GiB peak at 8 MP on an 80 GB H100; no other process
  should share the GPU.
- Key flags: `--max-generated-image-size 8479744` caps requests at 2912×2912
  pixels, the largest recommended size; larger requests return HTTP 400.
  Sizes above 8 MP were not run.
- Known limitations: no prompt upsampler, no image editing, no cache
  acceleration; `num_inference_steps` and `guidance_scale` are fixed.

## Qualification evidence

One bounded run on one H100 with the online command above: the default
FLASH_ATTN attention backend, BF16, concurrency 1, requests in sequence after
the startup warmup. Latency is the end-to-end HTTP time, including PNG encoding.
Memory is the device memory `nvidia-smi` reports every 100 ms; it includes the
CUDA context and memory the PyTorch allocator keeps reserved.

| Request | HTTP | Latency | Output |
| --- | --- | ---: | --- |
| default size, twice | 200 | 16.4 s, 15.8 s | 2912×2912 |
| `3872x2176` | 200 | 15.5 s | 3872×2176 |
| `1024x1024`, twice | 200 | 1.7 s, 1.8 s | 1024×1024 |
| `1000x1024` | 400 | — | `width must be a positive multiple of 32` |
| `num_inference_steps: 50` | 400 | — | fixed eight-step grid message |
| `2944x2944` | 400 | — | exceeds `--max-generated-image-size` |
| prompt `"   "` | 400 | — | `prompt must be a non-empty string` |
| custom `sigmas` | 400 | — | fixed sigma grid message |

- Startup: 47 s with the checkpoint already cached; loading the weights took 13 s.
- Memory: 74.1 GiB after loading the weights (the server's model-loading log);
  75.3 GiB idle after the warmup;
  77.0 GiB at the peak of the 8 MP requests, out of 79.6 GiB.
- Latency varies between runs: a separate run on the same H100 took
  14.6–16.8 s at the default size.
- Prompt limit: in two separate runs on one H100 with vLLM 0.36.0 and the same
  model, revision and size cap, a 4096-token prompt took 3.8 and 4.6 s at
  1024×1024, and 14.5 and 19.2 s at 2912×2912; prompts of 4097 and 60,000
  tokens returned HTTP 400.
- Offline example: the command above produced a 1024×1024 image in 49 s,
  including engine startup. Other sizes follow the same contract but were run
  only online.
- Fidelity: against the Diffusers reference with the prompt upsampler removed,
  run with the same seeds on the same H100, three 1024×1024 prompts gave SSIM
  0.884, 0.925 and 0.951, and four 2912×2912 prompt and seed pairs gave 0.617
  to 0.959 with the default FLASH_ATTN backend (0.706 to 0.941 with
  TORCH_SDPA). A rounding-only change inside the reference moves it by a
  similar amount: computing its AdaLN modulation and gated residual adds in
  float32, as vLLM-Omni does, gives SSIM 0.695 to 0.956 on the same images.
  The exception is bakery seed 42 at 2912×2912 with FLASH_ATTN, which scored
  0.617 against a floor of at least 0.695.
  Given the reference's inputs at each stage, the text embeddings are within
  0.07% relative error and the image decoder within 0.12%. The DiT velocity
  output is within 1–8% at each of the eight steps (the reference against its
  float32 variant: 1–6%); the exception is step 7 at 1024×1024, at 8.6% for a
  reason not yet identified. With the default FLASH_ATTN backend on vLLM
  0.35.0, the vLLM-Omni images were byte-identical across runs and between
  online and offline serving; TORCH_SDPA was not bit-identical between runs on
  one of the prompts. On vLLM 0.36.0, bakery seed 42 at 1024×1024 gave two
  different images across four server starts (SSIM 0.830 between them), for a
  reason not yet identified; repeats within one server were identical. The
  test is
  [`tests/e2e/accuracy/p_image_oss`](../../tests/e2e/accuracy/p_image_oss/test_diffusers_similarity.py).

## Supported features

| Feature | Status on this model | Guide |
| --- | --- | --- |
| Tensor parallel, sequence parallel | Not qualified | [Tensor parallel](../../docs/user_guide/diffusion/parallelism/tensor_parallel.md), [Sequence parallel](../../docs/user_guide/diffusion/parallelism/sequence_parallel.md) |
| CFG parallel, HSDP | Unsupported (no CFG; rejected at startup) | [CFG parallel](../../docs/user_guide/diffusion/parallelism/cfg_parallel.md) |
| Cache acceleration | Unsupported (step skipping garbles rendered text on the eight-step grid) | [Cache-DiT](../../docs/user_guide/diffusion/cache_acceleration/cache_dit.md) |
| CPU offload | Not qualified | [CPU offload](../../docs/user_guide/diffusion/cpu_offload.md) |
| `torch.compile` of the DiT | Off; the DiT runs eagerly | [Regional compilation](../../docs/user_guide/diffusion/regional_compilation.md) |
| LoRA | Not supported | [LoRA](../../docs/user_guide/diffusion/lora.md) |
| Quantization | Not qualified | — |
| Image editing, prompt upsampler | Not supported yet | — |
