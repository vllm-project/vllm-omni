# Kandinsky ImageSR 2.0 on NVIDIA A800

## Summary

| Model | Task | Mode | Hardware |
| --- | --- | --- | --- |
| `kandinskylab/Kandinsky-ImageSR-2.0` | Image enhancement and super-resolution | Offline and HTTP serving | 1× NVIDIA A800 80 GB |

## When to use this recipe

Use this profile to enhance an image at its original resolution or enlarge it
by 2× or 4× in one flow step.

## Supported model contract

| Input or setting | Supported values |
| --- | --- |
| Images | One input image and one output image per request |
| `upscale_factor` | `1`, `2`, or `4`. Default `4`. |
| `creativity` | Integer `0` to `8`. Default `4`. Lower values preserve fine details and text more closely. |
| `num_inference_steps` | Omit or set to `1`. The model runs one flow step per tile. |
| Output dimensions | Input width and height after EXIF orientation, multiplied by the scale factor |
| Entrypoints | Offline `Omni.generate` and multipart `/v1/images/edits` |

## References

[Kandinsky Lab pipeline](https://github.com/kandinskylab/kandinsky-image-sr/tree/328b8a2ea9f71b76233439f5e29f07581e754ac3) ·
[Original BF16 checkpoint](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/44f95143faaac940723baba66e82ad01e8f0cba7)

## Hardware

One NVIDIA A800 80 GB with BF16 eager execution.

## Software environment

| Component | Verified version |
| --- | --- |
| Operating system | Ubuntu 22.04.5 LTS |
| Python | 3.12.13 |
| NVIDIA driver and CUDA runtime | 595.45.04 and 13.0 |
| PyTorch | 2.14.0+cu130 |
| vLLM | 0.34.0 |
| vLLM-Omni | ImageSR integration based on `f0e6d4ec7` |
| Diffusers | 0.42.0 |
| Transformers | 5.22.0 |

## Install

Install vLLM-Omni with the matching vLLM runtime using the
[installation guide](../../docs/getting_started/installation/README.md). In the
same environment, install the Kandinsky Lab package and download the BF16
checkpoint.

```bash
python -m pip install \
  'kandinsky-image-sr @ git+https://github.com/kandinskylab/kandinsky-image-sr.git@328b8a2ea9f71b76233439f5e29f07581e754ac3' \
  'transformers==5.22.0'
hf download kandinskylab/Kandinsky-ImageSR-2.0 \
  --revision 44f95143faaac940723baba66e82ad01e8f0cba7 \
  --local-dir ./Kandinsky-ImageSR-2.0
```

## Offline inference

Save the following Python snippet and run it with `CUDA_VISIBLE_DEVICES=0`.
Place `input.png` beside the script or update its path.

```python
from PIL import Image

from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def main():
    omni = Omni(model="./Kandinsky-ImageSR-2.0", dtype="bfloat16", enforce_eager=True, max_num_seqs=1)
    try:
        with Image.open("input.png") as image:
            outputs = omni.generate(
                {"prompt": "", "multi_modal_data": {"image": image}},
                OmniDiffusionSamplingParams(
                    extra_args={"upscale_factor": 2, "creativity": 4},
                ),
            )
        outputs[0].images[0].save("upscaled.png")
    finally:
        omni.close()


if __name__ == "__main__":
    main()
```

## Online serving

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve ./Kandinsky-ImageSR-2.0 --omni \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 --served-model-name kandinsky-imagesr \
  --host 127.0.0.1 --port 8000
```

Upload one image to `/v1/images/edits` with a placeholder `prompt`. Leave `size`
at `auto` to derive it from the input dimensions and the scale factor. If you
specify `size`, give the exact scaled dimensions.

```bash
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F 'model=kandinsky-imagesr' \
  -F 'image=@input.png' \
  -F 'prompt=enhance image' \
  -F 'upscale_factor=2' \
  -F 'creativity=4' \
  -o imagesr.json
python - <<'PY'
import base64
import json
from pathlib import Path

result = json.loads(Path("imagesr.json").read_text())
Path("upscaled.png").write_bytes(base64.b64decode(result["data"][0]["b64_json"]))
PY
```

## Verification

After either example, check that the output is a readable PNG and that the
example's 2× factor doubled both image dimensions.

```bash
python - <<'PY'
from PIL import Image, ImageOps

with Image.open("input.png") as source:
    width, height = ImageOps.exif_transpose(source).size
with Image.open("upscaled.png") as output:
    assert output.format == "PNG"
    assert output.size == (2 * width, 2 * height)
    output.verify()
PY
```

### End-to-end tests

The original checkpoint has no tiny-model builder. With the optional package
installed and the BF16 checkpoint downloaded, run the offline and HTTP tests
on one CUDA GPU. They compare decoded RGB to the official pipeline at 1×, 2×,
and 4×. The rectangular input exercises overlapping tiles at 4×.

```bash
KANDINSKY_IMAGESR_MODEL_PATH="$PWD/Kandinsky-ImageSR-2.0" CUDA_VISIBLE_DEVICES=0 \
  python -m pytest tests/e2e/{offline_inference,online_serving}/test_kandinsky_imagesr_2_0.py
```

### Offline comparison

From the repository root, convert the 1024×1024 test image to RGB and resize it
with Pillow LANCZOS. The official reference call below uses the package and
local checkpoint revisions pinned in the installation commands.

```python
import torch
from kandinsky_image_sr import KandinskyImageSRPipeline
from PIL import Image

with Image.open("tests/assets/hidream_o1/hidream_o1_baseline.png") as source:
    image = source.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
image.save("input-256.png")

pipeline = KandinskyImageSRPipeline.from_pretrained(
    "./Kandinsky-ImageSR-2.0", local_files_only=True, dtype=torch.bfloat16
).to("cuda")
reference = pipeline(image=image, upscale_factor=4, creativity=4, output_type="pil").images[0]
reference.save("reference-4x.png")
```

Run the Omni offline example in a separate process with `input-256.png` as its
input and `upscale_factor=4`. Keep `creativity=4` in both calls.

For a timing comparison, run two warmups and six serial requests per runtime.
Measure from invocation to the returned 1024×1024 PIL image after model
initialization. Sample device memory via NVML every 20 ms and subtract the
idle usage measured before loading each runtime.

## Supported features

| Feature | Configuration |
| --- | --- |
| Execution | Full-request BF16 eager execution on one GPU |
| Parallelism and quantization | The pipeline requires one device and unquantized BF16 weights. |
| Diffusion caching | TeaCache and Cache-DiT are disabled for this pipeline. |
| Acceleration | See the [diffusion feature matrix](../../docs/user_guide/diffusion_features.md#imagegen). |
