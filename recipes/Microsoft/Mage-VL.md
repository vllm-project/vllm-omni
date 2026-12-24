# Mage-VL offline inference

> Upstream reference scripts for offline image, video and streaming segment inference.

## Summary

- Vendor: Microsoft
- Model: [`microsoft/Mage-VL`](https://huggingface.co/microsoft/Mage-VL)
- Task: Offline image understanding, video understanding, and streaming segment inference
- Mode: Offline wrapper around Microsoft's reference scripts (`examples/offline_inference/mage_vl/end2end.py`)
- Maintainer: Community

## Status

The [offline example](../../examples/offline_inference/mage_vl/end2end.py)
runs Microsoft's reference scripts for [Mage-VL](https://huggingface.co/microsoft/Mage-VL).
It can process images, videos and a sequence of video segments from a file.
The standalone WebSocket service and its Python session adapter have been removed.
There is no Mage-VL deployment for `vllm serve --omni`.

## Run the sample

Check out [Microsoft Mage](https://github.com/microsoft/Mage/tree/main/mage_vl)
and install its Mage-VL dependencies. `--task streaming` also requires
`mamba_ssm`; pass `--attn-impl sdpa` (or `eager`) if FlashAttention 2 is
unavailable. From the vLLM-Omni repository root, point `MAGE_REPO_DIR` at that
checkout. The examples use the sample media included with Mage and the
`microsoft/Mage-VL` checkpoint.

```bash
export MAGE_REPO_DIR=/path/to/Mage
python examples/offline_inference/mage_vl/end2end.py --task image
python examples/offline_inference/mage_vl/end2end.py --task video --video-backend frames
python examples/offline_inference/mage_vl/end2end.py --task streaming --max-segments 4
```

Use `--video-path` to select a local video or `--image-path` for an image.
Add `--dry-run` to inspect the generated command without loading the model.
