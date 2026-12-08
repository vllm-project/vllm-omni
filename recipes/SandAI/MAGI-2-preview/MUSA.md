# MAGI-2 Preview on Moore Threads MTT S5000

The upstream MUSA qualification ran text-to-video with audio on eight MTT S5000
80 GiB cards. It used four-way Ulysses sequence parallelism and two-way
classifier-free guidance parallelism. MAGI-2 uses its MUSA expert backend on
these devices. [Upstream MUSA test plan and results](https://github.com/vllm-project/vllm-omni/pull/8498)

## Generate a clip

Install the MUSA SDK, vLLM-MUSA, torchada and vLLM-Omni using the MThreads
MUSA tab in the [GPU installation guide](../../../docs/getting_started/installation/gpu.md).
Set `MAGI2_CKPT_ROOT` to the local `sand-ai/MAGI-2-preview` checkpoint. From
the repository root, run this offline request with all eight cards visible.

```bash
python examples/offline_inference/text_to_video/text_to_video.py \
  --model "${MAGI2_CKPT_ROOT:?Set MAGI2_CKPT_ROOT to the local Preview checkpoint}" \
  --model-class-name Magi2Pipeline \
  --prompt "A golden retriever running through a sunlit meadow, cinematic camera movement" \
  --height 256 --width 448 --num-frames 125 --fps 12.5 --num-inference-steps 100 --seed 42 \
  --ulysses-degree 4 --cfg-parallel-size 2 \
  --extra-body '{"seconds":10,"resolution":"272p"}' --output magi2_272p.mp4
```

The recorded run used vLLM 0.28.0, MATE FlashAttention 3 version 0.2.7 and
Triton 3.2.0, with compatibility and model patches listed in the upstream
report. Its hardware results apply to that environment. [Recorded software and patches](https://github.com/vllm-project/vllm-omni/pull/8498)
