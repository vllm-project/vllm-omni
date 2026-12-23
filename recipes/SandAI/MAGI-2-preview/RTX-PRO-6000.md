# MAGI-2 Preview on four NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs

[Prepare FlashInfer and the checkpoint](README.md#prepare-the-nvidia-runtime) first.
Run on one host with four visible GPUs.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800 VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800 \
vllm serve "$MAGI2_CKPT" --omni --model-class-name Magi2Pipeline \
  --num-gpus 4 --tensor-parallel-size 1 --ulysses-degree 4 \
  --host 127.0.0.1 --port 8091
```

[Verify serving](README.md#verify-serving) from another terminal.
