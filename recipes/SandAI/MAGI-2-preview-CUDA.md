# MAGI-2 Preview with FlashInfer on four NVIDIA GPUs

Use this recipe with the vLLM-Omni checkout containing the CUDA implementation
of `Magi2MultiHeadMoE`. The released Preview checkpoint uses 256-wide expert
heads. All CUDA routed experts require the FlashInfer operator on SM90, SM100,
or SM120/121. The stock v0.34.0 image needs the pinned source mount below.
SM89 GPUs, including L4 and L20X, cannot run this operator. MUSA uses its
own backend. With TP1 and
Ulysses SP4, each rank owns three heads and exchanges tokens through NCCL.

## Prepare the checkpoint and sources

Start in the root of the vLLM-Omni checkout. The commands use the CUDA 13
v0.34.0 image, the Preview checkpoint (approximately 274 GiB), and the
[FlashInfer operator](https://github.com/flashinfer-ai/flashinfer/pull/10199).
Use a fresh work directory on a volume accessible to Docker.

```bash
export OMNI_SRC="$(git rev-parse --show-toplevel)"
export MAGI2_WORK=/mnt/models/magi2
export MAGI2_CKPT="$MAGI2_WORK/checkpoint"
export MAGI2_FI="$MAGI2_WORK/flashinfer"
export MAGI2_IMAGE=vllm/vllm-omni@sha256:9ebe23bf849e2cc2c0d474db6fbb964ca81ba0cee912b8c21b4bd38b5d1c0791

mkdir -p "$MAGI2_WORK"
hf download sand-ai/MAGI-2-preview \
  --revision 2dea51b64db47ee5b4402d36fd90829a0c58913b \
  --include 'preview/*' 'text_encoder/*' 'vae/*' 'turbo_vae/*' 'stable-audio-open-1.0/*' \
  --local-dir "$MAGI2_CKPT"
git init -q "$MAGI2_FI"
git -C "$MAGI2_FI" fetch --depth 1 https://github.com/flashinfer-ai/flashinfer.git \
  5d3c1b99c23dce52b07428a7726c743048c6257b
git -C "$MAGI2_FI" checkout --detach FETCH_HEAD
```

On RTX PRO 6000, the FlashInfer revision above supports the released
checkpoint's 256-wide heads. The additional 512-wide SM120 test cases use
the [extended FlashInfer revision](https://github.com/lishunyang12/flashinfer/commit/d32020a583a51c5a2ff03a624e8a6dfd813f98a5).
To run those cases, select that revision in the source mount.

```bash
git -C "$MAGI2_FI" fetch --depth 1 https://github.com/lishunyang12/flashinfer.git \
  d32020a583a51c5a2ff03a624e8a6dfd813f98a5
git -C "$MAGI2_FI" checkout --detach FETCH_HEAD
```

Set `MAGI2_TEST_SM120_WIDE=1` when running
`tests/diffusion/models/magi2/test_flashinfer_moe.py` with this extended revision.

## Start the service

Choose four GPUs on one node. The pipeline stages its auxiliary components
from host memory. With an unsharded text encoder, the output rank moves its
DiT shard to the host during prompt encoding. Allow host memory for the
checkpoint-layout expert weights on each rank and for these transfers.

```bash
docker run --rm --gpus '"device=0,1,2,3"' --ipc=host \
  -p 127.0.0.1:8091:8091 \
  -v "$OMNI_SRC:/opt/omni-src:ro" -v "$MAGI2_FI:/opt/fi-src:ro" \
  -v "$MAGI2_CKPT:/checkpoint:ro" \
  -e PYTHONPATH=/opt/omni-src:/opt/fi-src -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800 -e VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800 \
  "$MAGI2_IMAGE" vllm serve /checkpoint --omni --model-class-name Magi2Pipeline \
  --num-gpus 4 --tensor-parallel-size 1 --ulysses-degree 4 --ulysses-a2a-backend auto \
  --host 0.0.0.0 --port 8091
```

Once `/health` returns HTTP 200, use the generation and `ffprobe` commands for
your system. Each profile also identifies the pinned experimental adapter used
for its recorded 540p timings and videos.

- [H200 requests and output checks](MAGI-2-preview-H200.md#generate-and-check-a-clip)
- [B200 requests and output checks](MAGI-2-preview-B200.md#generate-and-check-a-clip)
- [RTX PRO 6000 requests and output checks](MAGI-2-preview-RTX-PRO-6000.md#generate-and-check-a-clip)

The [B200 direct head-EP experiment](MAGI-2-preview-B200.md#replay-the-paired-requests)
has a separate instrumented server and replay procedure.
