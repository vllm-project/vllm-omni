# MAGI-2 Preview on four NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs

Serve the SandAI Preview checkpoint on one host with four NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs
(SM120, PCIe). This deployment uses BF16 weights, tensor parallel size 1 and
Ulysses sequence parallel size 4. A 540p request produces a 10-second video
with stereo audio.

## Prepare the checkpoint

Start in a vLLM-Omni environment with MAGI-2 Preview support and four visible
GPUs. You will also need the Hugging Face CLI (`hf`), `ffprobe`, about 274 GiB
for the checkpoint, and host RAM for auxiliary components during prompt encoding.

```bash
export MAGI2_CKPT=/mnt/models/MAGI-2-preview
hf download sand-ai/MAGI-2-preview \
  --revision 2dea51b64db47ee5b4402d36fd90829a0c58913b \
  --include 'preview/*' 'text_encoder/*' 'vae/*' 'turbo_vae/*' 'stable-audio-open-1.0/*' \
  --local-dir "$MAGI2_CKPT"
```

## Start the four-GPU service

Run the server in the same shell you used for the checkpoint. Send requests
from a second terminal on the same host.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800 VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800 \
vllm serve "$MAGI2_CKPT" --omni --model-class-name Magi2Pipeline \
  --num-gpus 4 --tensor-parallel-size 1 --ulysses-degree 4 \
  --host 127.0.0.1 --port 8091
```

## Generate and check a clip

When `/health` returns HTTP 200, send the one-step warm-up followed by the
100-step request at the same resolution.

```bash
(
  set -e
  curl --fail --silent --show-error http://127.0.0.1:8091/health
  for steps in 1 100; do
    curl --fail-with-body --silent --show-error --max-time 1800 \
      http://127.0.0.1:8091/v1/videos/sync \
      -F 'prompt=A red fox walks through fresh snow.' \
      -F 'seconds=10' -F 'size=896x512' -F 'num_frames=125' -F 'fps=12.5' \
      -F "num_inference_steps=$steps" -F 'seed=42' -F 'extra_params={"resolution":"540p"}' \
      -o "magi2-rtx-pro-6000-$steps.mp4" -w 'HTTP %{http_code}, %{time_total} seconds\n'
  done

  ffprobe -v error \
    -show_entries stream=codec_type,width,height,avg_frame_rate,nb_frames,sample_rate,channels \
    -of json magi2-rtx-pro-6000-100.mp4
)
```

Expect 125 frames at 896 × 512 and 12.5 fps (`25/2`), plus two audio channels
at 44.1 kHz. On the qualified four-GPU host, the warm-up took **127.64 s**
and the following 100-step request took **716.08 s** end to end.
SHA-256 `86c9abf64d48ba11ade2b4549d2528f6c4969876bf81482cd53b1aa10b6d983b`
