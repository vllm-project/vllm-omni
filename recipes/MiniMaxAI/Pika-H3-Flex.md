# Pika H3 Flex

Generate a 768p video with stereo audio using the official six-step BF16
Pika adapter. The example uses one NVIDIA B300 and writes a draft that the
[Regenerate IC recipe](../Efficient-Large-Model/Open-H3-Regenerate-2K-IC.md) can
refine to 2K or UHD.

## Before you start

Use the [vLLM-Omni CUDA installation guide](../../docs/getting_started/installation/gpu.md#build-wheel-from-source)
with a checkout that includes Pika H3 Flex. The example was run with vLLM 0.35.0,
PyTorch 2.14.0+cu132, Diffusers 0.42.1 and Transformers 5.22.0. You also need
`curl` and disk space for the native H3 weights.

## Serve

Start the server in one terminal. The first start downloads the Pika adapter
and the matching native MiniMax-H3 FL2VA checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 \
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VAE_LEGACY_TEMPORAL=1 \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600 PYTORCH_ALLOC_CONF=expandable_segments:True \
vllm serve Pika-Labs/Pika-H3-Flex --omni --trust-remote-code \
  --revision 3ff166447d5edb1406107ab8370c42000ce173e4 \
  --task-type fl2va --num-gpus 1 --tensor-parallel-size 1 \
  --text-encoder-tp-size 1 --vae-use-tiling --enforce-eager \
  --diffusion-attention-backend CUDNN_ATTN \
  --init-timeout 2400 --stage-init-timeout 2400 \
  --host 127.0.0.1 --port 8000
```

## Generate a draft

Once the server is ready, run this in a second terminal. Keep `prompt.txt`
and `pika-draft.mp4` together if you plan to refine the draft with IC.

```bash
cat > prompt.txt <<'EOF_PROMPT'
A cinematic wildlife close-up in a mossy bamboo forest after a light rain. A red panda carefully walks across a wet fallen log toward the camera. The camera glides backward smoothly while the panda pauses and turns its ears toward a faint sound. Fine hairs catch warm morning sunlight. One continuous shot with quiet birdsong, dripping water and the soft patter of paws.
EOF_PROMPT

curl --fail-with-body --max-time 3600 http://127.0.0.1:8000/v1/videos/sync \
  --form-string "prompt=$(cat prompt.txt)" \
  -F 'size=1344x768' -F 'num_frames=124' -F 'fps=24' -F 'seed=42' \
  -F 'num_inference_steps=6' \
  -F 'extra_params={"task":"t2va","aspect_ratio":"16:9","flow_shift":12,"audio_flow_shift":3}' \
  --output pika-draft.mp4
```

Expect a 1344×768 MP4 with 124 frames at 24 fps and stereo 32 kHz audio.
The fixed Pika endpoint loads its adapter at scale 1 and uses six steps,
CFG 1, and video/audio shifts of 12/3. Omit request LoRA and custom timestep
or sigma grids.

## Condition on an image or keyframe

Use the H3 [conditioning API](MiniMax-H3.md) to supply first or last
keyframes with `task=fl2va`. For mixed references, start a server with
`--task-type ref2va` and submit `task=ref2va`. The example below submits
one image to the Ref2VA server.

```bash
curl --fail-with-body --max-time 3600 http://127.0.0.1:8000/v1/videos/sync \
  --form-string 'prompt=The person in Image 1 smiles and waves. Soft room ambience.' \
  -F 'input_reference=@reference.png' \
  -F 'seconds=5' -F 'size=832x480' -F 'fps=24' -F 'seed=42' \
  -F 'extra_params={"task":"ref2va","flow_shift":12,"audio_flow_shift":3}' \
  --output pika-reference.mp4
```

## Use local weights

Download the native base and adapter for the partition you want to serve.
Use `Ref2VA` and `ref2va` in place of `FL2VA` and `fl2va` for Ref2VA.

```bash
hf download MiniMaxAI/MiniMax-H3 \
  --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --include 'FL2VA/**' --local-dir ./models/MiniMax-H3
hf download Pika-Labs/Pika-H3-Flex \
  fl2va/manifest.json fl2va/adapter.safetensors LICENSE NOTICE \
  --revision 3ff166447d5edb1406107ab8370c42000ce173e4 \
  --local-dir ./models/Pika-H3-Flex
```

In the serve command, use `./models/Pika-H3-Flex` as the model path and add
`--additional-config '{"pika_base_model_path":"./models/MiniMax-H3"}'`. Keep
the adapter's `manifest.json` next to `adapter.safetensors`.

To select the adapter per request, serve the native H3 partition and pass
`--lora-path ./models/Pika-H3-Flex/fl2va --lora-scale 1`. Add
`-F 'lora={"name":"pika","path":"./models/Pika-H3-Flex/fl2va","scale":1}'` to
the draft request. A request scale of 0 restores the base H3 sampling
configuration. If using the offline step API, set `num_inference_steps=6`
explicitly.

## Reference precision

For numerical investigation, `minimax_h3_reference_numerics=true` in
`--additional-config` selects the reference precision settings. Use the
native, unquantized base with eager single-GPU execution, fixed `TORCH_SDPA`
attention, the original FP32 video decoder, and no approximate cache.

## Validation

The [B300 recording and reproduction files](https://github.com/lishunyang12/vllm-omni/releases/tag/pr9777-pika-ic-837701736)
cover the six-step T2VA command above and both subsequent IC requests. The
record includes the prompt, pinned model revisions, runtime, and decoded
media properties.
