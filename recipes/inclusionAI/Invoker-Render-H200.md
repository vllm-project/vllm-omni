# Invoker-Render 1.0 on NVIDIA H200

## Summary

Use inclusionAI's [Invoker-Render 1.0](https://huggingface.co/inclusionAI/invoker-render-1.0)
to render the appearance of a reference image along a motion sequence supplied as RGB proxy frames.
This community-maintained recipe covers offline inference, file serving and interactive video on four H200s.
The model ID is `inclusionAI/invoker-render-1.0`.

## Supported model contract

| Input or output | Requirement |
| --- | --- |
| Appearance | One 1344×768 RGB image and the frozen prompt from the bundle |
| Proxy file | The bundle's canvas (448×256 in the reference setup), 24 FPS, `17*N+5` frames with `N >= 2`, up to 1024 frames and 384 MiB of decoded RGB |
| Live proxy | Two initial 17-frame packets, then the negotiated continuation sizes and an explicit EOS |
| Output | One 1344×768 video on a 24 FPS media timeline, one output frame per source frame |
| Sampling | Four Euler steps, shift 12, no classifier-free guidance, one active request per group |

| Deployment | Configuration |
| --- | --- |
| Offline and file API | BF16 TP4, full forward, request overlay below |
| Live | TP4, step execution, FP8 DiT block projections with BF16 attention, TAE proxy encoder and TP4 decoder |

## Hardware

The test host has NVIDIA H200 GPUs with 141 GB each, NVLink and approximately 2 TiB of host RAM.
Four devices participated in the recorded runs. Host capacity describes that machine, not a minimum.
The base `invoker_render.yaml` uses TP1 and Ulysses8 on eight devices. That layout remains unverified here.

## Software environment

Use the [source installation guide](../../docs/getting_started/installation/README.md) for the current checkout.
CPU validation used Ubuntu 22.04, Python 3.12, vLLM 0.35.0 and PyTorch 2.14.0+cu130.
The earlier GPU smoke run at `482de665d` used vLLM 0.34.0, PyTorch 2.14.0+cu130 and NVIDIA driver 570.133.20.
That run used the earlier TP communicator. Real-weight validation with standard diffusion TP remains pending.

## Prepare assets

Download the DiT configuration, index, and checkpoint shards from the root of the
[model repository](https://huggingface.co/inclusionAI/invoker-render-1.0). Follow the
[CodeWorldModel deployment guide](https://github.com/inclusionAI/CodeWorldModel/blob/86c952f6a37a82afbc391db2572b4d94ce332438/docs/INFERENCE.md#prepare-a-bundle)
to gather the matching H3 encoders, causal decoder, artifact manifest, and silence asset, then run
`invoker_render.py prepare`. Use `--deployment-profile reference`, `--no-fuse-first-denoise`, and
`--dit-norm-quality exact`, and select `omni-h3-cwm-diffusers-execution.json` as the execution config for the
released weights. The decoder adapter follows the CodeWorldModel causal ViT window and checkpoint layout.
Keep the asset paths referenced by the bundle accessible. Save `encoders.recipe.system_prompt`
from the artifact in `prompt.txt`. The examples use `first.png` and a lossless `proxy.mkv`.

## Offline inference

From the repository root, save this overlay as `invoker-requests.yaml`. It keeps the four-device
layout and selects full forwards for file requests.

```yaml
base_config: vllm_omni/deploy/invoker_render_streaming_4gpu.yaml
stages:
  - stage_id: 0
    step_execution: false
    streaming_output: false
```

```python
from pathlib import Path

from PIL import Image

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(
    model="/models/invoker-render/bundle",
    deploy_config="invoker-requests.yaml",
    trust_remote_code=True,
)
try:
    outputs = omni.generate(
        {
            "prompt": Path("prompt.txt").read_text().strip(),
            "modalities": ["video"],
            "multi_modal_data": {"image": Image.open("first.png"), "video": "proxy.mkv"},
        },
        OmniDiffusionSamplingParams(seed=42),
    )
    print(outputs[0].images[0].shape)
finally:
    omni.close()
```

## Serve Video Files

```bash
vllm serve /models/invoker-render/bundle --omni --trust-remote-code \
  --deploy-config invoker-requests.yaml \
  --served-model-name invoker-render --port 8091
```

```bash
curl --fail-with-body http://127.0.0.1:8091/v1/videos/sync \
  -F 'model=invoker-render' -F 'seed=42' -F 'prompt=<prompt.txt' \
  -F 'input_references=@first.png;type=image/png' \
  -F 'input_references=@proxy.mkv;type=video/x-matroska' \
  -o output.mp4
```

`POST /v1/videos` accepts the same fields. Retrieve the output through the existing video job API.
The proxy video determines the output frame count. For a video URL, the API probes one frame and the model
reads the full source file within the proxy decode limits.

## Stream Live Proxy Frames

Start a four-GPU streaming server as shown below and connect to `WS /v1/realtime/video`.
Send the reference image, frozen prompt, and seed in `session.start`.

- `video.start.proxy` returns the canvas dimensions, `fps`, `packet_frames`, `tail_frames`, and initial `credit_frames`.
- `session.proxy.append` carries `input_seq`, `frame_start`, `num_frames`, `eos`, and a strictly increasing `capture_ms`
  timestamp for each frame. Follow the JSON immediately with an RGB24 binary message containing pixels in `T,H,W,3`
  order. Send at least two regular 17-frame packets before the final five-frame EOS packet.
- `session.proxy.credit` returns `accepted_frames`, `consumed_frames`, `next_input_seq`, and `credit_frames`. The client
  subtracts sent but unacknowledged frames from its credit. Playback time follows source frame indices on the 24 FPS timeline.
- With a TAE bundle, set `extra_params.invoker_render_paired_packets` to `true` when starting a session to negotiate
  shorter continuation packets. Send the two regular bootstrap packets first, then use the repeating sizes advertised
  in `video.start.proxy.continuation_packet_frames`. The final packet uses its assigned continuation size and sets `eos`.
- `video.chunk_metadata` reports separate `generation_chunk_index` and `transport_chunk_index` values, along with the
  associated `source_frame_start` and `source_frame_count`. Binary messages carry fMP4 data. The server sends
  `session.done` after it drains the stream at EOS and finishes muxing. `session.stop` cancels the request.

See the [interactive racing example](../../examples/online_serving/invoker_render_game/README.md) for browser integration.

### Four-GPU Streaming

The BF16 streaming profile sets `parallel_config.tensor_parallel_size: 4` to shard the DiT using
[diffusion tensor parallelism](../../docs/user_guide/diffusion/parallelism/tensor_parallel.md). The profile also enables
packed FlashAttention windows in the causal decoder and batched AdaLN cache checks.
The last BF16 live smoke attempt stopped during initialization. The successful live run used the FP8 command below.

```bash
vllm serve /models/invoker-render/bundle --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/invoker_render_streaming_4gpu.yaml \
  --served-model-name invoker-render --port 8091
```

To use the lightweight TAE proxy encoder, prepare a separate CodeWorldModel bundle with
`--proxy-encoder tae --tae-weights /models/taeh3_official.pth`. The reference image uses the H3 VAE.
Use the bundle path in the same serving command. Set `invoker_render_decoder_tp: true` under `cache_config`
to shard the causal decoder across the same TP ranks.
With paired packets, `cache_config.invoker_render_stateful_tae: true` reuses the encoder's temporal state instead of
encoding the padded prefix again. This experimental setting can change latent values.

`cache_config.invoker_render_recent_latents` controls how many recent latent positions the model retains
when preparing subsequent windows after bootstrap. The default is 12. A lower value reduces attention
work and can change the rendered scene during continuation.

Use the four-GPU FP8 streaming profile with a TAE bundle. It runs the decoder with TP4, retains four recent
latent positions after bootstrap, and keeps AdaLN weights on the GPUs. The command quantizes the DiT block
projections and uses BF16 attention.

```bash
vllm serve /models/invoker-render/bundle-tae --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/invoker_render_streaming_4gpu_fp8.yaml \
  --diffusion-quantization-config '{"method":"fp8","ignored_layers":["condition_proj","token_refiner.*","final_layer.*"]}' \
  --served-model-name invoker-render --port 8091
```

## Verification

For a 175-frame input, offline inference should print a shape of `(175, 768, 1344, 3)`.
Check the synchronous response with FFmpeg.

```bash
ffprobe -v error -count_frames -select_streams v:0 \
  -show_entries stream=width,height,avg_frame_rate,nb_read_frames -of json output.mp4
```

Expect 1344×768, `24/1` and 175 decoded frames. Confirm that the final live media chunk
accounts for all source frames before `session.done`. In the earlier 175-frame smoke run,
the highest sampled device memory was 72,287 MiB for offline and file generation and 65,869 MiB
for FP8 streaming. The 24 FPS timeline describes playback. Generation can be slower.

## Supported features

| Feature | Scope |
| --- | --- |
| [Execution modes](../../docs/user_guide/diffusion/execution_modes.md) | Full forward for files and single-request step execution for live input |
| [Tensor parallelism](../../docs/user_guide/diffusion/parallelism/tensor_parallel.md) | TP4 for the DiT and optional decoder sharding across the same ranks |
| [Sequence parallelism](../../docs/user_guide/diffusion/parallelism/sequence_parallel.md) | Keep `ring_degree=1`. The four-GPU profiles use `ulysses_degree=1`. |
| [Quantization](../../docs/user_guide/quantization/overview.md) | Online FP8 only, with the exclusions in the live command |
| [Feature compatibility](../../docs/user_guide/feature_compatibility.md) | No frame interpolation or CFG. Stateful proxy encoding needs TAE and paired packets. |
