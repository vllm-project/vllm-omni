# Vidu S3 streaming on Ascend 950DT (A5)

Stream Avatar and Editing videos over the `/v1/realtime/video` WebSocket endpoint.
Mini uses one 950DT. Pro uses four 950DT devices with tensor parallelism.
Both tasks use the released quantized weights by default. The A5 path uses
`npu_quant_matmul` for INT8 dot products with INT32 accumulation. Mini and
the shared refiners apply the checkpoint scales in A5-specific K-group tiles.
The Pro backbone unpacks its W4A8 weights before the dense and routed expert
projections.

To load a BF16 backbone, set `stages[0].model_config.backbone_precision` to
`bf16` in a copy of the deployment YAML. Offline callers can pass the same
field in `Omni(model_config=...)`. This selects `<variant>/backbone/bf16/`.
The refiner defaults to the released INT8 checkpoint. Set
`model_config.refiner_precision` to `bf16` only with a complete BF16 export
in `refiner/<task>/bf16/`.

Avatar Mini and Pro load the DAC audio encoder on the A5 text encoder device
by default. Set `stages[0].model_config.dac_device` to `"cpu"` to keep DAC on CPU
without moving T5 or Wav2Vec2, or specify an NPU such as `"npu:0"`. If DAC runs
out of NPU memory during loading or encoding, it retries on CPU and stays there.

Remove `enable_a5_dac` from existing configurations before startup. Replace
`enable_a5_dac: false` with `dac_device: "cpu"`. For the former `true` setting,
omit `dac_device` to use the default. If you already specify `dac_device`, keep
that setting and remove the old key.

## Prepare the environment

Follow the [NPU installation guide](../../docs/getting_started/installation/npu.md)
and [prepare a local Vidu S3 snapshot](./Vidu-S3-Ascend.md#prepare-a-local-snapshot)
for the task and size you want to serve. The commands below use the quantized
checkpoints.

## Online MXFP8 quantization

To quantize the BF16 backbone at load time, add this block to the Vidu
stage in a copy of the Mini or Pro deployment YAML:

```yaml
engine_extras:
  diffusion_quantization_config:
    transformer:
      method: mxfp8
```

This selects `<variant>/backbone/bf16/` for both Avatar and Editing.
`mxfp8` quantizes the attention and dense MLP projections and the Pro
routed experts. The refiner uses its configured checkpoint precision
(INT8 by default). For offline inference, pass
`quantization_config={"transformer": {"method": "mxfp8"}}` to `Omni`.

### MXFP8 weight layout

The default weight layout is `nd`. To use FRACTAL_NZ, add
`mxfp8_weight_format: nz` to the stage's existing `model_config` alongside
`model_variant`. Enable online MXFP8 for the backbone, the refiner or both.
The loader packs only the selected MXFP8 projections after sharding, including
Pro expert FC1 and FC2 for native TP and MindIE-SD TP or EP. Activations and
scales stay in ND. With CPU offload, weights may need repacking on each
transfer back to the NPU. Use `nd` or omit the setting to restore the default.

### Online MXFP8 for the refiner

To convert the released W8A8 refiner on Ascend 950DT, set the `refiner`
component explicitly. The following configuration enables both components.
Omit `transformer` to quantize only the refiner.

```yaml
engine_extras:
  diffusion_quantization_config:
    transformer:
      method: mxfp8
    refiner:
      method: mxfp8
```

For offline inference with only the refiner converted, pass
`quantization_config={"refiner": {"method": "mxfp8"}}` to `Omni`.
Keep `refiner_precision` at its default `int8`. The loader reads
`refiner/<task>/quantized/`, applies the original FP32 scale to each group
of 64 or 128 INT8 weights, then passes one BF16 matrix at a time to
the online MXFP8 loader. This adds work at model load and leaves the
checkpoint files unchanged. Activations are quantized at inference time.

Only the W8A8 attention and MLP projections are converted. The upscaler,
embeddings and modulation layers retain their original precision. A global
MXFP8 setting or a `transformer` entry alone leaves the refiner unchanged.
A serialized MXFP8 refiner and a BF16 source refiner are unsupported for
this conversion.

### Override individual projections

Prefixes match complete path segments. For example, `vidu_blocks.1` does
not select `vidu_blocks.10`. Unknown active components and overrides that
match no supported projection in the selected variant raise an error.
The longest matching prefix wins. For example, this configuration keeps
the first video QKV projection in each component at BF16 and quantizes
its sibling output projection to MXFP8.

```yaml
engine_extras:
  diffusion_quantization_config:
    transformer:
      method: mxfp8
    transformer.vidu_blocks.0.self_attention.x_qkv: null
    refiner:
      method: mxfp8
    refiner.vidu_blocks.0.self_attention.x_qkv: null
```

Global defaults apply only to the backbone. An explicit MXFP8 entry for
a refiner projection opts that projection into MXFP8. Once any refiner
projection opts in, the loader restores the W8A8 weights for the other
attention and MLP projections to BF16, including projections set to
`null`. Omit all refiner entries to keep the native INT8 path.

Offline Pro reloads and converts stage weights on each request by
default. Set `model_config.keep_models_resident` to `true` to reuse
the converted stages between requests if they fit in device memory.

## MindIE-SD FusedMoE for Pro

Avatar Pro and Editing Pro keep TP4 for attention and the text encoder.
The default TP expert backend is native and does not require MindIE-SD.
To use [MindIE-SD with non-gated GELU support](https://gitcode.com/Ascend/MindIE-SD/merge_requests/1108)
on four Ascend devices, install it and update the Pro stage as follows:

```yaml
tensor_parallel_size: 4
model_config:
  model_variant: avatar-pro
  moe_parallel_mode: tp
  moe_backend: fused
  backbone_precision: bf16
```

Use `editing-pro` for Editing. TP keeps all experts on each rank and splits
their intermediate width four ways. For EP, change `moe_parallel_mode` to
`ep`. EP defaults to `fused` when `moe_backend` is omitted. Each
rank loads one quarter of the experts and joins their four FFN shards.

The NPU platform selects the implementation through `additional_config.fused_moe.backend`.
Keep the default `mindiesd` for these pre-routed weights. A backend without
support for local weights raises an error before checkpoint loading.

Both MindIE-SD modes select BF16 source weights by default and reject W4A8.
They reuse Vidu's top-k scores and perform the output reduction once.

BF16 uses the same MindIE-SD interface on Ascend NPUs. The 910B4 (A2)
recipe uses native W4A8 experts by default. BF16 on 910B4 still needs
four-device validation with the full checkpoint. Online MXFP8 requires A5.

TP and EP use the same online MXFP8 layer selection for attention, dense
projections and routed experts. Use the prefix overrides above or
`transformer.ignored_layers` to exclude projections. Keep both expert
projections at the same precision. Both layouts use exact non-gated GELU.

## Start the server

Run one of the following commands from the repository root. Replace
`/path/to/Vidu-S3` with your checkpoint directory and put the
[official sample inputs](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets)
in `/media`. Both servers use the alias `vidu-s3` on port 8000.

For Avatar Mini on one device, run

```bash
ASCEND_RT_VISIBLE_DEVICES=0 vllm serve /path/to/Vidu-S3 --omni \
  --served-model-name vidu-s3 --host 127.0.0.1 \
  --deploy-config vllm_omni/deploy/vidu_s3_mini_realtime.yaml \
  --allowed-local-media-path /media
```

For Avatar Pro on four devices, run

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 vllm serve /path/to/Vidu-S3 --omni \
  --served-model-name vidu-s3 --host 127.0.0.1 \
  --deploy-config vllm_omni/deploy/vidu_s3_pro_realtime.yaml \
  --allowed-local-media-path /media
```

For Editing, copy the corresponding deployment YAML and change
`stages[0].model_config.model_variant` to `editing-mini` or `editing-pro`.
Start the server with that copy as `--deploy-config` and keep the same
`--served-model-name vidu-s3`. Editing requires FFmpeg on `PATH`.

## Send a WebSocket request

In a second terminal on the same host, run the client from the repository
root. Use the same request for Mini and Pro of the selected task.

For Avatar, run

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model vidu-s3 --no-helios-distilled-preset \
  --fps 24 --num-frames 37 --width 768 --height 1376 --seed 42 \
  --prompt 'The person looks toward the camera and speaks naturally with small head movements.' \
  --extra-params '{"image_path":"/media/avatar_example_image.png",
                   "audio_path":"/media/avatar_example_audio.wav","backbone_resolution":"512"}' \
  --output avatar.mp4
```

For Editing, run

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --model vidu-s3 --no-helios-distilled-preset \
  --fps 24 --num-frames 37 --width 832 --height 1248 --seed 42 \
  --prompt "$(cat /media/editing_example_prompt.txt)" \
  --extra-params '{"video_path":"/media/editing_example_source.mp4",
                   "reference_image_paths":["/media/editing_example_subject.webp",
                                            "/media/editing_example_background.png"],
                   "backbone_resolution":"512"}' \
  --output editing.mp4
```

## Validated 950DT streaming output

All four quantized variants completed a WebSocket request at
[commit `497ecd62`](https://github.com/vllm-project/vllm-omni/commit/497ecd621862fcb137387ea446b8f44aee25256c).
The server loaded that checkout through `PYTHONPATH` in the
`quay.io/ascend/vllm-omni:v0.35.0rc1-a5` image with vLLM 0.35.0, PyTorch 2.13.0
and TorchNPU 2.13.0.post1. The Pro runs used `HCCL_ALGO=allgather:mesh` and
`HCCL_DETERMINISTIC=strict`.

With seed 42 and backbone preset 512, all four sessions returned `session.done`.
Each MP4 decoded to 37 H.264 frames at 24 fps. Avatar produced 768 × 1376
video with 48 kHz AAC audio. Editing produced 832 × 1248 video without audio.

See the [recordings and WebSocket traces](https://github.com/booker123456/vllm-omni/blob/9fd24fbab0e4928af80357e9c8cee4e1926b5423/README.md)
and [run metadata and checksums](https://github.com/booker123456/vllm-omni/blob/9fd24fbab0e4928af80357e9c8cee4e1926b5423/recordings/results.json).
