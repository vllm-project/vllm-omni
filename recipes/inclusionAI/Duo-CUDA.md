# Duo Distill audiovisual inference on CUDA

## Summary

- Vendor: inclusionAI.
- Model: [Duo 1.0 Distill](https://huggingface.co/inclusionAI/Duo-1.0-distill).
- Task: fixed-input audiovisual generation through the Duplex Realtime API.
- Profile: eight colocated CUDA devices; Intent TP4, Realization TP8, single-device Codec.

## When to use this recipe

Use this profile to reproduce short, BF16, four-step inference from the released
weights with supplied transcripts and video observations.

## Supported model contract

| Input | Output |
| --- | --- |
| Reference latent, video observations, and supplied transcript | Ordered blocks of 17 JPEG frames at 24 fps with matching stereo PCM16 at 32 kHz |

The example uses 320 × 384 video. Each output block spans 17/24 seconds.

## References

The [Duo inference guide](../../docs/user_guide/examples/online_serving/duo/README.md)
contains checkpoint preparation, reference encoding, the shared Python client,
and MP4 assembly. The [canonical implementation](https://github.com/inclusionAI/Duo)
describes the model protocol.

## Hardware and software

This is the eight-device functional profile in
[`duo_duplex.yaml`](../../vllm_omni/deploy/duo_duplex.yaml). Follow the
[CUDA installation guide](../../docs/getting_started/installation/gpu/cuda.inc.md)
for the Linux runtime matching vLLM 0.34.0. Device capacity and interconnect are
not separately qualified by this recipe; it makes no cross-platform speed claim.

## Command

After preparing the files and editing the model paths as described in the guide:

```bash
export VLLM_OMNI_DUO_SESSION_CONFIG="$PWD/docs/user_guide/examples/online_serving/duo/session.json"
vllm serve /models/duo-base/intent --omni --served-model-name duo \
  --deploy-config vllm_omni/deploy/duo_duplex.yaml --trust-remote-code
```

## Verification

Run the guide's three-block client and MP4 assembly commands. Expect 51 video
frames and approximately 2.125 seconds of both video and audio. Cancellation
starts a new epoch; the next committed observation resumes at block zero.

## Supported features and notes

| Feature | This profile |
| --- | --- |
| [Realtime sessions](../../docs/serving/realtime_duplex_api.md) | Ordered audio/video blocks, cancellation, and reopening on the same connection |
| Precision and sampling | BF16, four NFE, default `new` text RoPE |
| Input transcription | Supplied by the caller; ASR is outside this recipe |
| Performance scope | Short functional inference; sustained realtime throughput is not claimed |
