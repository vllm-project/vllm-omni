# MiniMax H3 Video VAE Omni operators (experimental)

Set the boolean `minimax_h3_vae_use_omni_ops` in `--additional-config` to
enable the native H3 decoder's Omni RMSNorm and RoPE adapters:

```bash
vllm serve /path/to/MiniMax-H3/FL2VA --omni --trust-remote-code \
  --additional-config '{"minimax_h3_vae_use_omni_ops":true}'
```

The option defaults to `false` and accepts only JSON `true` or `false`, not
strings or integers. Both regular and decoder-only pipelines pass it to the
VAE's `use_omni_ops` constructor argument. Recreate the VAE or restart the
service after changing it. The former `MINIMAX_H3_VAE_USE_OMNI_OPS` environment
variable is no longer read. The option can also be enabled without INT8 for
separate operator validation and performance comparisons.

Installation requires a native decoder, an NPU target, and the Ascend NPU
platform. CPU-stored weights during initialization or offload do not prevent
installation. Encode-only VAEs, missing decoders, replacement NVFP4 decoders,
and non-NPU targets/platforms skip this adapter with a reason in startup logs.
Online VAE INT8 is a separate feature. When that feature is available, its
configuration restrictions still apply when combining both optimizations.

Affine RMSNorm uses the Omni NPU implementation backed by
`torch_npu.npu_rms_norm`. Non-affine Q/K RMSNorm with an explicit epsilon
uses the same NPU primitive with a fixed all-ones gamma buffer, without adding
checkpoint keys. Q/K normalization retains the remote code's FP32 input and
casts the result back to the original Q/K dtype.
Norms with a dynamic epsilon (`eps=None`) keep their original implementation.
RoPE uses `torch_npu.npu_rotary_mul` directly for nonempty FP16, BF16, or FP32
inputs on NPU, without requiring MindIE or restricting batch size to one.
Shared and per-batch coefficients are supported, and dimensions outside the
rotary prefix remain unchanged. Other devices, empty inputs, and unsupported
dtypes use the H3 native calculation. RMSNorm and RoPE remain separate kernels.
A selected kernel's runtime failure is
reported rather than silently switching implementations.

Q and K share the coefficient dtype conversion within one Attention call.
On Ascend 910B (A2) with `jit_compile=True`, inputs outside the published
JIT layout contract use the native calculation: the rotary width must be
128, batch and head counts must not exceed 1,000, and the product of the
broadcast axes must not exceed 1,024. The usual H3 rotary width of 48
therefore retains native arithmetic in this mode. Non-JIT execution keeps
the supported fused path. This selection does not change the process JIT mode.

`MINIMAX_H3_VAE_DECODER_VIT_ROPE_TORCH_COMPILE=1` retains the checkpoint
Attention forward and its selected RoPE implementation. Omni RMSNorm
replacement remains active. This checkpoint-owned environment flag accepts
`1`, `true`, `yes`, and `on`; set it before VAE construction. It is independent
of the JSON boolean Omni ops option.

Norm and Attention replacements occur after FP32 weight loading and before
online INT8 conversion, device-only placement, temporal patching, and residency
snapshots. Startup logs report adapter installation counts; RoPE dispatch logs
identify its backend and selection reason. CPU tests cover the switch, initialization order,
Attention/RoPE contracts, and mixed parameter residency. Combined NPU operator
accuracy, video quality, memory, and latency gains still require A2/A3
validation; CPU test results do not establish those gains.

When the separate online VAE INT8 feature is also installed, both can be enabled:

```bash
vllm serve /path/to/MiniMax-H3/FL2VA --omni --trust-remote-code \
  --additional-config '{"minimax_h3_vae_use_omni_ops":true}' \
  --diffusion-quantization-config '{"transformer":null,"video_vae":{"method":"int8","activation_scheme":"dynamic","is_checkpoint_int8_serialized":false},"text_encoder":null,"audio_vae":null,"default":null}'
```
