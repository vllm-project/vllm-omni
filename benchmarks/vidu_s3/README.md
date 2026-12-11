# Vidu S3 offline benchmark

Use `vllm-omni bench vidu-s3 --omni` to measure serial Avatar or Editing
requests through `Omni.generate`. You need vLLM-Omni with Vidu S3 support,
the Vidu S3 weights and their auxiliary assets, FFmpeg, PyAV, and a device
supported by the selected model variant. The command accepts local media
paths and a Hugging Face model ID or local snapshot.

```bash
vllm-omni bench vidu-s3 --omni \
  --model /path/to/Vidu-S3 --revision WEIGHTS_REVISION \
  --code-revision "$(git rev-parse HEAD)" \
  --variant avatar-mini --prompt "A presenter speaks to the camera." \
  --image portrait.png --audio speech.wav \
  --frames 25 121 --warmup 1 --num-requests 5 \
  --save-video --output-dir results/avatar-default
```

For Editing, use `--variant editing-mini --video source.mp4` and supply one
or two `--reference image.png` arguments. Use media long enough for
the requested frame count. For Pro or context parallel runs, set
`--tensor-parallel-size` and `--ulysses-degree` as appropriate.

Run the comparison as a second invocation with the same hardware, media,
prompt, seed, frame counts and warmup. Use a fresh output directory and
change just the model configuration under study. For example, on supported
Hopper hardware, add `--model-config '{"sm90_int8_kernel":true}'` and change
the output directory to `results/avatar-sm90-int8`. Compare attention
backends with `--attention-backend` where Vidu uses Omni attention. Ascend
uses native attention and rejects the override. Repeated requests reuse the same
conditioning inputs. To measure without the Vidu conditioning cache, use
`--model-config '{"conditioning_cache_size":0}'` in both arms.

## Results and profiling

- `results.json` records initialization time, each shape's first and
  subsequent warmup requests, raw timed requests and min/p50/max latency.
  Latency spans `Omni.generate` and excludes media decoding for validation
  and output file writes. Each sample is checked for a decodable MP4 with
  the expected video frame count and, for Avatar, an audio track.
- Peak memory is the diffusion response's primary-worker allocator
  **reserved** peak in MiB when available. It is neither the allocated peak
  nor a sum across workers. Each sample records actual resolution and FPS.
  The manifest includes input hashes, optional revision identifiers,
  configuration, and runtime metadata. A revision supplied for a local
  snapshot is recorded as provided.
- On CUDA or ROCm, add `--profile` to issue a separate warmed request for each shape after
  the latency samples. Native Chrome traces are stored under `traces/`.
  The per-trace JSON summary collects host duration and count for each
  `vidu_s3.*` stage annotation. CUDA work is asynchronous. Use the GPU
  events and flow links in the trace to attribute kernel duration, graph
  replay and transfers. Host annotations alone cannot establish GPU busy
  time. The ranges omit some host work, including model loads and MP4
  submissions. Profiled requests are excluded from latency and memory
  statistics. Traces can still be large. Use a short shape for profiling
  and run long latency comparisons separately.
- `--save-video` stores one measured MP4 per shape for paired output
  comparison. The benchmark validates container structure and frame count.
  Perceptual quality and audio alignment require a separate comparison.

Warmup is per shape within one Omni instance. A shape's first request can
reflect model loading, compilation, graph capture and disk-cache state. To
compare process startup or first-shape latency, use independent invocations
and match their cache state. Use one shape per invocation when comparing
absolute cold-start results.
