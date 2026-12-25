# JoyAI-VL-Interaction for streaming video interaction — RTX PRO 6000 Blackwell Max-Q

This recipe runs [JoyAI-VL-Interaction](./JoyAI-VL-Interaction.md) on one
96 GB RTX PRO 6000 Blackwell Max-Q (sm120). The visual duplex profile
needs one deploy override because the fused
Qwen3-TTS code predictor does not fit sm120 shared memory.

## Summary

- Vendor: JD (Joy Future Academy)
- Model: [`jdopensource/JoyAI-VL-Interaction-Preview`](https://huggingface.co/jdopensource/JoyAI-VL-Interaction-Preview)
- Task: per-tick proactive interaction over a live video stream
- Mode: online serving (visual duplex profile)
- Hardware: 1x NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition 96 GB
- Maintainer: Community

## Hardware

- Accelerator: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB
  (95.06 GiB usable), sm120, 300 W board limit
- Number of devices: 1
- Qualification scope: visual duplex profile on one GPU

## Software environment

- OS: Ubuntu 26.04
- Python: 3.12
- Driver: 615.71.09
- vLLM: 0.34.0 (PyTorch 2.14.0+cu130, FlashInfer 0.7.3)
- vLLM-Omni: `5e7571d55`

## Visual duplex profile

Save this overlay beside the bundled deployment files as
`vllm_omni/deploy/joyai_vl_interaction_duplex_sm120.yaml`:

```yaml
base_config: joyai_vl_interaction_duplex.yaml
platforms:
  cuda:
    connectors:
      connector_of_shared_memory:
        extra:
          code_predictor_fused: false
```

```bash
vllm serve jdopensource/JoyAI-VL-Interaction-Preview --omni \
  --deploy-config vllm_omni/deploy/joyai_vl_interaction_duplex_sm120.yaml \
  --port 8099
```

With the bundled `joyai_vl_interaction_duplex.yaml`, the Talker stage exits
during CUDA graph capture:
`triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 139264, Hardware limit: 101376`.
The fused predictor's launch configurations were tuned on H200, which has
more shared memory per block than sm120. The override turns off only that
kernel; the other four CUDA options stay on.

## Measured results

The server ran on GPU 0. The model files were kept out of
the page cache, so every start read the weights from disk. "Cold" means empty
torch.compile, Triton and FlashInfer caches; "warm" means the caches from the
previous start. The server processes were limited to 8 CPU threads.

| Metric | Visual duplex (override above) |
| --- | --- |
| Startup to `/health`, cold | 375 s |
| Startup to `/health`, warm | 107 s |
| Peak GPU memory | 67.1 GiB |
| First request after startup | 7.0 s to first text |
| TTFT, median | 46 ms to first text |
| Time to first audio, median | 0.40 s |
| Full turn, median | 1.07 s (9.3 s of audio) |

- Duplex: five turns with a new session each, one 640×480 frame, the
  instruction "Describe what you see in one short sentence." and text plus
  audio output. The full turn ends at `response.done`; audio streams ahead of
  playback.
- The duplex profile accepts one session at a time (`max_sessions: 1`).
