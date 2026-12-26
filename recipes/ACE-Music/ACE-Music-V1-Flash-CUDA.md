# ACE-Music-V1-Flash on a single CUDA GPU

The [single-GPU configuration](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/deploy/ace_music_flash.yaml)
targets a 96 GB-class GPU. It runs the FP8 language model with DSpark and
the BF16 DiT with a stereo decoder on the same device. This is a configuration
target, not a measured minimum memory requirement.

## Optional GDN acceleration

The [ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
DiT prefers standalone Flash Linear Attention (FLA) for its gated delta rule
(GDN) layers. To enable it, install it in the serving environment before
starting the server:

```bash
uv pip install flash-linear-attention
```

Check the `ACE-Music-V1-Flash DiT loaded` log for `gdn=fla.chunk_gated_delta_rule`.
If standalone FLA is unavailable, the DiT tries vLLM's bundled implementation
before falling back to Transformers. The separate `flash-attn` package affects
full attention, not GDN.

## Serve and generate

After [installing vLLM-Omni](https://github.com/vllm-project/vllm-omni/blob/main/docs/getting_started/installation/README.md),
run these commands from the repository root in the same environment:

```bash
hf download ACE-Music/ACE-Music-V1-Flash --local-dir ./ACE-Music-V1-Flash \
  --include 'config.json' --include 'lm/*.json' --include 'lm-fp8/*' \
  --include 'drafter/*' --include 'dit/*' --include 'decoder/*'

vllm serve "$PWD/ACE-Music-V1-Flash" --omni \
  --deploy-config vllm_omni/deploy/ace_music_flash.yaml --port 8091
```

In another terminal, request a short instrumental track. Use `instructions`
for the style and `input` for lyrics or the instrumental marker.

```bash
curl -fS http://localhost:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"instructions":"Acoustic guitar and soft piano","input":"[Instrumental]","duration_seconds":30,"response_format":"wav"}' \
  -o song.wav
```
