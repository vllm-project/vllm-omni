# LongCat-AudioDiT2-AR-2.5B on Ascend A3

## Summary

Deploy either the DMDR or NFT checkpoint on one Ascend 910C Die (64 GiB) in eager FP32. LongCat-AudioDiT2 uses a block-autoregressive sampler to generate 24 kHz mono speech. [Model](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-AR-2.5B)

## Supported model contract

| Task | Request | Output |
| --- | --- | --- |
| Chinese or English speech synthesis | Text in `input` | Complete 24 kHz mono WAV |
| Reference voice cloning | Text in `input` plus `ref_audio` and its exact transcript in `ref_text` | Complete 24 kHz mono WAV |

Both tasks use `/v1/audio/speech` and accept a request `seed`. Choose the downloaded merged `dmdr/` or `nft/` directory at startup.
The serving engine assigns a random seed when the request omits it. Pass an explicit seed to reproduce the output.

## Software environment

The A3 tests used the `quay.nju.edu.cn/atlas-ci/vllm-ascend:v0.35.0-a3` base image with a source install of vLLM-Omni. The environment used Linux aarch64, Python 3.12.13, vLLM 0.35.0, CANN 9.3.0.P253, PyTorch 2.13.0, torch-npu 2.13.0.post1, and Transformers 5.19.0. [NPU installation](../../docs/getting_started/installation/npu.md)

## Install the inference runtime

Start from the matching vLLM-Ascend and vLLM-Omni NPU environment. The pinned Meituan source declares Transformers 4. The `--no-deps` flag keeps the Ascend PyTorch and Transformers 5 versions supplied by vLLM-Omni. The vLLM-Omni loader maps the tied text embeddings and rebuilds the non-persistent RoPE buffers after Transformers 5 materializes the checkpoint. It scopes the NPU random number generator to each synthesis request. [Reference source](https://github.com/meituan-longcat/LongCat-AudioDiT2/tree/e806e7335794c295a3a88b4049ea09a881dc5638)

The vLLM-Omni NPU requirements include `torchaudio`. Keep it compatible with the installed PyTorch version. The pipeline imports it at startup and uses it to resample reference audio to 24 kHz.

```bash
python -m pip install torchdiffeq==0.2.5 sentencepiece
python -m pip install --no-deps \
  "longcat-audiodit @ git+https://github.com/meituan-longcat/LongCat-AudioDiT2.git@e806e7335794c295a3a88b4049ea09a881dc5638"
```

## Download weights and serve

Point the model argument at the downloaded `dmdr/` or `nft/` directory. The built-in deployment configuration selects FP32 and one device.

```bash
hf download meituan-longcat/LongCat-AudioDiT2-AR-2.5B \
  --revision 7bf00c25a1e2904e8ab36a2f0d768a0dc0d702e1 \
  --local-dir ./longcat-audiodit2 \
  --include 'dmdr/*' --include 'nft/*' --include 'assets/prompt.wav'

vllm serve ./longcat-audiodit2/dmdr --omni \
  --served-model-name longcat-audiodit2 --host 127.0.0.1 --port 8000
```

```bash
curl -f http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"longcat-audiodit2","input":"The station is just across the bridge.","seed":1024,"response_format":"wav"}' \
  --output speech.wav
```

For voice cloning, include both `ref_audio` and `ref_text`. Use a WAV URL or a base64 audio data URL for `ref_audio` and the exact spoken transcript for `ref_text`. The server returns a complete WAV in one response.

## Regression tests

Use the same checkpoint root to run the RoPE loading regression and online tests for both variants.

```bash
LONGCAT_MODEL_ROOT="$PWD/longcat-audiodit2" \
  python -m pytest -q tests/e2e/online_serving/test_longcat_audiodit2.py --run-level full_model
```

## Supported features

| Feature | A3 deployment |
| --- | --- |
| Precision and execution | FP32, eager execution |
| Device topology and scheduling | One Die, one sequence per batch |
| Audio response | Non-streaming WAV with synthesis and reference cloning |
| Diffusion accelerators | See the [AudioGen support table](../../docs/user_guide/diffusion_features.md#audiogen) |
