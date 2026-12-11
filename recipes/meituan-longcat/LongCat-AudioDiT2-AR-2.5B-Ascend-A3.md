# LongCat-AudioDiT2-AR-2.5B on Ascend A3

LongCat-AudioDiT2 generates 24 kHz mono speech with a block-autoregressive sampler. This recipe uses one Ascend 910C Die in FP32 and serves either the DMDR or NFT checkpoint for non-streaming speech synthesis and reference voice cloning. [Model](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-AR-2.5B)

## Install the inference runtime

Start from the matching vLLM-Ascend and vLLM-Omni NPU environment. Install the following model-specific dependencies in that environment. The pinned Meituan source declares Transformers 4. The `--no-deps` flag keeps the Ascend PyTorch and Transformers 5 versions supplied by vLLM-Omni. [NPU installation](../../docs/getting_started/installation/npu.md) | [Reference source](https://github.com/meituan-longcat/LongCat-AudioDiT2/tree/e806e7335794c295a3a88b4049ea09a881dc5638)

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
