# Hy-SimulMT BF16 validation

Use an H200-class GPU with enough free memory for about 57 GiB of model weights
plus KV cache, encoder activations and runtime overhead. Use Python 3.12 and
record the vLLM-Omni commit, CUDA driver, GPU, package versions and server logs
with the outputs.

This recipe compares the batch path with the
[pinned SGLang reference](https://github.com/sgl-project/sglang-omni/tree/b9a4ef4367e8d896cea10eed74acccd4f7afa485),
which preserves the checkpoint's block attention. Run the two servers
sequentially in separate Python environments on the same GPU. Both should use
the same local model snapshot and a 64-token greedy budget.

For a new run, follow the [CUDA source installation guide](../../docs/getting_started/installation/gpu/cuda.inc.md)
in your vLLM-Omni checkout to install the vLLM version supported by that revision.
Install vLLM-Omni with `python -m pip install -e .` or use `-e '.[dev]'` for the CPU suite.

The [reported BF16 run](https://github.com/vllm-project/vllm-omni/pull/12827#issuecomment-8147038553)
used vLLM-Omni `c929ee237f1a89c53055279541e5667a381b327f` with vLLM 0.35.0.
To reproduce that run, use this revision and vLLM version together.

```bash
git switch --detach c929ee237f1a89c53055279541e5667a381b327f
python -m pip install 'vllm==0.35.0' -e .
```

Run the CPU suite from the development environment.

```bash
python -m pytest tests/model_executor/models/hy_simulmt -q -m 'core_model and cpu' --run-level core_model
```

## Prepare the inputs

Prepare mono 16 kHz PCM WAV recordings of spoken English and Chinese.
Use a short English clip and a Chinese recording of at least nine seconds with
speech on both sides of the eight-second boundary. Make validation clips that
end immediately before and after the boundary from that one Chinese recording.

```bash
hf download tencent/Hy-SimulMT-30B-A3B \
  --revision 56c233df75bf09e386aa6282b01730b461afc83f \
  --include '*.json' '*.jinja' '*.safetensors' --local-dir ./hy-simulmt-bf16
export MODEL_DIR="$PWD/hy-simulmt-bf16"
ffmpeg -y -i chinese.wav -af 'atrim=end_sample=127840' -ar 16000 -ac 1 -c:a pcm_s16le zh-before.wav
ffmpeg -y -i chinese.wav -af 'atrim=end_sample=144000' -ar 16000 -ac 1 -c:a pcm_s16le zh-after.wav
ffmpeg -y -i chinese.wav -af apad -t 31 -ar 16000 -ac 1 -c:a pcm_s16le zh-too-long.wav
sha256sum english.wav zh-before.wav zh-after.wav
```

## Start and sample vLLM-Omni

```bash
vllm-omni serve "$MODEL_DIR" --omni --port 8000
```

After startup, use the following commands in a second shell.

```bash
set -euo pipefail
collect() {
  local port="$1" label="$2" endpoint="$3" lang="$4" wav="$5"
  shift 5
  curl -fsS "http://localhost:$port/v1/audio/$endpoint" "$@" \
    -F "file=@$wav" -F "language=$lang" -F temperature=0 -F response_format=json \
    | jq -er '.text | select(length > 0)' > "$label.txt"
}

collect 8000 omni-en transcriptions en english.wav
collect 8000 omni-before translations zh zh-before.wav
collect 8000 omni-after translations zh zh-after.wav
collect 8000 omni-after-transcriptions transcriptions zh zh-after.wav
diff -u omni-after.txt omni-after-transcriptions.txt
status=$(curl -sS -o omni-duration-error.json -w '%{http_code}' \
  http://localhost:8000/v1/audio/translations -F file=@zh-too-long.wav -F language=zh)
test "$status" = 400
```

## Compare against the reference

Stop vLLM-Omni to free GPU memory. In the isolated reference environment,
install SGLang-Omni using the instructions at the pinned revision.

```bash
git clone https://github.com/sgl-project/sglang-omni.git
git -C sglang-omni checkout b9a4ef4367e8d896cea10eed74acccd4f7afa485
python -m pip install -e ./sglang-omni
sgl-omni serve --model-path "$MODEL_DIR" --mem-fraction-static 0.75 --port 8001
```

With the same shell function and WAVs, collect all three reference outputs.
Compare each complete output, including the multi-window clip. Report
differences and whether both texts faithfully translate the same speech.

```bash
collect 8001 ref-en transcriptions en english.wav -F max_new_tokens=64
collect 8001 ref-before translations zh zh-before.wav -F max_new_tokens=64
collect 8001 ref-after translations zh zh-after.wav -F max_new_tokens=64
for case in en before after; do
  diff -u "ref-$case.txt" "omni-$case.txt" || true
done
```

Exact greedy agreement is the initial comparison. For a discrepancy, check
prompt token IDs, BF16 mel features, and audio embeddings before investigating
the decoder logits. The reference HF SDPA path at SimulTrain revision
`918868feee81c290bb31ebe373d5c3e235a51959` drops the block mask. Select
`flash_attention_2` if using that Transformers implementation to cross-check
the window boundary.
