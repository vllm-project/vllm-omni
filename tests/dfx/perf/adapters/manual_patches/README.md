# Manual Qwen3-Omni thinker cache experiment

The chat benchmark sends a fresh salt for each warmup and one shared salt for
measured requests. This patch carries that field through the OpenAI chat
request and Qwen thinker to the native SGLang radix cache. Its regression
checks the unsalted default, separation of warmup and measured prefixes, and
reuse of the same measured namespace.

Use a disposable checkout of SGLang-Omni at
`56af67ed95ea62519d05a26581c9eb7fd8ba1b1b` with its compatible SGLang
0.5.23 at `297e54fd105e974cdf401e5b4d20253a22c16f90`. With the Qwen
test dependencies installed, run the following from the vLLM-Omni root.
Set `SGLANG_OMNI_SRC` to that checkout.

```bash
patch_path="$PWD/tests/dfx/perf/adapters/manual_patches/sglang-omni-qwen3-cache-salt.patch"
cd "$SGLANG_OMNI_SRC"
git apply --check "$patch_path"
git apply "$patch_path"
CUDA_VISIBLE_DEVICES="" SGLANG_USE_CPU_ENGINE=1 python -m pytest -q \
  tests/unit_test/qwen3_omni/test_request_builder_text_only.py::test_chat_cache_salt_partitions_thinker_prefixes
```

With SGLang 0.5.23 installed, the CPU test reproduced the missing warmup
salt on the unpatched backend and passed with the patch. It checks the
chat conversion, thinker request and native radix child keys for identical
token IDs. The test stubs sampling validation and records the key passed
to the cache. GPU cache hits under load still need verification.
The weekly image and environment lock exclude this manual patch.
The manual deployment candidates keep radix caching disabled.
