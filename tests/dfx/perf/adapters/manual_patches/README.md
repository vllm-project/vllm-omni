# Manual Qwen3-Omni thinker cache experiment

The chat benchmark sends a fresh salt for each warmup and one shared salt for
measured requests. This patch carries that field through the OpenAI chat
request and Qwen thinker to the native SGLang radix cache. Its regression
checks the unsalted default, separation of warmup and measured prefixes, and
reuse of the same measured namespace.

Use a disposable checkout of SGLang-Omni at
`ec55779c82fd19cfb9efa6e767515b8e9216cef7` with its compatible SGLang
0.5.23 at `297e54fd105e974cdf401e5b4d20253a22c16f90`. With the Qwen
test dependencies installed, run the following from the vLLM-Omni root.
Set `SGLANG_OMNI_SRC` to that checkout.

```bash
patch_path="$PWD/tests/dfx/perf/adapters/manual_patches/sglang-omni-qwen3-cache-salt.patch"
cd "$SGLANG_OMNI_SRC"
git apply --check "$patch_path"
git apply "$patch_path"
python -m pytest -q tests/unit_test/qwen3_omni/test_request_builder_text_only.py::test_chat_cache_salt_partitions_thinker_prefixes
```

CPU source checks on those revisions reproduced the original loss of the
salt and exercised the patched chat conversion, thinker request, native
`Req` constructor and radix child keys with identical token IDs.
Sampling validation and scheduler bookkeeping used test doubles. The
installed-backend pytest above and cache-hit behavior on hardware still
need verification. The weekly image and environment lock exclude this
manual patch. The manual deployment candidates keep radix caching disabled
until an independently identified environment exercises the complete path.
