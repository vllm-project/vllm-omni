# MiniCPM-o 5.5 INT8 duplex speech on one Ascend 910B3

This [experimental profile](MiniCPM-o-5_5-910B3-INT8.yaml) targets one
64 GB 910B3 and one audio session. By default, the recipe disables
[W8A8 MoE fusion](#w8a8-moe-rounding-on-910b3) only for the Thinker
(stage 0). With fusion enabled on the original vLLM-Ascend build, the
Thinker skipped 1–24 when asked to count from 1 to 30. Disabling this
fusion preserves W8A8 quantization but can slow prefill.
[Check the entire reply](#check-counting-completeness) before deployment.

The Thinker runs at TP1 with 8,192 tokens of context. The recipe allows one
image per prompt and disables video clips. The duplex camera sends JPEG frames.
Camera input on this INT8 deployment still needs hardware verification.
The ModelSlim checkpoint uses dynamic W8A8 for the routed experts and
full-attention Q/K/V projections. The other weights, including the Talker,
remain BF16. All three workers share logical NPU 0. The Thinker and Talker
replay single-request decode graphs. Stage 2 uses ten FP16 Flow steps and
FP32 HiFT. It captures four Flow graphs at startup for the 13 + 12 code
opening, the next 25 codes and subsequent units with full history.
With only three graphs, each full-history unit falls back to eager execution.
Another 25 graphs handle final packets of different lengths after the history
has filled. They share history input buffers. To skip tail capture and
reduce [peak HBM usage](#device-wide-hbm-usage), set
`code2wav_npu_graph_warmup_tails: false` and
`code2wav_max_npu_graphs: 4`. This can cause a pause at the end of a reply.

Match `code2wav_npu_graph_warmup_ref` to the reference WAV under
`$MODEL_PATH/assets/` used by the client. With tail warmup enabled, other
reference lengths run eagerly. HiFT processes up to 54 mel frames per call to avoid repeated
history processing. Remove `tts_hift_block_frames` to compare with the
decoder's original block size. Changing the block size can cause small
numerical differences in the waveform.

## Device-wide HBM usage

We measured both graph configurations with the original fused operator
enabled. We have no peak HBM measurements for the current unfused default.
Both configurations reached their highest sampled HBM usage during the
first spoken request. The 29-graph configuration used 1,773 MB more at
its sampled peak than the four-graph configuration.

| Flow graphs captured | Idle (MB) | Startup peak (MB) | First speech peak (MB) | Minimum free (MB) |
| --- | ---: | ---: | ---: | ---: |
| 4/4 | 3,571 | 48,721 | 49,641 | 15,895 |
| 29/29 | 3,572 | 50,714 | 51,414 | 14,122 |

We tested each configuration once on the same 910B3 with 65,536 MB
of HBM. Each run started a fresh server and used the
[speech check](#check-spoken-input-and-both-outputs) as the first request.
Startup included graph capture and ended at the first observed HTTP 200
from `/health`. First speech ran from then until the client exited.
Minimum free HBM is total capacity minus the higher of the two sampled peaks.

We polled the device-wide `HBM-Usage(MB)` field of `npu-smi info` and
assigned each reading to the midpoint of the poll. We collected 2,660
samples with no failed polls. The target interval was 200 ms. Across
the four measurement windows, median intervals ranged from 445.88 to
451.93 ms. The longest gap within a window was 514.25 ms. Sampling can
miss shorter spikes.

## Prepare the environment

Use the [NPU installation guide](../../docs/getting_started/installation/npu/npu.inc.md)
to install **this checkout** in a Linux Ascend A2 environment. The 910B3
test used CANN 9.3.0.P253, Python 3.12, PyTorch `2.13.0+cpu` and
torch-npu `2.13.0.post1+dev20261216`.

- **vLLM 0.36.0** with MiniCPM-o 5.5 support backported from
  [vllm-project/vllm#76852 at `d5969fd676fa`](https://github.com/vllm-project/vllm/commit/d5969fd676fa992f5bd4e3198f564cf0a75525b1).
  Stock vLLM 0.36.0 lacks this model.
- **vLLM-Ascend** `0.30.0.post2.dev535+gd1b0a62c8.d20261217`
  ([`d1b0a62c8`](https://github.com/vllm-project/vllm-ascend/commit/d1b0a62c886d3fdf2ae5524cef62cf4eab5baa1a))
  with V2 hybrid model states and ModelSlim dynamic W8A8 support for
  both linear layers and MoE.

Install the tested [StepAudio2 NPU port](https://github.com/wenj-yan/minicpmo55-stepaudio2-npu/tree/ce39164357cc77ac3b1d598a000ffb303b7846ed)
and `s3tokenizer` in the same Python environment as vLLM-Omni.
Use `--no-deps` to preserve the Ascend PyTorch stack.

```bash
python -m pip install --no-deps --no-build-isolation --force-reinstall \
  "git+https://github.com/wenj-yan/minicpmo55-stepaudio2-npu.git@ce39164357cc77ac3b1d598a000ffb303b7846ed"
python -m pip install --no-deps --force-reinstall s3tokenizer==0.3.0
```

Stage 2 (Code2Wav) imports `stepaudio2` directly and needs no extra
server flags. See the [Ascend speech prerequisites](../../docs/serving/realtime_duplex_api.md#ascend-duplex-recipes)
for the required decoder assets.

Set `MODEL_PATH` to a trusted local snapshot of
[jattb2003/MiniCPM-o-5_5-int8](https://www.modelscope.cn/models/jattb2003/MiniCPM-o-5_5-int8).
Keep the original file names, including the ModelSlim description, index,
ten shards and `assets/`. Uncomment the download command only if you need a snapshot.

```bash
export MODEL_PATH=/path/to/MiniCPM-o-5_5-int8
# modelscope download --model jattb2003/MiniCPM-o-5_5-int8 --local_dir "$MODEL_PATH"
```

## Check the runtime and start the server

Use the scheduler's single visible NPU. On an unmanaged host, select one
available card with `export ASCEND_RT_VISIBLE_DEVICES=0` as appropriate.
Run from the repository root. The following check validates model metadata
and prints the decoder path. Confirm that it points to your NPU port.

```bash
python - <<'PY'
import inspect
import json
import os
from pathlib import Path

import torch
import torch_npu
from stepaudio2 import Token2wav
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig, get_quant_type_for_layer
from vllm_omni.model_executor.models.minicpmo_5_5.thinker import MiniCPMO55OmniForConditionalGeneration

assert torch.npu.device_count() == 1, "Expose exactly one NPU"
print(torch.npu.get_device_name(0), torch.npu.mem_get_info(0))
print("StepAudio2 decoder", inspect.getfile(Token2wav))
root = Path(os.environ["MODEL_PATH"])
index = json.loads((root / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
description = json.loads((root / "quant_model_description.json").read_text())
assert index.keys() <= description.keys()
assert all((root / shard).is_file() for shard in set(index.values()))
assert (root / "assets/ref_audio_zh.wav").is_file()
assert (root / "assets/token2wav_causal_vocoder/flow.pt").is_file()
quant = AscendModelSlimConfig.from_config(description)
configure_quant_config(quant, MiniCPMO55OmniForConditionalGeneration)
quant._update_packed_modules_mapping("qwen3_5_moe_text")
for suffix in ("0.mlp.experts", "3.self_attn.qkv_proj"):
    name = "language_model.model.layers." + suffix
    assert get_quant_type_for_layer(quant.quant_description, name, quant.packed_modules_mapping) == "W8A8_DYNAMIC", name
print("ModelSlim metadata OK")
PY
```

Start stages serially to limit peak memory. On the documented vLLM-Ascend
build, keep both `quantization: ascend` and `fusion_ops_gmmswigluquant: false`
in stage 0. A global `--quantization int8` would select a different loading
path. [Re-enable fusion](#re-enable-fusion-after-installing-the-fix) only
after installing the corrected operator.

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code \
  --deploy-config recipes/OpenBMB/MiniCPM-o-5_5-910B3-INT8.yaml \
  --host 127.0.0.1 --port 8099 --stage-init-timeout 900 --init-timeout 1800
```

Look for `MiniCPM-o 5.5 causal Flow captured NPUGraph 29/29` in the startup
log. The first spoken request can still take longer while the Thinker
initializes its audio path. Measure subsequent requests separately.

## Check spoken input and both outputs

In a second shell, set the same `MODEL_PATH`. Record a short question in
a mono 16 kHz PCM16 WAV. Check memory with `npu-smi info` during startup
and during the first response.

```bash
export QUESTION=/path/to/question.wav
curl -fsS http://127.0.0.1:8099/health
python examples/online_serving/minicpmo/realtime_duplex_demo.py \
  --url 'ws://127.0.0.1:8099/v1/realtime?duplex=1' --model "$MODEL_PATH" \
  --input-wav "$QUESTION" --ref-audio "$MODEL_PATH/assets/ref_audio_zh.wav" \
  --modalities audio,text --temperature 0 --require-audio --final-create-response \
  --tail-silence-s 0.5 --timeout-s 240 --output-dir /tmp/minicpmo-910b3
```

Check `/tmp/minicpmo-910b3/result.json` for `ok: true`, a nonempty
`transcript` and positive `audio_bytes`. The client checks only transport
and session lifecycle. Listen to the 24 kHz `output.wav` and verify that it
matches the transcript. Then compare the reply with the original question
and manually check that it answers every part. Repeat with another question
to check the session state.

To measure continuous microphone input, omit `--final-create-response`
and use `--tail-silence-s 17` (increase it for longer replies). A response
can start before input commit, so commit-based latency fields may be null.
For each response in `events.jsonl`, subtract the `response.created`
receipt time from the last `response.output_audio.delta` receipt time and
divide by the duration of the received PCM. Also check the gaps between
packets: an average RTF below one does not guarantee uninterrupted playback.

## Check counting completeness

Record “请用中文从一数到三十，每个数字都要读出来。” in the same WAV
format. After a separate warmup session, run this twice in fresh sessions
with the same recording and reference voice. Use a new output directory
for each run. Allow 39 seconds of trailing silence and let the Thinker
decide when to speak without `--final-create-response`.

```bash
export COUNT_WAV=/path/to/count-1-to-30.wav
for run in 1 2; do
  python examples/online_serving/minicpmo/realtime_duplex_demo.py \
    --url 'ws://127.0.0.1:8099/v1/realtime?duplex=1' --model "$MODEL_PATH" \
    --input-wav "$COUNT_WAV" --ref-audio "$MODEL_PATH/assets/ref_audio_zh.wav" \
    --modalities audio,text --temperature 0 --chunk-ms 200 --require-audio \
    --tail-silence-s 39 --timeout-s 480 --output-dir "/tmp/minicpmo-count-$run"
done
```

Check **both runs**. Each transcript must include every number from 1
through 30 in order, once each. Listen to each `output.wav` for the same
sequence. A preamble is fine. Starting at 25 fails even if the request
succeeds and the audio plays without gaps.

We tested this recipe with stage 0 fusion disabled on one 910B3 using
the original vLLM-Ascend `d1b0a62c8` installation. Both warm transcripts
contained 1–30 in order. Each run returned 25 audio packets (23.56 s),
with client-observed RTFs of 0.9571 and 0.9759. We verified that the WAV
files matched the received PCM. We did not assess pronunciation.

## Known limitations

The counting check covers one Mandarin recording. Before deploying, check
that replies fully answer prompts representative of your workload.

Before disabling MoE fusion, we ran the Thinker alone on Ascend 910B3
NPUs with the same recording, reference voice and `temperature=0`. The
TP1 and TP2 W8A8 runs used the same checkpoint.

| Thinker configuration | Count returned |
| --- | --- |
| Two cards, TP2, BF16, eager | 1–30 |
| Two cards, TP2, W8A8, eager | 1–30 |
| One card, TP1, W8A8, decode graphs | 25–30 |
| One card, TP1, W8A8, eager | 25–30 |
| One card, TP1, W8A8 experts with all 30 Q/K/V projections restored to BF16 | 26–30 |

In the W8A8 traces, both TP1 and TP2 produced six LISTEN decisions followed
by SPEAK. The first text token differed. TP1 selected `二十五` (25), while
TP2 selected `没问题` (no problem) and then counted from 1 to 30. The
omission occurred before speech synthesis and audio delivery, and persisted
with decode graphs disabled.

The first TP1/TP2 difference we measured was in layer 0 linear attention.
Splitting its output projection into two BF16 partial sums reproduced most
of that difference. A separate TP1 comparison changed only MoE fusion:
the first observed difference was then at the layer 0 MLP output.

### W8A8 MoE rounding on 910B3

In vLLM-Ascend `d1b0a62c8`, the fused W8A8 MoE operator converts the
normalized SwiGLU activation from FP32 to FP16 before rounding to INT8.
For example, 64.51 becomes 64.5 and then 64 instead of 65. In an earlier
single-card comparison, we tested the original fused operator, a local
rebuild that rounds before narrowing, and the unfused path. All three
used the same checkpoint, TP1, both decode graphs and all 29 Flow graphs.

| Stage 0 path | Count in both warm transcripts | Audio per run | RTF, runs 1 / 2 |
| --- | --- | ---: | ---: |
| Original fused operator | 25–30 | 5.52 s | 0.9062 / 0.9027 |
| Locally corrected fused operator | 1–30 | 20.28 s | 0.9328 / 0.9502 |
| Original build, fusion disabled for stage 0 | 1–30 | 23.56 s | 0.9586 / 0.9764 |

All six runs in this comparison had six LISTEN events before SPEAK. The
replies differ in length, so the RTFs do not isolate kernel speed.

We also tested the corrected operator on vLLM-Omni `e7ab1039e8a3` with
that revision's fusion-enabled YAML. Both warm transcripts contained
1–30 in order. Each run returned 21 packets (20.28 s), with RTFs of
0.9317 and 0.9504.
A separate cold warmup with 17 seconds of trailing silence returned no
speech and is excluded. These checks cover one recording and do not
establish general quality or pronunciation accuracy.

### Re-enable fusion after installing the fix

The default stage 0 setting separates the gate/up matmul from SwiGLU
and requantization. To use the fused path, first install a vLLM-Ascend
build containing the rounding fix from
[vllm-ascend#29734](https://github.com/vllm-project/vllm-ascend/pull/29734).
Then change the existing setting in **stage 0** from `false` to `true`.
Keep `additional_config` at the same level as `engine_args`.

```yaml
additional_config:
  ascend_fusion_config:
    fusion_ops_gmmswigluquant: true
```

Restart the server and repeat [both counting replays](#check-counting-completeness)
in fresh sessions. If either reply is incomplete, restore `false` and
restart the server.
