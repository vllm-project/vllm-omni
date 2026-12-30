# MiniCPM-o 5.5 INT8 duplex speech on one Ascend 910B3

This [experimental profile](MiniCPM-o-5_5-910B3-INT8.yaml) targets one
64 GB 910B3 and one audio session. Spoken input and streamed text and
audio output have been tested on one 910B3. Peak memory has not been measured.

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
has filled. They share history input buffers. To reduce startup time and
memory use, set `code2wav_npu_graph_warmup_tails: false` and
`code2wav_max_npu_graphs: 4`. This can cause a pause at the end of a reply.

Match `code2wav_npu_graph_warmup_ref` to the reference WAV under
`$MODEL_PATH/assets/` used by the client. With tail warmup enabled, other
reference lengths run eagerly. HiFT processes up to 54 mel frames per call to avoid repeated
history processing. Remove `tts_hift_block_frames` to compare with the
decoder's original block size. Changing the block size can cause small
numerical differences in the waveform.

## Prepare the environment

Use the [NPU installation guide](../../docs/getting_started/installation/npu/npu.inc.md)
to install **this checkout** in a Linux Ascend A2 environment. Use a matching
vLLM build with [MiniCPM-o 5.5](https://github.com/vllm-project/vllm/pull/76852)
and vLLM-Ascend with V2 hybrid model states and ModelSlim dynamic W8A8
support for both linear layers and MoE. A stock vLLM 0.36.0 installation
lacks the 5.5 model.

Install an external StepAudio2 package that runs reference encoding,
Flow and HiFT on NPU in the Omni environment. See the
[Ascend speech prerequisites](../../docs/serving/realtime_duplex_api.md#ascend-duplex-recipes).

For a local StepAudio2 NPU port in a sibling directory, run from the
repository root and put the port ahead of any other `stepaudio2` installation:

```bash
pip install --no-deps s3tokenizer==0.3.0
export PYTHONPATH="$PWD/../minicpmo55-stepaudio2-npu:${PYTHONPATH:-}"
```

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

Start stages serially to limit peak memory. Keep the stage-specific
`quantization: ascend` setting in the profile. A global `--quantization int8`
would select a different loading path.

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
`transcript` and positive `audio_bytes`. Listen to the 24 kHz `output.wav`
and compare it with the transcript. Repeat with another question to
check the session state.

To measure continuous microphone input, omit `--final-create-response`
and use `--tail-silence-s 17` (increase it for longer replies). A response
can start before input commit, so commit-based latency fields may be null.
For each response in `events.jsonl`, subtract the `response.created`
receipt time from the last `response.output_audio.delta` receipt time and
divide by the duration of the received PCM. Also check the gaps between
packets: an average RTF below one does not guarantee uninterrupted playback.
