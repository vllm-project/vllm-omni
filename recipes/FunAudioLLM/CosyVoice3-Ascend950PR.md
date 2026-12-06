# CosyVoice3 voice cloning on one Ascend 950PR

Serve [Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)
through `POST /v1/audio/speech` and verify both a complete utterance and a
stream of audio. The talker generates speech tokens on logical device 0.
The flow model and HiFT vocoder on the same device turn those tokens into
24 kHz mono speech. Both stages share one Ascend 950PR.

| Feature | Request and output |
| --- | --- |
| Zero-shot voice cloning | Supply the text to synthesize in `input`, a reference clip in `ref_audio`, and the words spoken in that clip in `ref_text`. This checkpoint has no built-in voice presets. |
| Complete utterance | Request WAV to get a file with a header and a sample count. |
| Streaming | Request PCM with `stream=true` and `stream_format="audio"`. The response body contains raw signed 16-bit little-endian samples. |

See the [speech API](../../docs/serving/speech_api.md) for the request schema
and the [offline example](../../examples/offline_inference/text_to_speech/README.md#cosyvoice3)
for direct Python inference.

## Prepare the checkpoint

Use a Linux environment with a 950PR-compatible driver and vLLM-Ascend build.
Follow the [NPU installation guide](../../docs/getting_started/installation/npu.md)
for the vLLM-Omni revision you are running. Run the commands below from the
root of that checkout. Download the full checkpoint, including the tokenizer
in `CosyVoice-BlankEN/`.

```bash
export MODEL_ID=FunAudioLLM/Fun-CosyVoice3-0.5B-2512
export MODEL_DIR="$PWD/pretrained_models/Fun-CosyVoice3-0.5B-2512"
hf download "$MODEL_ID" --local-dir "$MODEL_DIR"
if [ ! -f "$MODEL_DIR/config.json" ]; then
    echo '{"model_type":"cosyvoice3","architectures":["CosyVoice3Model"]}' > "$MODEL_DIR/config.json"
fi
```

## Start the speech server

```bash
ASCEND_RT_VISIBLE_DEVICES=0 vllm serve "$MODEL_DIR" --omni \
    --served-model-name "$MODEL_ID" --trust-remote-code --port 8091 \
    --deploy-config vllm_omni/deploy/cosyvoice3.yaml
```

The [deployment profile](../../vllm_omni/deploy/cosyvoice3.yaml) enables
asynchronous speech-token transfer and runs stage 1 eagerly. To evaluate
[Flow and HiFT graph replay](../../vllm_omni/platforms/npu/models/cosyvoice3_graph.py),
copy the profile, set `enforce_eager: false` on **stage 1**, and restart with
the copy as `--deploy-config`. Leave `ASCEND_LAUNCH_BLOCKING` unset for graph
capture. Warm up each configuration before comparing latency.

## Clone a voice and verify the audio

In a second terminal at the repository root, check that the server lists
`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`. The example client already contains
the matching transcript for the reference clip shipped in the repository.

```bash
curl --fail --silent --show-error http://localhost:8091/v1/models
client=examples/online_serving/text_to_speech/cosyvoice3/speech_client.py
ref=tests/assets/cosyvoice3/zero_shot_prompt.wav
text="The last train leaves the station at nine."
out=$(mktemp -d)
python "$client" --text "$text" --ref-audio "$ref" --output "$out/clone.wav"
python "$client" --text "$text" --ref-audio "$ref" --stream --output "$out/clone.pcm"
```

For your own voice, replace `--ref-audio` and pass its transcript with
`--ref-text`. Keep `--text` as the new sentence you want the speaker to say.
Check the two response formats and listen for that sentence in the reference
voice. Separate generations can have different durations.

```bash
python - "$out" <<'PY'
import sys
import wave
from pathlib import Path

out = Path(sys.argv[1])
with wave.open(str(out / "clone.wav"), "rb") as wav:
    assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (24000, 1, 2)
    assert wav.getnframes() > 0
    print(f"WAV duration: {wav.getnframes() / 24000:.2f} s")
size = (out / "clone.pcm").stat().st_size
assert size > 0 and size % 2 == 0
print(f"PCM duration: {size / 48000:.2f} s")
print(f"Audio files: {out}")
PY
```

## Ascend 950PR qualification

An earlier single-device development build used driver and firmware 25.7.rc1,
Python 3.11.10, CANN 9.2.0,
PyTorch 2.10.0, torch-npu 2.10.0.post7, vLLM 0.30.0 and a vLLM-Ascend
0.30.0rc2 development build (`8161a641b`). The run used stage 1 graph replay.
The exact vLLM-Omni and checkpoint revisions were not recorded. The figures
below describe that run. The serving commands above follow the current
repository configuration. Peak device memory was not recorded for the timed run.

| Streaming workload | Result |
| --- | ---: |
| Reference audio / reference transcript / synthesis text | 4.901 s / 13 tokens / 17 tokens |
| Warm-up / measured requests | 2 warm-up requests, then 8 of 8 completed at concurrency 8 |
| Client time to first audio, mean / p50 / p99 | 380.5 / 379.8 / 387.0 ms |
| Mean end-to-end latency | 1.920 s |
| Mean real-time factor | 0.243 |

For a comparable measurement, reuse one clip, transcript and synthesis text.
Time each streaming request from submission to its first nonempty PCM bytes
and to its final byte. Compute the real-time factor per request by dividing
its end-to-end latency by the duration of its generated PCM. The WAV and PCM
examples above are functional checks with a different input.

A separate speech-content check on the standard Chinese split of
[Seed-TTS-Eval](https://github.com/BytedanceSpeech/seed-tts-eval) reported
1.167% WER across 2,020 utterances, with zero empty ASR transcripts.
This check measures the words recovered by ASR. To assess voice cloning,
also compare the synthesized speaker with the reference clip by ear.
