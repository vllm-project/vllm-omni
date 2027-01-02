# Watermarking

vLLM-Omni supports text watermarking at sampling time in the same way as vLLM, in addition to watermarking generated multimodal outputs as post-processing. Currently, only audio watermarking is supported, with image & video watermarking being an active area of integration.

For more details on text watermarking, read vLLM's [text watermarking docs](https://docs.vllm.ai/en/latest/features/watermarking/).

Watermarking multimodal outputs in vLLM Omni requires additional dependencies, which can be installed via the `watermarking` extra:

```bash
pip install 'vllm-omni[watermarking]'
```

## Configuration

Watermarking is configured in the same way as vLLM, but with additional nesting to allow configuration by modality.

As an example, to configure a text watermarker that we'd normally use in vLLM, we pass the config under the `text` modality, as shown below:

```bash
vllm serve MODEL \
  --watermark-config '{"modalities": {"text": {"algorithm":"gumbel","key":42}}}' --omni
```

Note that currently, watermarking is off by default.

### Audio Watermarking with AudioSeal

Audio watermarking is supported through `AudioSeal`. Using the format above, we can configure it for a model that emits audio as shown:

```bash
vllm serve Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --omni \
  --watermark-config '{"modalities": {"audio": {"algorithm": "audioseal"}}}'
```

In the case of offline inference, pass a `WatermarkConfig` as an initialization argument when initializing the `Omni` object:

```python
from vllm_omni import Omni
from vllm_omni.config import WatermarkConfig

omni = Omni(
    model="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    watermark_config=WatermarkConfig({"audio": {"algorithm": "audioseal"}}),
)
```

## Opting out per request

Requests can opt out by setting `watermarking` to `false`, e.g., in the respective request
bodies for most endpoints, or in the session config for streaming and realtime APIs. For offline requests, you can set
`watermarking=False` on the sampling params.

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "input": "Hello, this audio is not watermarked.",
    "voice": "vivian",
    "watermarking": false
  }' --output unwatermarked.wav
```

Deployments that require watermarking should restrict opt-out to trusted callers only.

## Strict Mode (Multimodal Outputs)

Unlike text, audio and visual outputs typically embed the watermark into the data after generation. In other words, rather than guiding the sampling process as is necessary with text, we simply generate the multimodal response and then apply the watermark to the final result before emitting it.

In addition, production instances may have different requirements; in some cases, if a watermark fails, it's more desirable to emit the unwatermarked data rather than to fully fail the request after the response has been generated. In others, unwatermarked data is not acceptable, and should be considered a fatal error on the request.

To this end, we allow setting `"strict": true` in the watermarking config to fail requests where post-processing time watermarking did not succeed.

## Monitoring

With stats logging on (the default when serving unless `--disable-log-stats` is passed, or `log_stats=True` offline), watermarking is reported with the same counter and statuses as vLLM, with an additional `no_media` status for post-processing watermarks. Text, which is watermarked at sampling time, uses vLLM's `vllm:watermark_requests_total` (see vLLM's [text watermarking docs](https://docs.vllm.ai/en/latest/features/watermarking/)). Other modalities use `vllm_omni:watermark_requests_total`, which is counted only on stages with a configured watermarker and has a `modality` label for the watermarked output.

Note that a request is `skipped` if any of its outputs could not be watermarked, including strict-mode failures for post-processing watermarks. A request is `no_media` if it opted in to a post-processing watermark, but none of its outputs had media to watermark. Each finished request is counted once. Client aborts are not counted.

### Additional Monitoring Details for Full Duplex

In full-duplex sessions watermarking metrics are typically counted for each model response, and a cancelled or failed reply publishes any pending `skipped` status before clearing the period. Note that some models stream one continuous response without turn boundaries, and as a result, may produce limited metrics. Strict-mode failures are counted when they fail the request.

For non-strict watermarking, the engine uses producer tags for epoch and turn ID to exclude late audio from reply accounting. If late audio fails watermarking, we immediately increment `skipped` for the affected request in that poll. Doing so ensures that we don't need to modify past emitted metrics for audio arriving late and also avoid swallowing failing calls to the watermarker.

Note that full duplex watermarking metrics should be taken as a rough count using the guidelines above, as it's difficult to define clear metrics that apply to all models. As a general rule, we always try to emit failure cases, even in cases such as when the audio was cancelled and drained (i.e., watermarking failed but the unwatermarked audio was never emitted), since it allows us to identify brittleness in the model agnostic watermarker.

## Detection

vLLM Omni does not make guarantees regarding full support for a detection API since it's not necessary at inference time; in such cases, please refer to the documentation of the underlying library being used for how to check its applied watermark.

With that being said, if a watermarker does support detection, you can test it with the `.is_watermarked()` method on the corresponding watermarker, as shown below for the case of `AudioSeal`.

```python
import soundfile
import torch

from vllm_omni.watermarking import AudioSealWatermarker, AudioTensor

# soundfile returns [samples, channels]; the watermarker expects channels first
audio, sample_rate = soundfile.read("watermarked.wav", always_2d=True)
samples = torch.from_numpy(audio.T)

print(AudioSealWatermarker().is_watermarked(AudioTensor(samples, sample_rate)))
```

Please note that detection support is largely offered as a convenience for local verification, and is usually not ideal for optimal client-side detection.

## Limitations

- Text watermarking requires vLLM's model runner v2.

- AudioSeal requires mono audio inputs; for models emitting stereo outputs, e.g., Stable Audio, we downmix to mono and watermark the mid signal.

- Audio watermarking currently depends on the sampling rate being emitted consistently per model, which may cause it to fail for some models. This is being actively worked on as a fix.
