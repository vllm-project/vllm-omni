# SenseVoiceSmall — H20

## Summary

- Model: `FunAudioLLM/SenseVoiceSmall`
- Task: short-form automatic speech recognition
- Mode: online HTTP, one NVIDIA H20
- Tested with vLLM 0.36.0 and PyTorch 2.14.0+cu132

Transcribe short recordings with [FunAudioLLM/SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) on one GPU. The service uses the OpenAI transcription route. Each request contains one complete clip.

## Start the server

```bash
vllm serve FunAudioLLM/SenseVoiceSmall --omni \
  --model-class-name SenseVoiceSmall --max-num-seqs 8 \
  --served-model-name sensevoice --host 127.0.0.1 --port 8000
```

The model argument can also be a local directory containing `model.pt`, `am.mvn` and `chn_jpn_yue_eng_ko_spectok.bpe.model`. Review the model license before use. No checkpoint Python code is required.

## Transcribe a recording

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=sensevoice -F file=@speech.wav -F response_format=json
```

Omit the language for automatic detection or add `-F language=en`. The accepted language values are `auto`, `zh`, `en`, `yue`, `ja` and `ko`. The response contains plain text with inverse text normalization enabled and the audio duration rounded up to seconds. Language, emotion and sound-event tags are removed.

## Scope

- Use clips of 25 ms to 30 seconds. Audio is downmixed and resampled to 16 kHz. For unusual sample rates, resample to 16 kHz before uploading. Split longer recordings before upload.
- This is greedy, non-streaming CTC transcription in FP32. It does not support translation, timestamps, prompts or configurable sampling.
- Use one API process and one device. The encoder processes complete utterances together, without an autoregressive KV cache. The first ready request runs immediately. Subsequent requests waiting for the encoder can share a batch of up to `--max-num-seqs` clips (default 8, range 1–32). The server returns HTTP 503 when four batches' worth of clips are decoding, queued or running. Disconnecting removes queued clips immediately. Work already running keeps its slot until it finishes.

## Check the result

Submit the checkpoint's `example/zh.mp3` as the file in the command above.
The expected transcript is `开放时间早上9点至下午5点。`. To check batching,
send the same clip alongside `example/en.mp3` and compare each response
with its own single-request transcript. For a deterministic reference,
use FunASR 1.5.0 with inverse text normalization enabled, zero frontend
dither and the same input waveform. Strip the control tags before comparison.
