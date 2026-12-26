# Prepare a spoken reply during a pause

This client replays a 16 kHz mono PCM16 WAV at recording speed through three endpoints. It stops at the first confirmed turn. With early preparation enabled, chat can start privately while ASR continues listening. If the speaker resumes or ASR changes the words, the client discards the draft. Only after Silero confirms the end of the turn and ASR finalizes that audio does the client send text to speech.

## Start the services

The example uses Voxtral Mini Realtime for incremental ASR, Qwen3 for chat and Qwen3-TTS CustomVoice for streaming speech. Substitute compatible endpoints with the command-line options. The commands below use three GPUs on one host, one service per GPU. Run each in its own terminal. To colocate services, set a memory budget for each engine and start them in sequence so each one finishes its startup memory profiling.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 --served-model-name asr \
    --config-format mistral --load-format mistral --tokenizer-mode mistral --port 8001

CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-1.7B --served-model-name chat --port 8002

CUDA_VISIBLE_DEVICES=2 vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --omni --served-model-name speech \
    --deploy-config vllm_omni/deploy/qwen3_tts_fused_single_gpu.yaml --port 8003
```

## Compare the two policies

Run the client from the repository root with vLLM-Omni, ONNX Runtime and the pinned Silero VAD model available. Download the VAD weights once:

```bash
hf download istupakov/silero-vad-onnx silero_vad.onnx \
    --revision 8b14476858ef240c50b3884bb38cc67290c1cc70 --local-dir ./silero
```

Record a request such as “Set a timer for five minutes … sorry, fifteen minutes.” Use the same WAV, endpoints and voice for both runs. Pick new output paths for each invocation.

```bash
for pause in 0 200; do
    python examples/online_serving/cascaded_voice/client.py request.wav \
        --asr-url ws://localhost:8001/v1/realtime --asr-model asr \
        --chat-url http://localhost:8002/v1/chat/completions --chat-model chat \
        --chat-template-kwargs '{"enable_thinking":false}' \
        --tts-url http://localhost:8003/v1/audio/speech --tts-model speech \
        --voice Vivian --language English --vad-model ./silero/silero_vad.onnx \
        --draft-after-ms "$pause" --stable-ms 120 --endpoint-ms 960 --output "reply-$pause.pcm"
done
ffplay -f s16le -ar 24000 -ch_layout mono reply-200.pcm
```

The playback command assumes the 24 kHz Qwen3-TTS output. Set its rate to match the speech endpoint when using another model.

A pause of zero waits for the final transcript. With 200 ms enabled, the client checks the pause and the time since the last ASR change on each 32 ms audio frame. The two conditions can overlap. It starts up to two private requests per turn. A candidate can supply the reply only if the entire chat request matches the final request. The example asks for one short spoken sentence. It can release a phrase on a question mark, exclamation mark, CJK sentence terminator or newline. An English declarative reply waits for chat completion to avoid splitting decimals and abbreviations. A matching draft has one second after commit to supply its first phrase before the client retries on the final request. Keep tools and other side effects outside the speculative path.

The JSON result contains the final ASR text, phrases submitted to TTS, and the number of private requests started and discarded. Timings are milliseconds from Silero's estimate of the last speech boundary. Compare `first_non_silent_pcm_ms`, when the client receives the first chunk with a PCM16 sample of absolute value at least 256. Audio-device buffering adds more time. A shorter final endpoint can cut a user off during a correction, so compare the final transcript and spoken answer alongside latency.
