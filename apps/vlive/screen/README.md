# vLive · Talk freely

Share a tab, window or display and ask MiniCPM-o 5.5 about what you see.
The browser sends microphone samples and screenshots through one
[`/v1/realtime` session](../../../docs/serving/realtime_duplex_api.md).
It plays the model's speech while continuing to send audio and frames.
There is no separate transcription, chat completion or speech synthesis service.

This is a **view-only** conversation. The model cannot type, click, or read files.
Share a single tab without private content whenever possible. The selected
pixels and microphone audio leave your computer if you forward the model port.
The page keeps captions and session events in memory. Server logging is separate.

## Start the model

Use the [MiniCPM-o 5.5 duplex setup](../../../docs/serving/realtime_duplex_api.md#minicpm-o-55)
with the speech dependencies, a trusted local checkpoint including its voice
assets, and a vLLM build that provides `MiniCPMO5_5`. The supplied deployment
overlay puts the three stages on one B300. Run from the repository root.
The session limit bounds admission and does not guarantee concurrent throughput.

```bash
VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=duplex CUDA_VISIBLE_DEVICES=0 \
  vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code \
  --served-model-name minicpmo-5.5 --host 127.0.0.1 --port 8091 \
  --deploy-config apps/vlive/screen/one-b300.yaml \
  --stage-init-timeout 1800 --init-timeout 3000 --parallel-stage-init
```

For a remote deployment, forward port 8091 to your computer. Keep the model
and the web server on loopback. Replace `gpu-host` with your SSH host.

```bash
ssh -N -L 127.0.0.1:8091:127.0.0.1:8091 gpu-host
```

## Open the page

```bash
python3 -m http.server 7874 --bind 127.0.0.1 --directory apps/vlive/screen
```

1. For this static server, open [vLive with direct PCM](http://127.0.0.1:7874/?transport=direct)
   in desktop Chrome. Confirm the header shows **8091 · Direct PCM**. Use settings to
   change the model alias or instructions before starting a call.
2. Choose **Share screen**, then select a tab or window in the browser picker.
   You can also start with audio only and share later.
3. Select **Start call**, allow microphone access, and wait for **Live**.
   Ask about a visible object, change the shared content, and ask what changed.
4. **Mute** silences microphone input while frames continue. **Stop sharing**
   ends display capture but leaves the voice call active. **End call** or
   **Esc** ends both. The browser's own stop-sharing control also ends video.

The default lets the model decide when to listen or speak. No server VAD is
required. **Interrupt** clears buffered playback. To also interrupt by speaking,
enable **Interrupt on speech** in settings before the call and install the
`server-vad` extra on the model host. This requests server-side interruption
and also uses a local level threshold to cut queued audio while the server
processes the new speech. Use headphones to reduce false triggers.

## Optional same-origin relay

If you already have a compatible local relay, let it serve the page on
`127.0.0.1:7874` instead of starting the static server. Open the [root URL](http://127.0.0.1:7874/).
The page checks `GET /link` for a JSON response with `protocol: 1` and
`mode` set to `pcm`, `opus` or `opus-both`. It uses the same origin's
`/v1/realtime` WebSocket for that call. The browser sends and receives the
same PCM16 messages in all modes. Compression on the remote hop belongs
to the relay, which is external to this example. A missing or incompatible
relay leaves the microphone off until you retry or explicitly choose direct
PCM on port 8091. Verify the destination before granting microphone access.

## Wire behavior and checks

The microphone runs at 16 kHz mono PCM16. Five 200 ms packets form one model
unit. When sharing, the first packet of each unit carries at most one JPEG,
scaled down to at most 960 pixels on its longer edge. The page encodes frames
asynchronously and caps each JPEG at 28 KiB, or 14 KiB when acknowledgements
lag. Late frames can be skipped. Small text and brief changes may be missed.

A local WebSocket can drain while the next network hop is still busy. The
page tracks completed model units as well as browser queue size. Processing
acknowledgements include server time, so they measure end-to-end variation.
The player uses that variation to adjust the initial screen-share buffer up
to 1.5 seconds. When more than three seconds of microphone data are still
outstanding, the player skips that extra reserve. A relay can also suggest
a bounded initial delay through
`vlive_buffer_ms` on an audio delta. Refill events appear in the session log.
The server can report speech onset from microphone levels even with turn
detection off. Only the optional interruption mode treats it as a local stop.
Long stalls or sustained bandwidth deficits can still cause gaps. The speaker uses the
returned sample rate and acknowledges playback per item. Network delays
can cause gaps. If the model ends a session at its context limit, start a
new call. A new call does not restore earlier model context.

Run the transport and worklet tests with Node.js 22 or newer.

```bash
node --test apps/vlive/screen/transport.test.mjs
```

For a browser check, share a tab showing a red square, ask its color, then
change the square to blue and ask again. Check the captions and listen
for both answers. Check the microphone meter during playback. With speech
interruption enabled, interrupt a longer answer and check the session events.
Stop sharing from the browser, then end the call. Confirm the display and
microphone indicators disappear and the WebSocket closes.
