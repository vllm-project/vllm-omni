# vLive browser demo

A page for trying the "keep clicking the blue target" loop from
[#12492](https://github.com/vllm-project/vllm-omni/issues/12492) without a Mac. It shows four squares on a canvas.
You say which one to click, and every hit moves all of them. The model sees the canvas, hears your microphone and
clicks inside the page. It cannot touch anything else on your computer.

This version drives Qwen3-Omni with server VAD.

## Run it

Install vLLM-Omni with the `server-vad` extra, then start the model. The default duplex profile uses two GPUs.

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
  --deploy-config vllm_omni/deploy/qwen3_omni_duplex.yaml --port 8091
```

Serve the page on your own computer. It is plain JavaScript, so there is nothing to build.

```bash
python -m http.server 7870 --bind 127.0.0.1 --directory apps/vlive/web
```

If the model runs on another host, forward its port first with `ssh -L 8091:localhost:8091 <host>`. Browsers only
allow the microphone on `localhost` or HTTPS.

Open <http://localhost:7870> in Chrome or another Chromium browser, press **Start** and say "Keep clicking the blue
square every time it moves." To switch, say "Now keep clicking the red square instead, every time it moves."

## What happens in one round

1. Server VAD finds the end of your sentence and the model answers with a `click` call.
2. The page checks the call and applies it. It tells the model which square it clicked and how many of each colour it
   has clicked since you last spoke, or that there was no square at that point. The model is never told whether it was
   the square you asked for.
3. After a hit the squares move. The page sends a new screenshot and asks for the next action.

Step 3 is a loop in the page, because Qwen3-Omni only acts when it is asked. The loop pauses until you speak again when
the model calls its `wait` tool, for example because you told it to stop, or after three answers in a row that hit no
square. A new screenshot is sent only while no response is running, so that it never lands between a click call and its
result.

## Which clicks are applied

- **Stop** and Esc take away the model's control in the page first, and only then close the session. A click that
  arrives later is logged and not applied.
- A click is applied only if the squares have not moved since the last screenshot the server had acknowledged when it
  started that response. If you click a square while the model is deciding, its old click is dropped.
- Each call runs at most once, and its coordinates must be inside the screen. Qwen3-Omni sometimes sends both
  coordinates inside `x`, as `{"x": [350, 95]}`. The page accepts that form too.

## Save trace

**Save trace** downloads the last session as JSON: screenshots sent, requests, responses, clicks and moves, all on the
browser's clock. It holds no audio or images, but it does hold what the model wrote. `since_change_ms` on a click
counts from the moment the squares moved, or from the moment the server reported the end of your speech. Speech rows
with `replayed: true` are your last request, sent again by the page.

## Limits

- Every screenshot stays in the conversation until the page opens a new one. The server accepts 200 images per session
  by default, and a small `max_model_len` can run out sooner. The page then ends the session and says so.
- The model can get stuck sending its last click again, sometimes after 10 right clicks and sometimes after 100. When
  it repeats a click and hits nothing, the page opens a new conversation and sends your last request again, as audio.
  For this it keeps the last speech it heard in memory until you press **Stop**, and never saves it. If that speech
  names no square, such as "good, keep going", the new conversation doesn't know your colour, and the model may click
  squares of any colour. Say the colour again then.
- The server closes a session after five minutes without speech or a response. The page then says so.
- The squares differ only by colour, which is hard to see with some kinds of colour blindness. The list next to the
  canvas names the colour of every square that was clicked.
- Other models are refused unless they accept both image items and declared tools.
