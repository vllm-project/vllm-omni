# Realtime agent test bench

A page for trying a realtime model that sees a screen, hears you and acts, without installing anything on your computer.
It is the first piece of [#12856](https://github.com/vllm-project/vllm-omni/issues/12856), and its first task is the
"keep clicking the blue target" loop from [#12492](https://github.com/vllm-project/vllm-omni/issues/12492). It shows four
squares on a canvas. You say which one to click, and every hit moves all of them. The model sees the canvas, hears your
microphone and clicks inside the page. It cannot touch anything else on your computer.

This version drives Qwen3-Omni with server VAD.

## Run it

Install vLLM-Omni with the `server-vad` extra, then start the model. The default duplex profile uses two GPUs.

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
  --deploy-config vllm_omni/deploy/qwen3_omni_duplex.yaml --port 8091 \
  --allowed-origins '["http://localhost:7870"]'
```

`--allowed-origins` lets the page ask the server [what kind of request you made](#when-the-clicking-ends). Without it
the page still works, but it can't count for you, and an early stop of the model stays a stop.

Serve the page on your own computer. It is plain JavaScript, so there is nothing to build.

```bash
python -m http.server 7870 --bind 127.0.0.1 --directory examples/online_serving/realtime_agent_web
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
the model calls its `wait` tool, for example because you told it to stop, unless [you asked for clicks without an
end](#when-the-clicking-ends). It also pauses after three answers in a row that hit no square, unless the model is
[stuck on one click](#limits). A new screenshot is sent only while no response is running, so that it never lands
between a click call and its result.

## What belongs to the model

`agent.mjs` is the loop. It hears the server, checks and applies the clicks, and writes the trace. What is special about
one model is in a file of its own, so far only `qwen3_omni.mjs`:

| In the model's file | What it decides |
| --- | --- |
| `session` | The settings of the realtime session. |
| `refuses` | Whether the page can work with what the server says it can do. |
| `wantsScreenshot` | When the model gets a new screenshot. Qwen3-Omni gets one with every request, and one between two answers when the screen has changed. |
| `screenshot` | How the screenshot is sent. |
| `Help` | What the page does because this model often fails without it, see the next section. The loop runs without it too. |

To try another model, write such a file for it and use it in `main.mjs` in place of `qwen3Omni`.

## When the clicking ends

The model decides which colour to click and where. It is not reliable at knowing when to end: it sometimes calls `wait`
in the middle of a request, and it loses count. So the page helps with that part.

While the model starts on your request, the page sends the recording of it once more to the same server, to
`/v1/chat/completions`, and asks only what kind of request it is. The first click does not wait for the answer, so the
table below holds from the moment the answer is there. The question describes its tool in the prompt, in the form that
Qwen's chat template uses, because the server finds no template for this model when a chat request has `tools`.

| You asked for | What the page does |
| --- | --- |
| a stop | It applies no more clicks until you speak again. |
| a number of clicks | It counts, and applies no more clicks once the number is reached. If the model calls `wait` earlier, the clicking ends there. |
| clicks without an end, or a square and nothing about how many | If the model calls `wait`, the page opens a new conversation, sends your request again as audio, and tells the model what it has clicked so far. |
| "a few" clicks | It applies no more clicks after five. If the model calls `wait` earlier, the clicking ends there. |
| something else, or no answer came | The model's `wait` ends the clicking. |

The page goes on after a `wait` only if the model has clicked at least two squares for this request in the current
conversation, and if at least 90% of the squares it clicked since you last spoke have the same colour. The rest allows
for a wrong click, which the model often follows with a `wait`. A request that keeps switching between colours
therefore mostly stays in its conversation, because the model often gets the order wrong in a new one. If the model
waits before it has reached the second colour, the page can't tell and opens a new one.

The answer comes from the model too, so it can be wrong. If it takes "a few" for clicks without an end, the page goes on
too long. Say "stop" or press **Stop** then.

To see what the model does alone, turn off **Help the model to end and to go on** before you press **Start**. The page
then asks nothing about your request and never opens a new conversation by itself, so the model decides when to end. Three
things stay: the page pauses after three answers in a row that hit no square, it tells the model how many squares it
has clicked, and it reads both ways of [writing the coordinates](#which-clicks-are-applied). The `session_ready` row of
the trace says whether the help was on.

## Which clicks are applied

- **Stop** and Esc take away the model's control in the page first, and only then close the session. A click that
  arrives later is logged and not applied.
- A click is applied only if the squares have not moved since the last screenshot the server had acknowledged when it
  started that response. If you click a square while the model is deciding, its old click is dropped. So is a click of an
  earlier response that arrives after the next one has started.
- No click is applied while the server hears you speak.
- Each call runs at most once, and its coordinates must be inside the screen. Qwen3-Omni sometimes sends both
  coordinates inside `x`, as `{"x": [350, 95]}`. The page accepts that form too.

## Save trace

**Save trace** downloads the last session as JSON: screenshots sent, requests, responses, clicks and moves, all on the
browser's clock. It holds no audio or images, but it does hold what the model wrote. Every click and `wait` of the model
names its tool call in `call_id`, and in `screenshot` the screenshot the model had when it chose, by the `id` of that
`screenshot` row. `since_change_ms` on a click
counts from the moment the squares moved, or from the moment the server reported the end of your speech. Speech rows
with `replayed: true` are your last request, sent again by the page. A `request` row holds the kind of request in `asks`
and the time until that answer came in `ms`. A `restart` row says why the page opened a new conversation: after a `wait`
or after a `miss`.

## Limits

- Every screenshot stays in the conversation until the page opens a new one. The server accepts 200 images per session
  by default, and a small `max_model_len` can run out sooner. The page then ends the session and says so.
- The model can get stuck sending its last click again, sometimes after 10 right clicks and sometimes after 100. When
  it repeats a click and hits nothing, and has hit a square for this request before, the page opens a new
  conversation and sends your last request again, as audio. For this it keeps the last speech it heard in memory
  until you press **Stop**, and never saves it. If that speech names no square, such as "good, keep going", the new
  conversation doesn't know your colour, and the model may click squares of any colour. Say the colour again then.
- The server closes a session after five minutes without speech or a response. The page then says so.
- The squares differ only by colour, which is hard to see with some kinds of colour blindness. The list next to the
  canvas names the colour of every square that was clicked.
- Other models are refused unless they accept both image items and declared tools.
