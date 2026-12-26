# Realtime agent test bench

A page for trying a realtime model that sees a screen, hears you and acts, without installing anything on your computer.
It is the first piece of [#12856](https://github.com/vllm-project/vllm-omni/issues/12856). The model sees a canvas, hears
your microphone and acts inside the page. It cannot touch anything else on your computer.

Choose what is on the canvas under **Task**:

- **Moving squares.** Four squares. You say which one to click, and every hit moves all of them. This is the "keep
  clicking the blue target" loop from [#12492](https://github.com/vllm-project/vllm-omni/issues/12492).
- **Order form.** A small T-shirt order with a name, a city, three sizes and a Send button. The model clicks a field,
  types into it and gets the order ready. Only you can send it. Nothing is really ordered. The questions change places
  on every new form.

This version drives Qwen3-Omni with server VAD.

## Run it

Install vLLM-Omni with the `server-vad` extra, then start the model. The default duplex profile uses two GPUs.

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
  --deploy-config vllm_omni/deploy/qwen3_omni_duplex.yaml --port 8091 \
  --allowed-origins '["http://localhost:7870"]'
```

`--allowed-origins` lets the page ask the server [what kind of request you made](#when-the-clicking-ends). Without it
the page still works, but it can't count for you, an early stop of the model stays a stop, and in the order form a
click of the model on Send gets a complete form ready, whether you asked for it or not.

Serve the page on your own computer. It is plain JavaScript, so there is nothing to build.

```bash
python -m http.server 7870 --bind 127.0.0.1 --directory examples/online_serving/realtime_agent_web
```

If the model runs on another host, forward its port first with `ssh -L 8091:localhost:8091 <host>`. Browsers only
allow the microphone on `localhost` or HTTPS.

Open <http://localhost:7870> in Chrome or another Chromium browser, press **Start** and say "Keep clicking the blue
square every time it moves." To switch, say "Now keep clicking the red square instead, every time it moves."

For the order form, say "My name is Ada, I live in Paris and I want a large. Then send it." The page then shows that the
form is ready. Check the name and city, then click **Send** to confirm, or say what is wrong, such as "Sorry, make
that Lyon."

## What happens in one round

This is the moving squares task. The order form uses the same loop, with a `type_text` tool next to `click`. One thing
is different, see [Whole plans in the order form](#whole-plans-in-the-order-form).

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

`agent.mjs` is the loop: it hears the server and asks for the next action. `steps.mjs` checks and applies the clicks. What
is special about one model is in a file of its own, so far only `qwen3_omni.mjs`:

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

This is for the moving squares. In the order form the page asks only [whether you want to
send](#when-the-model-clicks-send).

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
then asks nothing about your request and never opens a new conversation by itself, so the model decides when to end. Two
things stay: the page pauses after three answers in a row that hit no square, and it tells the model how many squares it
has clicked. The `session_ready` row of
the trace says whether the help was on. In the order form the page then doesn't ask [whether you want to
send](#when-the-model-clicks-send) either.

## Whole plans in the order form

The model often answers with several steps at once. The squares move after every click, so only the first step can be
right, and the page drops the others and asks again. The boxes of the form stay where they are, so there the page
carries out all the steps of an answer, each one after the screen has shown the one before. Then it waits for you.

It works this way because Qwen3-Omni planned the form well and then went wrong when it was asked again after every
step. It sent the form too early or made up what was missing.

- If you start to speak, or press **Stop**, the steps that are left are not applied.
- The rest is also dropped after a step that hit nothing, or if you change the form yourself in between. The page then
  asks the model again.
- Send is refused when something is missing, or when a text field was opened and nothing was typed. The page then waits
  for you and doesn't ask the model again.
- After an answer with only one step, or one that ends with a text field still open, the page asks for the next step.
  Qwen3-Omni mostly answers a correction this way. When nothing is left to do, it then often clicks Send, although
  nobody asked for it.

## When the model clicks Send

Before a click of the model on Send counts, the page sends the recording of what you last said to
`/v1/chat/completions` and asks one thing: do you want the order sent now? The server lets the model answer only with
`send` or `not_send`.

- If you do, the click counts, and the page goes on as described [below](#only-you-can-send-the-form).
- If you don't, the click isn't applied, the steps after it are dropped, and the page waits for you.
- The question is sent only when the model clicks Send, so all other steps are as fast as before.
- The page goes by your last request only. If you asked to send and then say something else, such as a correction or what
  was missing, ask again or click **Send** yourself.
- If no answer comes, the click counts. Nothing goes out without your own click anyway.

The answer comes from the model too, so it can be wrong. If it takes a wish to send for something else, click **Send**
yourself.

## Only you can send the form

When the model clicks Send, the page marks the form as ready and waits. The order goes out only when you click **Send**
on the form yourself. The page knows your click from the model's, because the model acts through tool calls.

- When you start to speak, the form is no longer ready, whatever you say. The model then makes your correction.
  The same happens when you change the form yourself. To get it ready again, ask for it, or just click **Send**.
- Your own click on **Send** sends a complete form, also when it isn't marked as ready. Only an open text field with
  nothing typed into it stops the first click. If you have just said a correction, wait until you see it in the form.
- Saying "yes" doesn't send it. The page doesn't get a transcript of what you say, so it could only rely on the model to
  tell a yes from a no, and the model has clicked Send right after "Stop! Do not send it."

This blocks early sends in the page. It doesn't make the model better at waiting.

## Which clicks are applied

- **Stop** and Esc take away the model's control in the page first, and only then close the session. A click that
  arrives later is logged and not applied.
- A click is applied only if the squares have not moved since the last screenshot the server had acknowledged when it
  started that response. If you click a square while the model is deciding, its old click is dropped. So is a click of an
  earlier response that arrives after the next one has started.
- No click is applied while the server hears you speak.
- In the order form, a step that changes nothing, such as clicking the field that is already selected, counts as a miss.
  A sent form takes no more input. After 20 steps the loop pauses until you speak again.
- Each call runs at most once, and its point must be inside the screen.

## Save trace

**Save trace** downloads the last session as JSON: screenshots sent, requests, responses, clicks and moves, all on the
browser's clock. It holds no audio or images, but it does hold what the model wrote and what is in the form. Every action
and `wait` of the model names its tool call in `call_id`, and in `screenshot` the screenshot the model had when it chose,
by the `id` of that `screenshot` row. An action that could not be read has `invalid` as its `outcome` and the input as
the model sent it in `wrote`. `since_change_ms` on a click counts from the moment the squares moved, or from the moment
the server reported the end of your speech. Speech rows with `replayed: true` are your last request, sent again by the
page. A `request` row holds the kind of request in `asks` and the time until that answer came in `ms`. A `restart` row
says why the page opened a new conversation: after a `wait` or after a `miss`. Choosing another task clears the trace.

## Add a task

A task is one object, like `squares` in `screen.mjs` or `form` in `form.mjs`:

- `instructions` for the model, and `actions`, the tools it may use: `click`, `type_text` or both.
- `nothingHit`, what the model is told when its action changed nothing, and optionally `reminder`, what it is told after
  every action that worked.
- `plans: true`, if the screen stays in place, so that all the steps of one answer are carried out. Such a task never
  opens a new conversation by itself.
- `asksKind: true`, if the page should find out [when the clicking ends](#when-the-clicking-ends). It then also needs
  `hitResult` and `goOn`, what the model is told after a hit and in a new conversation, both made from the list of hits.
- `question`, one of the questions in `request.mjs`: `clicking` for `asksKind`, or `sending`, if the screen has a
  `sends(point)` that is true for a click on its Send button.
- `maxSteps`, if the task has an end. The loop pauses after that many steps, until you speak again.
- `hint`, `label`, `changed`, `target` and `outcomes`, the texts for the page and the names in the trace.
- `Screen`, the class that holds and draws the task.

The class takes `{ onMoved }` and has:

- `layout`, a number that goes up on every change, and `moving`, which is true until the change can be seen. Then it
  calls `onMoved`.
- `click(x, y, by)` and, if the task uses it, `type(text)`. They return the name of what was hit, or `null` when nothing
  changed. `by` is `'user'` when the user clicked, and left out when the model did.
- `draw(context)`.
- With `plans`, `turn`: `'user'` when only the user can go on, `'model'` when a step is half done, or `null`. And
  `already`, which is true when the last step changed nothing because it was done before.
- Optionally `message`, a text the model gets as the result of its action, `prompt`, a text for the user while the page
  waits, `heard()`, which is called when the user starts to speak, `state`, which goes into the trace, and `sent`, which
  makes **Start** give a fresh screen.

Then add it to `TASKS` in `main.mjs` and to the list in `index.html`. The loop in `agent.mjs` stays the same.

## Plug in another model or a pair of models

A model that answers on `/v1/realtime` with the page's tools needs only [a file of its own](#what-belongs-to-the-model).
For anything else, such as one model that talks with the user and another one that plans in the background, use `Steps`
in `steps.mjs`. It carries out the steps of a plan on the screen, cancels them and says what happened. It never asks a
model itself. `Agent` in `agent.mjs` uses it for Qwen3-Omni, and `tests/examples/realtime_agent_web_steps.mjs` for a small pretend pair.

```js
const screen = new task.Screen({ onMoved: () => steps.moved() }); // carries out the next step, if one is waiting
const steps = new Steps({
  screen,
  task,
  onStep: ({ plan, step, outcome, output }) => {}, // tell the planner what the step did
  onCut: ({ plan, reason }) => {}, // the rest of this plan won't be applied
  onEnd: (plan) => {}, // every step of this plan has been reported, but the screen may still be moving
  allows: (input) => true, // optional, may this step be applied? See below
});
```

With `allows` your setup can check a step first, as `Agent` does [before a click on Send](#when-the-model-clicks-send).
`false` means no: the step comes back as `unasked`, and the rest of the plan is dropped. `null` means that you don't know
yet: the step waits until you call `steps.moved()`. Only tasks with `plans: true` can wait, in the others `null` counts as
`false`. Without `allows`, a click on Send always gets a complete form ready.

`toolsOf(task)` gives the tools to declare to your planner. Coordinates run from 0 to 1000 in both directions.

| Call | When |
| --- | --- |
| `begin(plan, layout, screenshot)` | You ask the planner. `plan` is a new name of your choice, and `layout` is `screen.layout` at the moment of the screenshot you send. Take it only while `screen.moving` is false, or it shows the old screen. `screenshot` is a name for that screenshot in the trace, and can be left out. Don't wait for the first step with `begin`, or a plan from before the user's correction looks like a new one. |
| `add(plan, step)` | A step arrives. It looks like a function call: `{ name, arguments }`, with the arguments as JSON text. Other fields, such as an id, come back untouched. |
| `end(plan)` | The planner has sent its last step. Call it once. |
| `speechStarted()`, `speechStopped()` | The user starts or stops talking. |
| `stop()` | The user pressed **Stop**. Nothing is applied after that. A new session needs a new `Steps`. |

Every step gets one `onStep`. `outcome` is `hit` if it changed something, otherwise the reason why it didn't, and `output`
says the same in words for the model. A `begin` ends the plan before it: its steps come back as `replaced`, also those
that arrive later, and it gets no `onCut` or `onEnd`.

`onCut` comes at most once for a plan, and only for tasks with `plans: true`:

| Reason | What happened |
| --- | --- |
| `spoken` | The user started to speak. |
| `stopped` | The user pressed **Stop**. |
| `dropped` | A step hit nothing or made no sense, or the page has applied `maxSteps` steps since the user last spoke. After `maxSteps`, wait for the user. |
| `stale` | The screen isn't the one in the screenshot any more, for example because the user clicked. The page notices it at the next step. |
| `handed_back` | Only the user can go on now, for example after the model clicked **Send**. |

A plan that begins while the user is speaking isn't applied either. Its steps come back as `spoken`, without an `onCut`.

After that, begin a new plan with a new screenshot when it is the planner's turn again.

A `wait` changes nothing on the screen. It comes back as `ok`, or with a reason if a step before it failed. What it means
is up to you.

### A speech recognizer and a vision language model

`cascade_proxy.py` puts a recognizer and a VLM, each on its own vLLM server, behind the events the page uses, so the
page, its tasks and its trace stay the same. The chat model needs tool calls, so start it with automatic tool choice
and the parser of its family. On one GPU, split the memory between the two servers.

```bash
vllm serve Qwen/Qwen3-ASR-1.7B --port 8001 --gpu-memory-utilization 0.08
vllm serve Qwen/Qwen3.8-27B --port 8002 --gpu-memory-utilization 0.75 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
python examples/online_serving/realtime_agent_web/cascade_proxy.py \
  --asr http://localhost:8001 --asr-model Qwen/Qwen3-ASR-1.7B \
  --llm http://localhost:8002 --llm-model Qwen/Qwen3.8-27B \
  --allowed-origins http://localhost:7870 --port 8091
```

On the page, keep the server at `ws://localhost:8091`. The model field and **Help** work as before; the page's own
question about your request also goes through the proxy.

The proxy cuts sentences with the same detector and settings as `server_vad`, and answers when a sentence ends or the
page sends `response.create`. Each answer sees what was said and shown before it started. If the last sentence can't be
transcribed, or is transcribed as nothing, the answer ends `failed` without steps, and the next one tries that sentence
again. A sentence that was never heard before a later one shows up to the model as unheard.

What is different from a duplex model:

- A word the recognizer gets wrong stays wrong. For "Sorry, make that Lyon." Qwen3-ASR wrote "Leon", so the model
  changed the name in the order form, not the city. The screen can't help the recognizer.
- The reply starts only after the transcript and the whole chat answer are back, so the first step comes later.
- The saved trace keeps the model name from the page, not the two models behind the proxy.

## Limits

- Qwen3-Omni often clicks Send in the order form before you ask. When you add or change something and don't ask to send,
  it clicked Send anyway in 5 of 7 tries in one live round and in 3 of 8 in the next. Since then the page asks
  [whether you want to send](#when-the-model-clicks-send). If the answer is wrong or missing, the form still says it is
  ready although you may not be done.
- Read the form before you confirm it. In the last live round 11 of 12 sessions were right. In the other one the model
  heard "Fill in David" as the name "Ellen David".
- The order form needs a mouse or a touch screen for the last click.
- If you speak while the model is still answering, the log can show that a result "belongs to a cancelled call". Those
  steps were not applied, and the session goes on.
- Every screenshot stays in the conversation until the page opens a new one. The server accepts 200 images per session
  by default, and a small `max_model_len` can run out sooner. The page then ends the session and says so.
- The model can get stuck sending its last click again, sometimes after 10 right clicks and sometimes after 100. When
  it repeats a click on the moving squares and hits nothing, and has hit a square for this request before, the page
  opens a new conversation and sends your last request again, as audio. For this it keeps the last speech it heard in
  memory until you press **Stop**, and never saves it. If that speech names no square, such as "good, keep going", the
  new conversation doesn't know your colour, and the model may click squares of any colour. Say the colour again then.
- The server closes a session after five minutes without speech or a response. The page then says so.
- The squares differ only by colour, which is hard to see with some kinds of colour blindness. The list next to the
  canvas names the colour of every square that was clicked.
- Other models are refused unless they accept both image items and declared tools.
