# MiniCPM-o 5.5 realtime games with mouse control

Play Fruit Slice and 2048 in a browser, give commands in Chinese or let
MiniCPM-o 5.5 play. Both games use the same local server. The interface is in
Chinese. Manual play and two recorded Fruit Slice rounds work without a
checkpoint, microphone or GPU.

There are two ways to let the model play.

- [Browser control](#control-a-separate-browser) uses full screenshots and
  Playwright input. Try it on either game in manual mode or on another
  trusted test page. Only this option needs Playwright.
- [Assisted play](#play-with-minicpm-o) runs inside each game and can give
  the model coordinate hints and game-specific feedback.

## How assisted mouse control works

In assisted play MiniCPM-o chooses where to click from a game image. Both
games declare the same `click(x, y)` tool. Coordinates are integers from
0 to 1000 on each axis, from the top left to the bottom right of the
image. For example, `click(500, 500)` points at its center.

The browser maps the point to CSS pixels, hit-tests the visible page and
dispatches a synthetic left-click event only to the fruit canvas or a
direction button. A ring marks the click. The UI reports the result and
the next image shows what changed. A covered control, a miss or a move
that leaves the board unchanged cannot score. The app has no desktop
access and does not move the operating system pointer.

## Play locally

Run from the repository root with Python 3.10+ and `aiohttp` installed.

```bash
python apps/minicpmo_realtime_games/server.py
```

Open [the game menu](http://127.0.0.1:7865/). If you are running on a
remote machine, forward port 7865 and open the localhost URL. Only the web
port needs forwarding. Use localhost for microphone access.

- [Fruit Slice](http://127.0.0.1:7865/fruit_slice/) — Select **开始游戏**,
  then drag or swipe through fruit. **数字键提示** shows which number keys
  (1–9) to press. Chain hits within 1.35 seconds for up to 20 points per
  fruit. Bombs cost 30 points. A round lasts 60 seconds.
- [2048](http://127.0.0.1:7865/2048/) — Use the arrows, WASD, swipes or
  on-screen controls. Each pair of equal tiles can merge once per move.
  The preview tile enters after a valid move. Press Z to undo one move.

The [watermelon replay](http://127.0.0.1:7865/fruit_slice/?replay=1) and
[target-switching replay](http://127.0.0.1:7865/fruit_slice/?replay=voice)
reconstruct two earlier MiniCPM-o 5.5 sessions from recorded trajectories,
target changes and tool events at 1280×720. They contain no microphone
recordings or model audio. Replays never connect to the model or write high
scores. Live play does not use replay decisions. See [artwork provenance
and generation prompts](ART.md) for the generated Fruit Slice illustrations.

## Connect a model

For both games, use a trusted MiniCPM-o 5.5 checkpoint containing
`fc_protocol.py` and a compatible vLLM-Omni installation. See the
[duplex setup and tool protocol](../../docs/serving/realtime_duplex_api.md#minicpm-o-55).
The launcher enables `--trust-remote-code`.

**Start both services together.** Stop any copy of the web server on the
same port first. Activate your serving environment and run from the repository root.

```bash
export MODEL_PATH=/path/to/MiniCPM-o-5_5
bash apps/minicpmo_realtime_games/run.sh
```

The [single-GPU profile](thinker.yaml) runs the BF16 Thinker with FlashAttention 3,
8 GiB of KV cache and up to two sessions. Use a large-memory GPU with room for
the weights, cache and CUDA graphs. It accepts images and microphone input
and returns tool calls. For spoken replies in either game, use the
[default speech deployment](../../vllm_omni/deploy/minicpmo_5_5.yaml) instead.
It needs two GPUs, more than 80 GB on GPU 0, the TTS dependencies and
`assets/ref_audio_zh.wav` in the checkpoint.

```bash
GAME_AUDIO=1 bash apps/minicpmo_realtime_games/run.sh
```

On a shared host, pass your scheduler command as a prefix for inference.
For example, with `gpu run` use one of the following commands. The web UI
starts while you wait for allocation. Ctrl+C stops the launcher and its web server.

```bash
bash apps/minicpmo_realtime_games/run.sh gpu run --gpus 1 --
GAME_AUDIO=1 bash apps/minicpmo_realtime_games/run.sh gpu run --gpus 2 --
```

**Use an existing backend.** Run only the web server with
`--model-port PORT` to reach a local duplex server. For speech, also pass
`--ref-audio /path/to/ref.wav`. The proxy attaches the WAV only when the first
session update requests audio output. The launcher uses `WEB_PORT`
(default 7865), `MODEL_PORT` (default 18755) and model alias `minicpmo-5.5`.
To use another alias, enter it in **模型连接设置** in Fruit Slice or open
`/2048/?model=ALIAS`. Fruit Slice also allows a custom WebSocket URL.
Use only a trusted endpoint, since it will receive the game frames and any
enabled microphone input.

## Control a separate browser

Start the web and model services as above. On the computer with your display,
run these commands from the repository root. Use the default model alias
`minicpmo-5.5`. If the web service runs remotely, forward its port first.

```bash
python -m pip install aiohttp playwright
python -m playwright install chromium
python apps/minicpmo_realtime_games/browser_use.py --compact
```

Alternatively, set `CHROME_BIN` to an installed Chrome executable and skip
the Chromium download. Pass `--port` if your local web port differs from 7865.
The launcher opens a control window and a fresh, headless Chromium browser.
The image on the left is the target browser's live viewport. Opening
`computer.html` directly does not grant control.

1. **2048** opens by default. Keep the game in manual mode. Choose **仅点击**,
   check **只执行一步**, enter “请点击向左的箭头按钮。” and press **开始控制**.
   Check the board and the reported coordinates. For continuous play, uncheck
   single step, choose **仅按键** and try “请连续玩2048。每张图都要立即用
   key_press 按一个方向键移动棋盘，把相同数字合并。不要点击 AI 接管。”
2. **Fruit Slice** uses the same controller. Close the window and run
   `python apps/minicpmo_realtime_games/browser_use.py --url http://127.0.0.1:7865/fruit_slice/`.
   Click **开始游戏** in the preview, choose **仅拖动** and try “玩切水果。每帧看到水果就立即用鼠标从水果左边拖到右边，避开炸弹。不要点击其他按钮。”
3. **Other test pages** can use the same `--url` option. Try a page with
   colored buttons, select **仅点击** and ask “请用鼠标点击红色按钮，只点一次。”
   Check **只执行一步** to stop after one accepted input. The combined tool
   option also supports pointer movement. Keys are limited to the four arrows,
   Enter, Space, Tab and Escape.

Press **Esc** or **停止并接管** to stop. Clicking or dragging in the preview
also takes over. A gesture already sent to the browser can finish. The
controller stops on navigation or when the control tab becomes hidden.
Close the control window to end the temporary session.

Use only trusted test pages without sensitive content. Actions can change a
page and screenshots can contain misleading instructions. The controller
checks the target origin before capture and input. It has no access to your
usual browser profile or desktop. **用麦克风指挥** opts into microphone input.
While running, the model receives the task, viewport JPEGs and optional
microphone audio. The target needs no integration. The controller reads no
game state or DOM and adds no labels, click marks or hints to the images.

The viewport is 1080×810, or 720×810 with `--compact`. The model supplies
0–1000 coordinates. Playwright sends mouse or keyboard input to the page.
An acknowledgment reports only whether the input was sent. The next
screenshot shows the effect. A click may miss, a direction may be blocked,
and fast fruit may move before a drag arrives.

Continuous mode samples during input execution with at most two observations
in flight. Samples are at least 450 ms apart, or one second with the microphone.
The controller ignores stale decisions, including those based on frames
captured before the last action finished or before new speech. It renews
the model session after 48 observations and keeps the task and browser open.

## Play with MiniCPM-o

### Fruit Slice

Select **AI 挑战**, choose a fruit, skin color or **自定义组合** (custom
combination), then select **连接并开始**. Change targets from the top of
the playfield without losing time or points. **AI 视野** shows the last
image sent to the model.

Enable **用麦克风实时指挥** to speak a target. If you start without a target,
the game clock waits for one. After any speech warmup, the browser skips
idle frames until it detects speech or you choose a target. Speak after the
playfield appears and pause between commands. With the speech deployment,
**听 MiniCPM-o 语音回应** enables a short
spoken confirmation after a successful command. An empty observation warms
up speech before the clock starts. Speaking again interrupts the reply and
blocks cuts from the previous frame as soon as a 100 ms block contains speech.
The volume meter and reply mode appear below the player name. The speaker
button controls game sound effects independently.

| Example command | Target |
| --- | --- |
| 只切红色 | Red fruit (apples and strawberries) |
| 红色和黄色 | Apples, strawberries and pineapples |
| 除了绿色都切 | All fruit except watermelons |
| 红色不要草莓 | Apples only |
| 再加上绿色 | Add watermelons to the current selection |

**预判落点** (on by default) adds aiming hints to the model view. The
browser projects each visible fruit along its existing trajectory and
prints the estimated click coordinates on the fruit, including distractors.
The forecast starts at half a second and adjusts to the observed time
between capture and a click call. A fruit expected to leave the field
has no label. Turn this option off before connecting to use a fixed
coordinate grid and estimate positions visually.

The model chooses a fruit and returns a point. The browser never adjusts
that point or snaps to a target. The game tests it against the topmost
fruit at click time. Prediction error, overlap and recognition mistakes
can still cause misses. The game rejects bombs and fruit outside the
selected target. A new target,
speech, resize, pause or a manual click invalidates pending clicks. The
two offline replays retain the original numbered recordings and do not
exercise live mouse control.

The client waits for a pause before accepting `set_target`. If a call
arrives while you are speaking, the next 200 ms of quiet microphone input
can confirm it. Continuing to speak discards that early call. The transcript
and target must both parse and select the same fruit. A mismatch returns
a request to recheck the utterance without changing targets. The model can still
mishear a command or miss fruit. Check the target at the top of the
playfield and speak again or select it manually if needed.

### 2048

Select **AI 接管** to let the model play. The three speed buttons change the
observation interval. Inference can take longer. Move manually to take over,
or press Esc to stop AI play and close the microphone.

Select **开启语音** to allow microphone access, including when the AI is
already playing. **AI 接管** alone leaves the microphone off. Check the
level meter and speak one command at a time. Try “向上” (up), “向左移动” (left),
“你自己玩吧” (play automatically), “再快一点” (faster), “慢一点” (slower) or
“暂停游戏” (pause). A voice pause leaves the microphone open for the next
command. With the speech deployment, the game requests a short spoken
confirmation after executing a command. A new utterance interrupts playback.
The Thinker profile shows **仅文字回应** and still accepts microphone input.
Noise and recognition errors can cause missed or incorrect moves.

During automatic play the browser renders a compact view of the displayed
tiles and four direction buttons from their on-page positions. The page
disables directions that cannot change the board. In the automatic play view these
buttons are grey and only enabled buttons show their center coordinates.
The model still chooses and clicks a button. The client never substitutes
another direction.

For speech, the browser sends audio without an image while the player
is talking. It holds the last second until the player continues speaking
or pauses for 300 ms. This keeps a short command such as “向上” in the
same observation as the command image, even when the audio fills a whole
second. A single-unit command gets a silent lead-in. The image shows all
four direction labels and coordinates so the model can also identify a
blocked direction. The page reports that the move is unavailable and
leaves the board unchanged in that case.

Each utterance gets a session with only the `command` tool. The browser
ignores calls during listening. It also rejects lists of examples separated
by “、” as movement or takeover commands. A direction must match the transcript
and the button at the model's coordinates. Manual takeover invalidates
pending actions. Automatic play uses a separate session with
only the `click` tool. It resumes on the same board after any spoken
reply finishes playing. After 64 observations the client renews the
session to leave room for tool calls and replies.

## What the assisted games send

The server listens on 127.0.0.1. Both games use a same-origin WebSocket at
`/v1/realtime` by default. Each observation carries one second of mono
16 kHz PCM16, normally with a canvas JPEG. Fruit Slice omits the board
during speech so the previous target does not compete with a new command.
If no target is set, the empty board can show the confirmation cue as
soon as the player pauses.
In 2048, spoken confirmation frames carry silence without a board image.
Both clients acknowledge model audio only after the browser plays it.
The microphone is opt-in. The games never request desktop or camera access.
With the microphone off, observations use encoded silence and wait for
`input_audio_buffer.processed` before sampling again. In silent mode Fruit
Slice samples up to three times per second.
After 64 acknowledged frames it reconnects to leave room for tool calls in
the model context. The timer, score and current target carry over. With
voice enabled it uses one session at one frame per second.
The client deduplicates calls by
`call_id` and returns each tool result in `conversation.item.create`.

## Tests

From the repository root, use Node.js 20+ for the game and protocol tests.
The Python proxy tests require `aiohttp`, `pytest` and `pytest-asyncio`.
Both suites run on CPU without a model.

```bash
node --test apps/minicpmo_realtime_games/tests/*.test.mjs
python -m pytest -q apps/minicpmo_realtime_games/tests/test_server.py
```

To test browser clicks and manual takeover at desktop and phone sizes,
install Python Playwright 1.45+ and Chromium, or set `CHROME_BIN` to an
installed Chrome executable. The scripted model tests also drive a separate
HTML page and check trusted browser events and navigation handling.

```bash
python -m pytest -q apps/minicpmo_realtime_games/tests/test_click.py
```
