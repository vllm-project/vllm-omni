# MiniCPM-o 5.5 realtime games

Play Fruit Slice and 2048 in a browser, give commands in Chinese or let
MiniCPM-o 5.5 play. Both games use the same local server. The interface is in
Chinese. Manual play and two recorded Fruit Slice rounds work without a
checkpoint, microphone or GPU.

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
`--ref-audio /path/to/ref.wav`. The proxy attaches the WAV to the first
session update, including for muted clients. The launcher uses `WEB_PORT`
(default 7865), `MODEL_PORT` (default 18755) and model alias `minicpmo-5.5`.
To use another alias, enter it in **模型连接设置** in Fruit Slice or open
`/2048/?model=ALIAS`. Fruit Slice also allows a custom WebSocket URL.
Use only a trusted endpoint, since it will receive the game frames and any
enabled microphone input.

## Play with MiniCPM-o

### Fruit Slice

Select **AI 挑战**, choose a fruit, skin color or **自定义组合** (custom
combination), then select **连接并开始**. Change targets from the top of
the playfield without losing time or points. **AI 视野** shows the last
numbered image sent to the model.

Enable **用麦克风实时指挥** to speak a target. If you start without a target,
the clock waits for one. Speak after the playfield appears and pause between
commands. With the speech deployment, **听 MiniCPM-o 语音回应** enables a short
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

The model calls `slice_fruit(id)` using the number drawn on a fruit in the
camera image. Each number is unique within the round. Bombs have no label.
The browser checks that the number appeared in the observed frame and
that the fruit is still visible and matches the current target. Pausing or
changing the target invalidates outstanding shots.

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
level meter and speak one command at a time. Try “向左移动” (left),
“你自己玩吧” (play automatically), “再快一点” (faster), “慢一点” (slower) or
“暂停游戏” (pause). A voice pause leaves the microphone open for the next
command. With the speech deployment, the game requests a short spoken
confirmation after executing a command. A new utterance interrupts playback.
The Thinker profile shows **仅文字回应** and still accepts microphone input.
Noise and recognition errors can cause missed or incorrect moves.

During automatic play the model sees a settled board and legal directions.
Speech temporarily replaces it with a listening or command prompt. The game
allows one action per observation and invalidates pending actions on manual
takeover. A command returned while listening is held until the next unit.
If it contains only trailing silence, the command runs once. More speech or
manual input cancels it. Outside automatic play, spoken mode starts a fresh
session for the next utterance to keep the previous reply from influencing
short direction commands. It also reconnects if automatic play stalls after
a reply or the session reaches 64 observations. This leaves room for tool
calls and replies in the model context. It waits for the current observation,
speech and queued audio to finish, then continues from the same board.

## What the browser sends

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
