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
recordings or model audio. The watermelon round was played with coordinates.
The older target-switching round used numbered fruit. Both replays redraw
the scene with the current grid and play back recorded outcomes. They never
connect to the model or write high scores. Live play does not use replay
decisions. See [artwork provenance and generation prompts](ART.md) for
the generated Fruit Slice illustrations.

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
and returns tool calls. For spoken replies in Fruit Slice, use the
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
image sent to the model. A fixed 5×5 grid helps it aim without numbering
the fruit. The main playfield stays clear.

Enable **用麦克风实时指挥** to speak a target. If you start without a target,
the clock waits for one. Speak after the playfield appears. With the speech deployment, **听 MiniCPM-o 语音回应**
allows brief spoken confirmations. An empty observation warms up speech
before the clock starts.

| Example command | Target |
| --- | --- |
| 只切红色 | Red fruit (apples and strawberries) |
| 红色和黄色 | Apples, strawberries and pineapples |
| 除了绿色都切 | All fruit except watermelons |
| 红色不要草莓 | Apples only |
| 再加上绿色 | Add watermelons to the current selection |

The model calls `slice_fruit(x, y)` with the center of a fruit. Both axes
use whole percentages from 0 to 100 across the image, with the origin at the
top left. The browser checks the topmost fruit or bomb under the point in
that observation. It cuts the same fruit at its current position only if
it is still visible and matches the current target. Pausing or changing
the target invalidates outstanding shots.

The browser keeps hit circles locally for each pending image. Calls apply
to the oldest unfinished image. Each one-second input ends with an ordered
`input_audio_buffer.processed` or, with voice, `input_audio_buffer.unit_done`
receipt that retires its image.

With voice enabled, `set_target` requires recent speech and a detected
pause. It carries a transcript and a target. When the transcript parses
as a supported rule, the client rejects conflicting targets. Check the
target display if a command is misheard.
The model can miss fruit.

### 2048

Select **AI 接管** to let the model play. The three speed buttons change the
observation interval. Inference can take longer. Move manually to take over,
or press Esc to stop AI play and close the microphone.

Select **开启语音** and speak one command at a time. Try “向左移动” (left),
“你自己玩吧” (play automatically), “再快一点” (faster), “慢一点” (slower) or
“暂停游戏” (pause). A voice pause leaves the microphone open for the next
command. Noise and recognition errors can cause missed or incorrect moves.

During automatic play the model sees a settled board and legal directions.
Speech temporarily replaces it with a listening or command prompt. The game
allows one action per observation and invalidates pending actions on manual
takeover. After 64 observations the client reconnects to leave room for tool
calls and replies in the model context. It waits for the current observation,
speech and queued audio to finish, then continues from the same board.

## What the browser sends

The server listens on 127.0.0.1. Both games use a same-origin WebSocket at
`/v1/realtime` by default. Each observation pairs a canvas JPEG with one
second of mono 16 kHz PCM16. The microphone is opt-in. The games never
request desktop or camera access. With the microphone off, observations use
encoded silence and wait for `input_audio_buffer.processed` before sampling
again. In silent mode Fruit Slice samples up to three times per second.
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
