# Robot policy serving benchmark

`bench_robot.py` measures how many robots one server can drive through the
OpenPI endpoint (`/v1/realtime/robot/openpi`). Each simulated robot holds one
websocket and waits for every reply before sending again, as the protocol
requires; the benchmark sweeps the number of robots and reports what a robot
would see: latency, time spent with no action to execute, and deadline misses.

It drives policies served on the OpenPI endpoint through observation profiles;
a new policy may need a new profile. The handshake gives the image resolution;
a profile gives the observation keys:

| Profile | Policy | Notes |
| --- | --- | --- |
| `pi0` | π0 | 3 cameras, 32-wide state |
| `pi05` | π0.5 (`lerobot/pi05_base`) | 3 cameras, 32-wide state; for fine-tuned checkpoints set `--state-dim` to their width |
| `gr00t-droid` | GR00T-N1.7, DROID embodiment | nested `video` / `state` / `language` |
| `dreamzero-droid` | DreamZero-DROID | 3 cameras; one frame on a session's first request, four after (as `examples/online_serving/dreamzero/openpi_client.py`) |

`python benchmarks/robot/bench_robot.py --list-profiles` prints them.

## Pacing

| `--mode` | Robot behavior | Use it for |
| --- | --- | --- |
| `closed` | Sends the next observation as soon as a chunk arrives | Peak throughput |
| `paced` | Executes `--exec-steps` actions at `--control-hz`, then sends and stands still until the reply | Synchronous deployments |
| `async` | Sends the next observation while `--prefetch-steps` actions are still left; the reply must arrive before they run out | Asynchronous / real-time chunking deployments |

Paced and async robots start spread over one chunk period, so they do not all
arrive at once.

## Metrics

Per robot count:

- latency p50/p90/p99/max, overall and split into the **first step** of each
  session and **steady state**. The first step may include session setup and,
  when robots start together (closed mode), queueing behind the other robots'
  first requests.
- throughput (inferences per second)
- **stall**: time a robot had no action to execute, as a share of its run,
  measured from when its current chunk runs out to when the next one arrives.
  A request sent late still stalls the robot from the moment its chunk ran out,
  and a session's first request has no chunk, so its whole latency counts. A
  new episode starts with no chunk either: its first request stalls from when it
  is sent, or from when the previous chunk ran out if a slow reset outlasted it.
- **deadline misses**: requests whose latency exceeds `--slo-ms` (default in
  async mode: `prefetch_steps / control_hz`). This is a round-trip deadline;
  stall is what the robot actually lost.
- **capacity**: going up from the smallest robot count, the last count before
  the first one with more than `--max-miss-rate` misses or any error. With 1, 2
  and 8 passing but 4 failing, capacity is 2.
- latency by step within an episode, and **latency spikes** (steady-state
  inferences above 3x the median). For stateful policies a spike can mean the
  server evicted a session and rebuilt it.
- reset latency (with `--episode-length`)

All robots run in one Python process, so automatic garbage collection is off
during the timed phase of each robot count: a full collection would pause every
robot at once and be counted as late replies.

## Examples

The client needs the `websockets` package, which a normal vLLM-Omni install
does not declare (the `dev` extra does). `--list-profiles` and `--compare` work
without it.

```bash
pip install websockets
```

Start a server, e.g. π0.5:

```bash
vllm serve <pi05 checkpoint> --omni --deploy-config vllm_omni/deploy/pi05.yaml --port 8000
```

Peak load:

```bash
python benchmarks/robot/bench_robot.py --profile pi05 --num-robots 1,2,4,8 --mode closed --num-requests 50
```

15 Hz robots that execute 8 actions per chunk and ask again with 4 left; 20
inferences per episode:

```bash
python benchmarks/robot/bench_robot.py --profile dreamzero-droid --num-robots 1,2,4 \
    --mode async --control-hz 15 --exec-steps 8 --prefetch-steps 4 --episode-length 20 \
    --result-json dz.json --records-jsonl dz.jsonl
```

Check that serving robots together does not change their actions. With
`--seed`, each robot's observations and per-request seeds depend only on its
id, so robot 3 can be replayed alone:

```bash
python benchmarks/robot/bench_robot.py --profile pi05 --num-robots 8 --seed 0 --save-actions together.npz
python benchmarks/robot/bench_robot.py --profile pi05 --num-robots 1 --robot-offset 3 --seed 0 --save-actions alone3.npz
python benchmarks/robot/bench_robot.py --compare together.npz alone3.npz
```

The comparison is exact only for policies whose sampling follows the
per-request `seed` (see `docs/serving/openpi_api.md`). `--compare` takes the
concurrent run first and exits with status 1 when the shared actions differ by
more than `--atol` (default 0) or when either run is missing a planned request,
or an action name, of a replayed robot, so it can gate a script. A run that saves actions also exits
with status 1 if any request failed.

A reply that is not an error still counts as one when it breaks the server's
action contract for the handshake (`vllm_omni/entrypoints/openpi/action_contract.py`:
empty, non-finite, or a shape that does not match `action_horizon` and
`action_dim`) or holds fewer actions than `--exec-steps`. A sweep with
`--exec-steps` above the handshake's `action_horizon` is refused.

## Output

- `--result-json`: the config, the server's handshake, `--metadata` fields
  (e.g. `--metadata model=lerobot/pi05_base --metadata commit=<sha>`), one
  summary per robot count, and the capacity
- `--records-jsonl`: one line per request (`robot`, `episode`, `step`, `kind`,
  `t_send`, `latency_s`, `stall_s`, `error`, `action_shape`)
- `--save-actions` (a `.npz` path): actions keyed `r<robot>/i<request>/<name>`, plus
  `r<robot>/planned`, the number of requests each robot planned; with several
  robot counts, one file per count (`x.npz` becomes `x_n1.npz`, `x_n2.npz`, ...)

Files are rewritten after every robot count. If a count cannot finish (the
server closes a connection, or a reply takes longer than `--request-timeout`,
300 s by default), the sweep stops there, the files keep the finished counts
plus an `aborted` entry, and the exit status is 1. The server closes sockets
that stay silent for `--robot-openpi-idle-timeout` (30 s by default). Robots
waiting for the others after warmup, or between paced requests, send an empty
frame every `--keepalive-s` (10 s by default), which the server ignores; keep
it below the server's timeout.
