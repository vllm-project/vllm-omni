# omni-shadow

`omni-shadow` computes the Rust decisions for one isolated shadow run. It reads
JSON Lines on stdin and writes one JSON array of actions per request line on
stdout, flushing after each reply. It opens no sockets and performs no side
effects. It reads no expected actions, times or observations.

```bash
cargo build --locked -p omni-shadow
```

## Requests

The first line must be the only `Reset`. It replies `[]`.

```json
{"kind":"Reset","cursors":[0,0]}
```

`cursors` holds the initial round-robin cursors for Stage 0 and Stage 1.

Each later line is a `Step`.

```json
{"kind":"Step","frame":"<raw snapshot JSON>","attached":[{"stage_id":0,"input_addr":"tcp://s0-a:7000","replica_id":0}],"event":{"kind":"start","id":"r0"}}
```

- `frame` is the publisher's snapshot JSON as a string. It passes through
  `SnapshotCache::on_frame` and must be fresh and routable.
- `attached` is the local client table for the step. Each stage must be 0 or 1,
  each address must be non-blank, and a stage may not repeat an address or a
  replica ID.
- `event` is an orchestrator `Event` with the same encoding as a replay trace.
  Request IDs must contain a non-space character.

The reply is the ordered `Action` array from `Orchestrator::handle`, using
the action encoding from replay traces.

## Rejection

Objects reject unknown fields and duplicate keys at any depth. A run accepts at
most 4096 steps and 1024 distinct request IDs. A line can contain at most 1 MiB,
excluding its newline, and must end with a newline.

The first rejected line ends the run without a reply for that line. Standard
error receives `omni-shadow: <label>`, where the label is one of the following
static values. They never include input text.

| Label | Cause |
| --- | --- |
| `line_too_long` | A line exceeds the size limit |
| `unterminated_line` | Input ends without a newline |
| `malformed_request` | Invalid JSON, wrong shape, unknown field or duplicate key |
| `reset_required` | A `Step` before `Reset` |
| `duplicate_reset` | A second `Reset` |
| `step_limit` | Too many steps |
| `request_limit` | Too many distinct request IDs |
| `invalid_attachment` | An unknown stage, a blank address or an ambiguous attachment |
| `invalid_event` | A blank request ID or bind address |
| `invalid_frame` | The snapshot codec rejected the frame |
| `snapshot_unavailable` | No fresh snapshot after the frame |
| `io` | Reading input or writing a reply failed |

| Exit status | Meaning |
| --- | --- |
| 0 | End of input after only accepted lines, including empty input |
| 1 | `io` |
| 2 | Any other rejection or an invalid command-line argument |
