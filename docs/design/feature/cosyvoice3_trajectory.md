# CosyVoice3 rollout and replay

The `cosyvoice3_ar_only` deployment runs one Talker stage with
`final_output_type: token`. Select the export behavior at startup with
`stages[0].kv_transfer_config.kv_connector_extra_config.trajectory_mode`.
The default is `replay`. Only the CosyVoice3 ModelState, speculator and
connector interpret this setting. Restart to change modes.

| Mode | Input | Exported safetensors fields |
| --- | --- | --- |
| `rollout` | Text, reference audio and transcript through `POST /v1/audio/speech` | `prefix_embeddings[P, H]` and `generated_token_ids[T]` |
| `replay` | Saved trajectory through Python or `POST /v1/trajectories/replay` | `hidden_states[P+T, L, H]` and `token_ids[P+T]` |

## HTTP and Python entry points

The engine derives the `speech` task from a single final token stage, making
the Speech handler available. Set `response_mode: "token"` for the AR-only
Speech endpoint. Token mode requires a non-streaming request without word
timestamps. Its response contains the generated IDs, including any sampled
EOS. The Speech response doesn't carry the export path.

Set `VLLM_OMNI_REPLAY_DIR` to enable the replay route. It requires a single
final token stage with a registered replay adapter (currently
`cosyvoice3_talker`). Send `{"trajectory_id":"example"}` to
`POST /v1/trajectories/replay` to read `example.safetensors` under that
directory. The request accepts a bounded ID using letters, digits, underscores
and hyphens. An unavailable route configuration, unsupported stage or missing
trajectory returns 404. Invalid trajectory data returns 400.

For Python usage, see the [offline replay recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/FunAudioLLM/CosyVoice3-Trajectory-Replay.md).
Both paths build the same mixed prompt. Prefix positions use saved embeddings
and zero placeholder IDs. Generated positions use the Talker's speech
embedding table. The deployment enables `enable_prompt_embeds`. Replay runs
teacher-forced prefill and samples one continuation token. A terminal EOS
recorded in the input has a hidden-state row. The continuation reported in
`token_ids` by HTTP has no exported row.

## Request completion and file publication

Both token handlers drain the generation iterator after observing its final
result so frontend cleanup completes before the response is returned. File
publication happens independently.

During rollout the ModelState snapshots the complete conditioning prefix before
forward. The speculator disables target auxiliary-layer capture and hands the
prefix tensor reference to the worker connector.
The current capture requires the full prefix in one prefill step. At request
completion the scheduler puts the complete generated IDs in connector metadata
and can release attention KV blocks. A later worker step consumes the metadata
and copies the saved prefix to pinned CPU memory.

Replay delegates to the upstream extractor and hidden-state connector. It
writes aux states into a cache during compute steps, holds those blocks until
the export D2H completes, and reports `finished_sending` for scheduler
reclamation. Rollout has no block reclamation acknowledgement.

Both modes reuse the upstream background writer. It waits for the D2H event,
calls `save_file`, and releases the exclusive lock on close. Readers of locked
artifacts acquire a shared lock. An HTTP 200 can arrive before the artifact
exists or is readable. Keep the artifact and its lock until readers finish,
then remove both. The E2E test isolates files in a temporary directory and
cleans them up after all engines close.

## Validation

The paired E2E test exports a real Speech rollout, checks that its generated
IDs exactly match the response, then runs the same trajectory through online
and offline replay. It compares continuation IDs, exported input IDs and
hidden-state tensors position by position. With configured layers
`[2, 12, 21, 24]`, each replay file should contain `[P+T, 4, 896]` finite
values. Layer 24 is the pre-final-norm state. A 12-position replay therefore
has shape `[12, 4, 896]`. This parity check covers the two serving paths.
An independent reference forward would be needed to establish layer-value
parity against another implementation.
