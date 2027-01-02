# Video segmentation accuracy (DAVIS foreground J)

`davis_foreground_j.py` scores text-prompted video tracking served by
`vllm-omni` (`POST /v1/videos/segmentations`) against DAVIS 2017 annotations.

## What the metric is

For each sequence, the frames are packed into a lossless MP4 and sent with one
text prompt. On every returned frame, the union of all predicted masks is
compared with the union of all ground-truth objects (IoU), then averaged over
the frames of the sequence. The final number is the mean over sequences.
Frames with no annotated foreground are skipped, DAVIS void pixels (label 255)
are ignored on both masks, and 255 is not counted as an object. The `Frames`
column is the number of scored frames.

The data and the region-similarity J (mask IoU) come from the
[DAVIS 2017 challenge](https://arxiv.org/abs/1704.00675). The protocol differs,
so it is **not** the standard DAVIS J&F:

- Input is one text prompt per sequence. The challenge's semi-supervised track
  starts from a ground-truth first-frame mask of each object, which a
  text-prompted API cannot use.
- Objects are merged into one foreground union. The challenge matches objects
  by identity and averages J per object.
- Only J is reported, no boundary F-measure.
- Frames with no annotated foreground are skipped, while the official
  evaluator scores them 1.0.
- Ten sequences, and the prompt-to-object mapping is a judgment.

Use it to compare models or revisions on the same script, not against
published DAVIS leaderboards.

The script parses the HTTP response of `/v1/videos/segmentations` (each frame
has `instances` with `id`, `score` and `mask`, see the
[API reference](../../../docs/serving/video_segmentation_api.md#response)), not
the offline `Omni.generate` payload.

The default sequence-to-prompt mapping is `DEFAULT_SEQUENCES` in the script
(ten sequences). `person` finds more people than DAVIS annotates for
`breakdance` and `dance-twirl`, which lowers J there.

## Prerequisites

- DAVIS 2017 (480p), downloaded by you from <https://davischallenge.org/davis2017/code.html>.
  No data is checked in. The script needs `JPEGImages/480p` and
  `Annotations/480p` under the root passed with `--davis`.
- `ffmpeg` with the `libx264rgb` encoder (lossless RGB H.264), `numpy`,
  `Pillow`, `requests`.
- A served model. `facebook/sam3` is gated: accept its terms on Hugging Face
  and export `HF_TOKEN`.

## Run

```bash
vllm serve facebook/sam3 --omni --port 8091

python benchmarks/accuracy/video_segmentation/run_davis_foreground_j.py \
  --davis /path/to/DAVIS --url http://localhost:8091
```

`--match-gt-count` also reports an oracle J that keeps only the N
highest-scoring objects (by first-detection score), where N is the number of
objects annotated in DAVIS. It uses ground truth, so it shows what the model
reaches if the object count were known, not what a text prompt alone gives.
The plain J is always reported next to it.

`--save-overlays DIR` writes ground truth (green) versus prediction (red)
overlays for sequences below `--overlay-threshold` (default 0.5), for manual
inspection. With `--match-gt-count`, a second `*_oracle.jpg` overlay shows the
masks of the kept top-N objects.

A sequence that fails to run (ffmpeg error, HTTP error, timeout, unreadable
file) is printed as `failed`, the rest still run, the mean line says how many
failed (`Mean of 9, 1 failed`), and the exit code is 1. A response that does
not have the documented shape raises instead of being skipped, so schema drift
cannot hide inside the mean. An overlay that cannot be written only prints a
warning; the score still counts. The script exits with 2 if `ffmpeg` is not on
`PATH`.

`--api-key` sends a bearer token to a server started with `--api-key`.
`--timeout` (seconds, default 1800) bounds both the ffmpeg packing and the
HTTP request of each sequence.

`--url` accepts the base URL with or without `/v1`. `--sequences` selects a
subset of the default mapping. The script prints a Markdown table.

## Unit tests

```bash
pytest tests/benchmarks/test_davis_foreground_j.py
```

## SAM 3 reference result

The recipe [`SAM3-Video-H200.md`](../../../recipes/facebook/SAM3-Video-H200.md)
records FP32 parity with Transformers on H200; this section is DAVIS accuracy
on MI300X.

`facebook/sam3`, ten default sequences, BF16, one AMD Instinct MI300X, vLLM
0.34.0, vLLM-Omni `43fafa6c5` (this change on top), run with
`--match-gt-count`. The plain J was identical in two full runs.

| Sequence (prompt) | Frames | GT objects | Returned objects | Foreground J | J, top-N by score (oracle) |
|---|---|---|---|---|---|
| blackswan (swan) | 50 | 1 | 1 | 0.956 | 0.956 |
| camel (camel) | 90 | 1 | 3 | 0.856 | 0.978 |
| cows (cow) | 104 | 1 | 1 | 0.948 | 0.948 |
| dog (dog) | 60 | 1 | 1 | 0.962 | 0.962 |
| goat (goat) | 90 | 1 | 1 | 0.927 | 0.927 |
| horsejump-high (horse) | 50 | 2 | 1 | 0.686 | 0.686 |
| car-shadow (car) | 40 | 1 | 9 | 0.898 | 0.977 |
| dance-twirl (person) | 90 | 1 | 64 | 0.249 | 0.853 |
| breakdance (person) | 84 | 1 | 30 | 0.170 | 0.959 |
| parkour (person) | 100 | 1 | 1 | 0.967 | 0.967 |
| **Mean of 10** | | | | **0.762** | **0.921** |

The low `dance-twirl` and `breakdance` scores come from the `person` prompt
returning every person in the scene (64 and 30 objects) while DAVIS annotates
one; the overlays show good masks. `horsejump-high` annotates horse and rider,
and the `horse` prompt returns one object, so the oracle does not help there.
