# C3 Bilingual Spoken Dialogue Benchmark

End-to-end **C3** ([EMNLP 2025 Main](https://aclanthology.org/2025.emnlp-main.1160/), [`arXiv:2507.22968`](https://arxiv.org/abs/2507.22968)) evaluation suite for spoken dialogue and omni-modality models served by `vLLM-Omni` over `/v1/chat/completions`.

C3 evaluates whether an end-to-end spoken dialogue model understands **phonological ambiguity** (pause, stress, intonation, heterographs, heteronyms, lexical tone), **semantic & syntactic ambiguity**, and **context dependency** (omission detection & completion, coreference detection & resolution, and dynamic multi-turn consistency) directly from spoken audio in **English** and **Chinese**, without providing transcripts or written disambiguation hints to the evaluated model.

---

## Dataset Overview & Evaluation Scopes

The benchmark pins [`ChengqianMa/C3`](https://huggingface.co/datasets/ChengqianMa/C3) at revision `451b53144ab4276a6a020609c16e324bf91e8410` (`CC BY 4.0`, `21` reference JSON files + `1,586` mono `24 kHz` MP3 speech files verified via [`audio_inventory.json`](audio_inventory.json)):

| Scope (`--scope`) | Languages | Subtasks | Scored Instances | Description |
| --- | --- | ---: | ---: | --- |
| **`automatic`** *(default)* | English + Chinese | `21` (`11` EN + `10` ZH) | **`1,045`** (`744` EN + `301` ZH) | Complete LLM-judged C3 benchmark (excludes the `34` phonological speech-generation items that require human listening). |
| **`single_turn`** | English + Chinese | `19` (`10` EN + `9` ZH) | **`973`** (`710` EN + `263` ZH) | Automatic single-turn subset (excludes dynamic `multi-turn` conversations). |
| **`full`** | English + Chinese | `25` (`12` EN + `13` ZH) | **`1,079`** (`756` EN + `323` ZH) | Full paper benchmark; includes `12` EN + `22` ZH phonological speech-generation items (accepts `--manual-annotations`). |
| **`partial`** *(subset mode)* | Any subset | Selected | **`42`** (`--mini` on `automatic`, `2`/subtask) | Requires `--mini`, `--categories`, or `--max-instances-per-subtask`; explicit `--scope partial` includes manual speech-generation subtasks unless filtered out. |

### Metric Aggregation (`BENCH-INV-003`)

For each evaluated language (`english`, `chinese`), C3 reports:

1. **Five Phenomenon Scores** (`0.0 ~ 1.0`, displayed as percentages in `RESULTS.md`):
   - `phonological`: micro accuracy across phonological ambiguity subtasks;
   - `semantic`: micro accuracy across semantic/lexical/syntactic ambiguity subtasks;
   - `omission`: equal-weight mean of `omission-detection` and `omission-completion` branch accuracies;
   - `coreference`: equal-weight mean of `coreference-detection` and `coreference-resolution` branch accuracies;
   - `multi-turn`: accuracy on final-turn consistency in multi-turn spoken dialogues (each user turn is sent sequentially with the model's own prior responses appended to `messages`).
2. **Language Macro Accuracy (`macro_accuracy`)**: unweighted mean across the included phenomena (`mean_of_phenomena`, primary C3 metric).
3. **Language Micro Accuracy (`micro_accuracy`)**: pooled instance accuracy (`correct / denominator`).
4. **Bilingual Mean Macro Accuracy (`bilingual_mean_macro_accuracy`)**: unweighted mean of English and Chinese macro accuracies when both languages are evaluated.

---

## Quick Start

### 1. Prepare and Validate the Dataset

```bash
# Download and verify the 42-instance --mini smoke subset (or omit --mini for all 1,045 automatic instances)
python -m benchmarks.c3 prepare \
  --dataset-root benchmarks/cache/c3_mini \
  --mini

# Re-validate local JSON and MP3 SHA-256 checksums at any time
python -m benchmarks.c3 validate \
  --dataset-root benchmarks/cache/c3_mini \
  --mini
```

### 2. Launch a Spoken Dialogue Model and Local Judge on `vLLM-Omni`

```bash
# Example A: Qwen3-Omni-30B-A3B-Instruct on GPUs 0,1
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091

# Example B: MiniCPM-o 4.5 (turn-based HTTP chat mode) on GPU 2
CUDA_VISIBLE_DEVICES=2 vllm serve openbmb/MiniCPM-o-4_5 --omni \
  --deploy-config vllm_omni/deploy/minicpmo_4_5_turn.yaml \
  --trust-remote-code --port 8092

# Local OpenAI-compatible LLM Judge (see benchmarks/c3/configs/judge.example.json)
CUDA_VISIBLE_DEVICES=3 vllm serve Qwen/Qwen3.8-27B --port 30000
```

> **Note on Multi-Turn Audio Limits (`limit_mm_per_prompt`)**: C3 `multi-turn` conversations contain up to `9` user audio turns in English and `16` user audio turns in Chinese within a single dialogue history. Ensure the served model allows at least `16` audio items per prompt (for example `MiniCPM-o 4.5` sets `audio: 64` by default; if a custom profile caps `limit_mm_per_prompt.audio` below `16`, raise it to `16` via `--stage-overrides` or deploy YAML).

### 3. Run End-to-End Evaluation (`generate` -> `judge` -> `score`)

```bash
python -m benchmarks.c3 run \
  --dataset-root benchmarks/cache/c3_mini \
  --output-dir benchmarks/results/c3_qwen3_omni_mini \
  --mini \
  --phase all \
  --base-url http://127.0.0.1:8091 \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --judge-config benchmarks/c3/configs/judge.example.json \
  --max-tokens 2048 \
  --max-concurrency 4 \
  --warmup 1
```

For hybrid-thinking checkpoints such as `MiniCPM-o 4.5` or `Qwen3-Omni-30B-A3B-Thinking`, pass `--enable-thinking false` (`chat_template_kwargs.enable_thinking = false`) to suppress chain-of-thought reasoning blocks during direct spoken dialogue evaluation; for non-thinking Instruct checkpoints such as `Qwen3-Omni-30B-A3B-Instruct`, leave `--enable-thinking auto` (the default).

Phased execution (`--phase generate`, `--phase judge`, `--phase score`) is fully resumable: completed predictions and judge verdicts are verified by SHA-256 before reuse, and `c3_results.json` records `generation_environment` (from `run.json`) separately from `scoring_environment`.

To evaluate with multiple judges (for example reproducing dual-evaluator setups), pass a JSON file with a `"judges"` list:

```json
{
  "judges": [
    {
      "name": "qwen3_judge",
      "model": "Qwen/Qwen3.8-27B",
      "base_url": "http://127.0.0.1:30000/v1",
      "enable_thinking": false,
      "decoding": {"temperature": 0.0, "max_tokens": 2048}
    }
  ]
}
```

---

## Output Artifacts

Each `--output-dir` contains:

| File | Purpose |
| --- | --- |
| `run.json` | Frozen generation manifest, sanitized launch/endpoint config, `code_fingerprint`, and `generation_environment` snapshot. |
| `predictions.json` | Per-instance single-turn or multi-turn model responses and source-audio SHA-256 digests. |
| `judge_manifest.json` | Validated judge roster with canonical endpoint and decoding SHA-256 fingerprints, persisted before judging. |
| `judgments.json` | Validated LLM judge verdicts tied to `prediction_sha256` and `prompt_sha256`. |
| `failures.json` / `judge_failures.json` | Per-instance generation and judge failure ledgers (automatically removed once a phase succeeds with zero failures). |
| `generated_audio/<key>/turn_*.wav` | Retained spoken outputs with SHA-256 digests recorded in `predictions.json` (mandatory for `full`-scope manual speech-generation items). |
| `RESULTS.md` | Human-readable Markdown summary table across languages and phenomena. |
| `c3_results.json` | Machine-readable category micro scores, phenomenon macro scores, coverage diagnostics, and separated `generation_environment` / `scoring_environment` provenance. |

---

## Citation

```bibtex
@inproceedings{ma2025c3,
  title     = {C3: A Bilingual Benchmark for Spoken Dialogue Models Exploring Challenges in Complex Conversations},
  author    = {Ma, Chengqian and Tao, Wei and Guo, Yiwen},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  year      = {2025},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2025.emnlp-main.1160},
  pages     = {22789--22807}
}
```
