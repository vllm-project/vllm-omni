# HunyuanImage-3.0 offline text AR throughput on four Ascend A2 devices

Report date 2026-12-11. The primary metric is generated tokens/s for the complete warmed offline AR stage. The measured window includes fixed admission, prefill and decode for eight prompts of 1,238–1,243 input tokens, each with 32 greedy output tokens. Each arm starts a fresh engine, warms up twice, measures three batches and generates a ninth, held-out prompt separately. Pair order is A/B, B/A, A/B. All arms run on a single four-device reservation in BF16 TP4 with 2,048 scheduled tokens and prefix caching disabled.

The two [A/A references](reference) run stock `dda822f4a7e1839b34abc09a2cbb4dbee07ee7eb`. [Inputs and exact prompt IDs](inputs.json), [returned text and token IDs](outputs), [raw timing and per-step token IDs](trials), [effective engine settings](runtime), and [package versions](environment.json) are retained. The clock stops on synchronous completion of each group of eight. Each reading below is the median of three batches, and each aggregate gain is the ratio of the two arm medians. The quality comparison includes warmups.

## Direct routing against its standalone parent

Baseline `35a84d83987a68253c4be747bf693878c6b187db`. Candidate `9d8bc2a45511cbaecbd7d3475dee310ca8a2f0a7`.

| Pair | Baseline tokens/s | Candidate tokens/s | Paired change |
|---|---:|---:|---:|
| 1 | 40.63 | 40.02 | -1.50% |
| 2 | 40.05 | 41.25 | +3.01% |
| 3 | 40.16 | 40.39 | +0.57% |

Median 40.16 → 40.39 tokens/s (+0.57%). Baseline peak-to-peak spread 1.45%. All pairs positive: False. All 30 full eight-prompt batches and six held-out outputs match the independent A/A token IDs: True.

The frozen acceptance gate requires exact tokens, three positive paired changes and a ratio-of-medians gain at least 2% that exceeds baseline peak-to-peak spread. This comparison **did not pass** that gate.

CPU and Ascend each matched all expert IDs and every byte of the rounded FP32 combine weights across 108 operator cases and 62,010 token rows. The stacked child is exactly one commit atop the packed RoPE parent. Its patch and the standalone change have identical stable patch IDs (`5920269c6e80992e1bae61fea976ee4a63b2aba5`). The reported speed applies to this TP4 eager topology. In vLLM paths which dispatch full router logits between ranks, each token now carries 64 FP32 routing values instead of 16 packed values for top-8; those EP/PCP topologies were not measured.

## Reproduce

Check out the baseline and candidate named above, install the pinned runtime and Ascend batch-invariant operator package, and configure its OPP libraries using the [campaign runtime notes](https://github.com/BLANKETusers/InferRSI/tree/9976bb35c659a34f2e5a1215a886b2b57674e7ac/evidence/hunyuan-image3-ar-a2/lossless). Obtain four devices through the local scheduler. Set `PYTHONPATH` to the selected checkout. Run each arm in a fresh process in the documented order.

```bash
export HCCL_DETERMINISTIC=strict LCCL_DETERMINISTIC=1 VLLM_BATCH_INVARIANT=1
export HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_TARGET_DEVICE=npu
DEPLOY=reproduce/ar-tp4.yaml
python reproduce/stage_fixed_with_text.py --model "$MODEL" --deploy "$DEPLOY" --out trial.json
```
