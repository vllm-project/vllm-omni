# HunyuanImage-3.0 offline text AR throughput on four Ascend A2 devices

Report date 2026-12-11. The primary metric is generated tokens/s for the complete warmed offline AR stage. The measured window includes fixed admission, prefill and decode for eight prompts of 1,238–1,243 input tokens, each with 32 greedy output tokens. Each arm starts a fresh engine, warms up twice, measures three batches and generates a ninth, held-out prompt separately. Pair order is A/B, B/A, A/B. All arms run on a single four-device reservation in BF16 TP4 with 2,048 scheduled tokens and prefix caching disabled.

The two [A/A references](reference) run stock `dda822f4a7e1839b34abc09a2cbb4dbee07ee7eb`. [Inputs and exact prompt IDs](inputs.json), [returned text and token IDs](outputs), [raw timing and per-step token IDs](trials), [effective engine settings](runtime), and [package versions](environment.json) are retained. The clock stops on synchronous completion of each group of eight. Each reading below is the median of three batches, and each aggregate gain is the ratio of the two arm medians. The quality comparison includes warmups.

## Opt-in ACL graph against explicit eager on the same candidate

Baseline `56420bc00293705e8fbdc9a7151fb256801e6aaa`. Candidate `56420bc00293705e8fbdc9a7151fb256801e6aaa`.

| Pair | Baseline tokens/s | Candidate tokens/s | Paired change |
|---|---:|---:|---:|
| 1 | 40.25 | 110.48 | +174.51% |
| 2 | 39.42 | 65.79 | +66.92% |
| 3 | 39.32 | 79.49 | +102.18% |

Median 39.42 → 79.49 tokens/s (+101.67%). Baseline peak-to-peak spread 2.36%. All pairs positive: True. All 30 full eight-prompt batches and six held-out outputs match the independent A/A token IDs: True.

The frozen acceptance gate requires exact tokens, three positive paired changes and a ratio-of-medians gain over 1% that exceeds baseline peak-to-peak spread. This comparison **passed** that gate.

An additional original-base reference at `119044e4754673a77f6ea440a6a66027e27298f3` used eager execution with the same request limits and recorded 39.60 tokens/s. The paired comparison uses the opt-in deploy at one SHA for both arms. Graph compilation and capture happen during startup, outside the warm metric. The baseline passes explicit `enforce_eager=True`, which disables both vLLM compilation and graph execution. The measured difference is the effect of the complete opt-in profile; it does not isolate time saved by replay alone.

The deployment is opt-in for text-only Hunyuan AR on four Ascend A2 devices. Distinct image-input, TP8, alternate accelerator, and online load scenarios were not measured. A user can pass `enforce_eager=True` to run the same profile eagerly. Default Hunyuan deploy configurations are unchanged.

## Reproduce

Check out the baseline and candidate named above, install the pinned runtime and Ascend batch-invariant operator package, and configure its OPP libraries using the [campaign runtime notes](https://github.com/BLANKETusers/InferRSI/tree/9976bb35c659a34f2e5a1215a886b2b57674e7ac/evidence/hunyuan-image3-ar-a2/lossless). Obtain four devices through the local scheduler. Set `PYTHONPATH` to the selected checkout. Run each arm in a fresh process in the documented order.

```bash
export HCCL_DETERMINISTIC=strict LCCL_DETERMINISTIC=1 VLLM_BATCH_INVARIANT=1
export HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_TARGET_DEVICE=npu
DEPLOY=$CHECKOUT/vllm_omni/deploy/hunyuan_image3_ar_a2_graph.yaml
export AR_REVIEW_FORCE_EAGER=1  # Baseline. Unset this variable for the graph arm.
python reproduce/stage_fixed_with_text.py --model "$MODEL" --deploy "$DEPLOY" --out trial.json
```
