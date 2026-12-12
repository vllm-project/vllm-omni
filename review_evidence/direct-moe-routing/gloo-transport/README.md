# Two-rank CPU/Gloo routing transport check

The test runs both baseline and submitted model revisions through the actual `HunyuanImage3SparseMoeBlock.forward`, `MoERunner._maybe_dispatch`, and `CustomRoutingRouter._compute_routing`. A deterministic FP32 gate supplies the same logits to each revision; the fused expert computation is excluded. For PCP, the harness calls the upstream CPU communicator's all-gather. For the naive EP path it calls the upstream AG/RS manager's `dispatch_router_logits` and adapts variable-length tensor gathers to CPU/Gloo by padding, gathering and trimming on two actual processes. The group selectors and configured row counts are controlled in the harness.

The 12 cases per rank cross top-1/top-8 and FP32/BF16 activations with equal-row PCP (4+4), equal-row EP (4+4), and uneven-row EP (3+5). Both ranks compare the returned expert IDs (int32) and combine weights (FP32 after the activation-dtype cast) against a reference calculated from both ranks' original rows. The raw digests also match baseline to candidate in all cells. The CPU collective validates rank ordering, row alignment and returned values; the check does not measure production communication latency on EP/HCCL or NCCL.

The checkpoint uses 64 experts and top-8. The gathered routing tensor for eight input rows contains 512 bytes in the baseline (eight IDs and eight weights per token) and 2,048 bytes in the candidate (64 logits per token). Other inputs to the collective are separate. This factor describes routing-tensor size only.

Use the `base.sha` and `candidate.sha` checkouts with vLLM 0.34.0. Run each in a separate two-process CPU/Gloo invocation using the same installed dependencies as the four-card trial. Set `PYTHONPATH` to the selected checkout.

```bash
export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 gloo_router.py base .
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 gloo_router.py candidate .
```
