# Full-horizon streaming evidence

The historical Baseline versus Improved Model comparison combines checkpoint, schedule, and delivery changes. Its reported 26.27% P95 reduction and 24.44% executed-throughput increase are historical combined-system results, not per-component effects. Its exact tested Git revision remains unconfirmed and both historical controllers exited 2 after summaries were saved. Do not substitute the current PR head as that historical tested revision.

The supplementary `benchmark_results/closed_loop_ablation.json` compares **Improved Model synchronous** and **Improved Model streaming** at commit `2d0c9acdbe26ce16f88612fa0a94011bac7fd621`, with identical weights/HAS/seed, H16, ten Euler steps and no early stopping. Across four suites and one initial state for each of 40 tasks, each arm succeeded in 39/40 episodes and executed 6081 actions. The controller exited 0. Window P95 decreased from 1653.92 to 1257.55 ms (23.97%); effective executed throughput increased from 5.517780 to 6.373638 actions/s (15.51%). The JSON preserves counts, mean/std, per-suite results, exact runtime versions and dependency limitations.

These execution-window metrics exclude simulation rendering, which synthesizes camera observations. Physical deployments obtain sensor observations without that simulator rendering step. This exclusion does not assume zero sensor acquisition, transfer or preprocessing cost and is not a physical-robot benchmark. Executed throughput additionally excludes dummy stabilization intervals using interval unions.

The fixed-input diagnostic in `benchmark_results/delivery_ablation.json` checks indexed partial/final and synchronous/streaming numerical agreement. Mean request TTFA was 720.47 vs 208.14 ms, while complete request time was 720.47 vs 905.62 ms. Earlier delivery and complete-request overhead must both be reported.

## Reproduction configuration

Prepare the server environment in [CURRENT_RUNTIME.md](CURRENT_RUNTIME.md) and install the client package in its independent client environment. Start the Improved Model service with its HAS schedule, strict FP32, TORCH_SDPA, seed 0, no early stop, H16 and ten steps. Keep the same model server and device for both delivery modes.

For each of `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, run all task IDs 0–9 with one initial state per task. Use `run_client.sh` against that HAS service for synchronous delivery and `run_client_stream.sh` for streaming. Both use `--num_envs 1 --seed 0 --action_horizon 16 --exclude_dummy_time --timing_warmup_requests 0`; explicitly set `--task_suite`, `--task_ids 0,1,2,3,4,5,6,7,8,9`, `--num_trials_per_task 1`, the same policy URL and separate output directories. The clients perform two synthetic warm-up requests per suite/mode and ten dummy steps per episode. Alternate mode order between suites.

Pool complete, non-warmup `latency.e2e_no_render.windows` across suites before computing the linear P95; do not average per-suite percentiles. For effective throughput divide total executed actions by the sum of `throughput.render_excluded.evaluation_no_render_no_dummy.elapsed_no_render_no_dummy_s`, not the mean of per-suite rates.

The tested checkpoint's public immutable identifier/hash remains to be provided; the source/runtime manifests alone are not checkpoint provenance. The recorded run supplied a legacy LIBERO runtime externally because the tested archive lacked it. These summaries do not certify clean-checkout packaging, independent run-to-run stability, or statistical quality equivalence. The historical K=4/K=8 early-stop regressions remain separately documented in [EARLY_STOP.md](EARLY_STOP.md). New code fixes require new-head regression and smoke results.
