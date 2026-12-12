# Hunyuan expert LoRA at the new public head

PR 10920 head `8e8657aa7267fd9cf203a2f8c6165e8892a60cde` and merge base `da386ddd4ff305a6338dbe070acd82c567bf4268` were checked independently. Both native-config tables in checks were produced by the real vLLM 0.35.0 constructor. The default BF16, online FP8 and online MXFP4 Marlin cases now omit LoRAConfig. Explicit opt-in and a startup PEFT adapter both construct it. Dense and distill cases omit it. These config observations cover the requested profile and do not by themselves identify a GPU kernel family.

The 48 focused CPU tests passed. Across all three changed unit-test modules, 855 passed and two skipped. Three Hunyuan QKV tests required CUDA and failed identically on the upstream worktree when CUDA was hidden. Their names and tracebacks are in the JUnit and console records. All applicable changed-file pre-commit hooks passed. See [checks](checks).

## Real-device checks

Four independent HunyuanImage-3.0-Instruct BF16 services ran on the same four L20X devices, using checkpoint revision `2ec2c78bee7d4b94157341fba86c4c2c7b1858b2`. All four arms succeeded. Each used seed 42, two denoising steps, 512 × 512 and guidance 1. The three GPU QKV tests passed. [Service images and device results](cuda).

The official rank-8 seed-8182 PEFT fixture gave identical adapter file hashes in both upstream controls and candidate opt-in (74ec2fa13bdc64b56f69c588fb6c9fd8bd73e0f570a900beff20e8155a00760a). On the candidate, enabling it changed the base image by mean absolute RGB channel difference 2.45138/255 (maximum 11). Removal and zero scale reproduced the initial base pixels exactly. Reactivation reproduced the adapted image exactly. The default candidate rejected the expert request with the startup opt-in instruction and then produced the same base pixels again.

| Pair across independent service starts | Base RGB MAE / max | Adapted RGB MAE / max |
|---|---:|---:|
| Upstream vs candidate opt-in | 0.55468 / 4 | 0.71387 / 4 |
| Upstream vs independent upstream repeat | 0.43855 / 4 | 0.54204 / 4 |

Cross-process RGB differences were measured on one prompt and seed. The upstream self-control quantifies the observed variation on this machine. The older GB200 NVFP4/FP8 results have their original SHA and do not count as new-head quantized execution.
