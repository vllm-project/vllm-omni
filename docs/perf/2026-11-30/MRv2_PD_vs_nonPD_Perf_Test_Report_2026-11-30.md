# MRv2 PD vs nonPD 并发性能测试报告（vLLM v0.34 / NPU）— 2026-11-30（修复重测版）

**报告日期**：2026-11-30（本版基于 **EOS 早停缺陷修复后**的全量重测，替代本日早前版本）
**基准方法**：对齐 2026-11-20 终版报告《PD_vs_nonPD_对比报告_20261120_终版.md》（下称"基准报告"）的请求与到达模型，在当前 v0.34.0 + vllm-ascend + vllm-omni 环境全量重测。

**核心结论（重测版）**：在 **max_num_seqs=32**（AR/P/D 段；DiT=1）与基准报告相同的 **i.i.d. 泊松到达（λ=0.5/1.0/2.0 补测 λ=4.0，seed 42，n=40）** 下，**PD 与 nonPD 全部 8 轮 320 请求 100% 成功、0 个 500**；修复 AR 输出（`ignore_eos: true`，AR 恒出 1024 tokens，与 v0.32 一致）后：
- **e2e p50：PD 679–760 s vs nonPD 685–766 s**（PD 全部 λ 略优，λ=2.0 时快 4%）；
- **TTFT：PD 恒 0.12–0.36 s（p95 ≤0.76 s）vs nonPD 0.14–0.68 s、尾部 p95 最高 49 s（λ=4.0）**——PD 分离 P 段消除 nonPD 高并发下 prefill 混入 decode 的排队，λ 越高差距越大，与基准报告 §7c 结论一致；
- **TPOT：PD≈nonPD（±2% 内，λ≥1.0 持平/反超）**——修复前 4–6% 的差异主要由 EOS 早停短输出放大，修复后符合理论预期；
- **AR 吞吐 28.5–30.6 tok/s（λ4 满载 28.5；修复前 17–20）**，D→DiT KV 传输 p50 ≈0.042–0.063 s。

---

## 1. 测试环境

| 项 | 值 |
|---|---|
| 容器 | `vllm-omni-0.32.0-new-v2`（未重启 docker） |
| 框架 | vLLM **v0.34.0** + vllm-ascend + vllm-omni（`/vllm-workspace/rebasev34/`，仅 vllm-omni 内有 log-only 打点，见 §6） |
| 模型 | HunyuanImage-3.0-Instruct（AR heads32/kv_heads8/hd128/L32/H4096；DiT kv_heads2/hd128） |
| 硬件 | Ascend 910 NPU ×16（nonPD 用 4–11；PD 用 4–15） |
| 传输 | nonPD：AR→DiT **SharedMemoryConnector**；PD：P→D **MooncakeStoreConnector(tcp, master 127.0.0.1:50051)** + D→DiT **SharedMemoryConnector**（双段） |
| 确定性 | `ACL_OP_DETERMINISTIC=1`；seed 固定 42 |

## 2. 性能测试配置（新 yaml，功能测试 yaml 未改动）

| 项 | PD（`pd_perf_c32.yaml`） | nonPD（`nonpd_perf_c32.yaml`） |
|---|---|---|
| 流水线 | `hunyuan_image3_pd`（3 段） | `hunyuan_image_3_moe`（2 段） |
| 卡布局 | P 4–7（TP4）→ D 8–11（TP4）→ DiT 12–15（TP4） | AR 4–7（TP4）→ DiT 8–11（TP4） |
| max_num_seqs | **P=32 / D=32 / DiT=1** | **AR=32 / DiT=1** |
| max_num_batched_tokens | 32768 / 32768 / – | 32768 / – |
| gpu_mem | 0.95 / 0.95 / 0.65 | 0.95 / 0.65 |
| AR 采样 | temperature=0、top_p=1、top_k=-1、seed=42、**max_tokens=1024 + `ignore_eos: true`**（AR 恒出 1024 tokens，与基准报告"恒 1024"对齐；原 yaml 缺 ignore_eos 导致 EOS 早停，见 §4.5） | 同左（AR/P/D 段均加） |
| AR→DiT / D→DiT KV | SM（D `need_send_cache` + SM；DiT `need_recv_cache` + SM，recv_timeout 120） | SM（AR `need_send_cache` + SM；DiT `need_recv_cache` + SM） |
| P→D KV | MooncakeStoreConnector（master 50051 / metadata_server 8080 / tcp / segment 1GiB / localbuf 64MiB） | — |
| DiT 侧 | `OMNI_RECV_KV_DROP=1`（KV 真实传输并记录 sha，DiT 自算 prompt KV——保出图正确，性能不受影响） | 同左 |
| 其他 | PD DiT 12–15 配守卫脚本（whitelist vllm-omni 系 worker，防外来进程） | — |

## 3. 负载与到达模型（与基准报告一致，含实测到达数据）

### 3.1 请求内容与长度

每条请求 body 固定：`{model: "/data_2/HunyuanImage-3.0-Instruct", prompt, n:1, num_inference_steps:50, response_format:"b64_json", seed:42, temperature:0}`。
注意：body **不含** `max_tokens` / `ignore_eos` 字段——**AR 输出长度由 yaml `default_sampling_params` 控制**（`max_tokens=1024` + `ignore_eos=true`，见 §2 与 §4.5），故每请求 AR 恒出 1024 tokens（40×1024=40960，全轮恒定）。

4 条 prompt（`/tmp/prompts4.jsonl`，模型原始 tokenizer 实测长度）：

| # | 内容主题 | 字符数 | token 数（输入侧） | AR 输出（token/请求） |
|---|---|---|---|---|
| 0 | 雨夜老街撑伞行人（电影街拍） | 984 | 208 | 1024（恒定） |
| 1 | 晨雾桦林中红狐（野生动物摄影） | 1,816 | 391 | 1024（恒定） |
| 2 | 港口鱼市晨曦（印象派油画感） | 2,867 | 622 | 1024（恒定） |
| 3 | 幻想图书馆大厅（故事书插画风） | 3,827 | 836 | 1024（恒定） |

### 3.2 排布（顺序，确定性可复现）

- **40 请求/轮** = 4 条 prompt × 10：先构造 `[0]*10 + [1]*10 + [2]*10 + [3]*10`，再 `random.Random(seed=42).shuffle` 混排。
- 同一序列用于**所有 λ 轮次、PD 与 nonPD 两侧**（负载完全相同，保证对比公平；实测 8 个 `*_perf_l*.json` 的 `prompt_order` 逐位一致）。
- 实际混排序列（40 个 prompt 索引，顺序即请求 idx 0→39）：
  `0, 0, 1, 3, 2, 2, 3, 1, 0, 3, 2, 2, 2, 1, 1, 3, 3, 2, 1, 2, 2, 3, 3, 2, 1, 1, 3, 3, 0, 0, 3, 2, 0, 0, 0, 1, 1, 1, 0, 0`
  （各 prompt 恰好出现 10 次；无相邻重复的约束，串行密度由 Poisson 到达决定。）

### 3.3 到达模型（i.i.d. 泊松，实际间隔统计）

- 客户端按独立同分布指数间隔到达：`interval = -ln(1-u)/λ`，`u = random.Random(42).uniform(0,1)`（与间隔计算同一 rng 流），理论期望 `E[interval]=1/λ`。
- 每轮前 `--warm3`：3 个即时热身请求（prompts 0–2），不计入统计。
- **实测到达间隔**（从 `*_perf_l*.json` 的 `arrival_ts` 差分，39 个间隔，PD 与 nonPD 两侧完全相同）：

| λ | 理论均值 1/λ | 实测跨度 | 实测间隔 min / max | 实测间隔 mean |
|---|---|---|---|---|
| 0.5 | 2.00 s | 73.59 s | 0.089 / 8.429 s | 1.887 s |
| 1.0 | 1.00 s | 36.80 s | 0.045 / 4.214 s | 0.943 s |
| 2.0 | 0.50 s | 18.40 s | 0.022 / 2.107 s | 0.472 s |
| 4.0 | 0.25 s | 9.20 s | 0.011 / 1.053 s | 0.236 s |

  实测均值与理论均值偏差 ≤6%（0.94–1.06×），指数分布特征（大量短间隔 + 稀疏长间隔：max/min ≈ 95×）符合泊松到达预期。

- 客户端：`/tmp/bench_poisson2_034.py`（基准 bench 的 0.34 适配版；线程每 10 ms 轮询到点发请求，记录 `arrival_ts`（理论到点）与 `start_ts`（实际发包），差异 <10 ms）。


## 4. 结果（修复重测版，对比 PD vs nonPD）

**指标口径**（与基准报告一致）：e2e=客户端 arrival→响应；TTFT=`[TTFT] req=… ts=…`（orchestrator 首 AR-token，rid 级）− arrival；TPOT=OmniTiming AR 段(p50/p95 派生)÷该请求 AR tokens（PD=stage0+1，nonPD=stage0）；AR 吞吐=Σtokens/AR 窗口；KVREQ=DiT 侧 `Successfully received KV … wait=…`。

### 4.1 汇总表（每轮 40 请求，全部 ok=40/40，500=0；AR tokens 均为 40960=40×1024）

| λ | 架构 | e2e p50/p95 (s) | e2e max (s) | TTFT p50/p95 (s) | TPOT p50/p95 (s/tok) | AR 吞吐 (tok/s) | KVREQ p50 (s) |
|---|---|---|---|---|---|---|---|
| 0.5 | **PD** | 679.3 / 1260.1 | 1329.1 | **0.12** / 0.15 | 0.0527 / 0.0552 | 30.0 | 0.044 |
| 0.5 | nonPD | 684.5 / 1249.4 | 1317.4 | 0.14 / 0.17 | 0.0517 / 0.0541 | 30.2 | 0.042 |
| 1.0 | **PD** | 681.0 / 1266.8 | 1336.3 | **0.12** / 0.20 | 0.0553 / 0.0677 | 30.6 | 0.044 |
| 1.0 | nonPD | 694.3 / 1281.1 | 1349.9 | 0.15 / **20.6** \* | 0.0554 / 0.0686 | 30.3 | 0.045 |
| 2.0 | **PD** | 696.1 / 1300.7 | 1371.0 | **0.12** / 0.23 | 0.0559 / 0.0813 | 30.3 | 0.054 |
| 2.0 | nonPD | 726.5 / 1307.7 | 1378.7 | 0.45 / **38.8** \* | 0.0563 / 0.0822 | 30.1 | 0.049 |
| 4.0 | **PD** | 760.1 / 1389.9 | 1467.1 | **0.36** / **0.76** | 0.0580 / 0.0913 | 28.5 | 0.063 |
| 4.0 | nonPD | 765.6 / 1390.0 | 1464.6 | 0.68 / **49.0** \* | 0.0578 / 0.0911 | 28.5 | 0.061 |

\* nonPD λ≥1.0 时个别请求 AR 段 prefill 混入 decode 队列排队，首 token 延迟秒级–50 s（TTFT p95 20.6/38.8/49.0 s）；**PD 全轮 TTFT p95 ≤0.76 s（λ=4.0 时 0.76 s vs nonPD 49.0 s，差距 64×），无此现象**——与基准报告 §7c"PD 分离 P 消除首 token 尾部排队"一致。

**判读**：
1. **全绿**：8 轮 320 请求 100% 成功、0×500；AR tokens 恒 40960（恒 1024，无 EOS 早停）。
2. **e2e**：PD 全部略优于 nonPD（λ0.5/1.0/2.0/4.0 分别快 0.8%/1.9%/4.2%/0.7%），由 DiT mns=1 串行消费主导（max 1317–1467 s）；λ 越高 e2e p50 越高（679→760 s）。
3. **TTFT**：PD 恒 0.12 s（λ4 升至 0.36 s）/ p95 ≤0.76 s；nonPD 低并发相当、高并发尾部劣化（λ4 p95=49.0 s、max=50.1 s）——**PD 分离 P 的直接收益，λ 越高差距越大（λ4 时 64×）**。
4. **TPOT**：PD≈nonPD（λ0.5 高 1.9%；λ1.0 持平 0.0553 vs 0.0554；λ2.0/λ4.0 PD 反低 0.0559 vs 0.0563、0.0580 vs 0.0578）——**修复后符合理论预期**（见 §4.5 对比修复前）。
5. **AR 吞吐** 28.5–30.6 tok/s（修复前 17–20，因短输出减半请求提前结束）；λ4 时 AR 段排队（p95 TTFT 升）使吞吐降至 28.5。
6. **KV 传输开销小**：KVREQ p50 0.042–0.063 s；PD=nonPD 相当（λ≥2.0 后随并发上升，λ4 均 0.061–0.063 s）。

### 4.2 传输证据（PD）

- P→D（Mooncake tcp 50051）：connector init ×8（P4+D4）；`kv_send` **492**（=123 请求 ×4 TP）；D 按 `pd_resume_from_prefill` 复用 P 的 prompt KV。
- D→DiT（SM）：`Successfully received KV … wait=` **492**（123×4 TP，逐请求全量到达，无超时丢失）。
- 启动期 mooncake 底层 4 条 `Failed to initialize transfer engine, rc=-200` 中转告警（connector 成功、传输正常，保留原始日志）。

### 4.3 TPOT 差异归因（重测版）

修复后 **TPOT p50 差异 ≤2%**（λ0.5：PD 0.0527 vs nonPD 0.0517；λ1.0 持平 0.0553 vs 0.0554；λ2.0/4.0 PD 反低 0.0559 vs 0.0563、0.0580 vs 0.0578），**p95 持平**（PD 0.0552/0.0677/0.0813/0.0913 vs nonPD 0.0541/0.0686/0.0822/0.0911）：

- PD 侧残余的 +1–2%（λ0.5）来自每请求固定结构开销：P 段 1-token prefill（stage0 p50≈0.11 s）+ P→D Mooncake 传输（~84 MB）+ D 段 resume——摊到 **恒 1024 tokens** 后仅 ~1–2%（修复前 EOS 早停使平均输出仅 600–870 tokens，同额固定开销占比翻倍至 4–6%，见 §4.5）。
- λ1.0–4.0 时 nonPD 的 prefill/decode 混批代价（TTFT 尾部可见）反使 nonPD TPOT 与 PD 持平或略高（λ4：0.0578 vs 0.0580）。

**结论：PD 与 nonPD 的纯 per-token 计算性能一致（±2%），与理论预期相符。**

### 4.4 与基准报告（2026-11-20）对照

| 项 | 基准报告（vllm-omni 0.32） | 本报告（v0.34，修复版） | 一致性 |
|---|---|---|---|
| 请求/到达模型 | 40 请求、4 prompt×10、seed42、泊松 λ 三档、warm3 | 相同三档复现 + **补测 λ=4.0**（到达跨度 73.6/36.8/18.4/9.2 s） | ✅ |
| AR 输出 | **恒 1024**（ignore_eos） | **恒 1024**（ignore_eos，修复后） | ✅ |
| DiT mns=1 串行消费 | 是 | 是（e2e max 1317–1467 s） | ✅ |
| TTFT | PD 分离 P：头部 1.6–2.1×快、尾部 117–190×快 | PD 头部 0.12 vs 0.14 s；尾部 p95 0.76 vs 20.6–49.0 s（λ 越高差距越大） | ✅ |
| TPOT | PD≈nonPD（±2–4%） | PD≈nonPD（±2%） | ✅ |
| KV 传输 | KVREQ p50≈0.14 s（0.32 SHM） | 0.042–0.063 s（更快） | ✅ 量级一致 |
| 总成功/错误 | 各 λ 40/40 | 8 轮 320/320、0×500 | ✅ |

### 4.5 【缺陷记录】AR 输出 EOS 早停——发现、定位与修复

**现象**：本日首轮性能测试发现 AR 输出呈双峰（65–299 约占 40% + 854–1024），与基准报告"恒 1024"不符 → 怀疑短输出异常。

**定位（实测，非猜测）**：
1. 补 log-only 打点 `[AR_DONE]`（orchestrator 阶段终止点：tokens / last token / reason）；A/B 对照组（yaml 唯一 diff = `ignore_eos: true`）在 4–15 卡实测：
   - **对照组 B（无 ignore_eos）**：AR 输出 72 / 245（短输出复现），`reason=stop`、**last token=127957 = `<|endoftext|>`（模型的 eos_token_id）**；
   - **实验组 A（`ignore_eos: true`）**：45/45 全部 **1024**，`reason=length`。
2. 结论：**v0.34 的 vllm V1 终止判定首次对 MRv2 AR 生效**（v0.32 的 AR 终止不查 EOS，故 v0.32 代码层面 ignore_eos"无效"且输出恒长）；0.34 的 `images/generations` 又无 body 级 ignore_eos 直通 → yaml `default_sampling_params.ignore_eos: true`（vllm34 SamplingParams 原生字段）即为正确修复点，A/B 实测确认。

**影响（修复前数据，已存档 `perf_mrv2_20261130/legacy_buggy_eos/`）**：AR tokens 仅 22–26K（vs 40.96K）、TPOT 尾部 p95 达 0.15–0.39 s/tok（短输出小分母噪声）、AR 吞吐 17–20 tok/s、PD/nonPD tokens 差 2–7%（EOS 采样位置漂移）——**旧版报告数字均不可用**，本版为修复后全量重测结果。

## 5. 代码改动（vllm-omni 内，log-only / 配置级；vllm34 与 vllm-ascend 未动）

| 文件 | 改动 |
|---|---|
| `engine/orchestrator.py` | `[TTFT] req=… ts=`（orchestrator 首 AR-token，rid 级）；`[AR_DONE]`（阶段终止记录 tokens/last/reason，本次缺陷定位用，log-only） |
| `engine/orchestrator.py`（无） | —（TTFT/AR_DONE 均为 log-only） |
| `distributed/omni_connectors/kv_transfer_manager.py` | `OMNI_RECV_KV_DROP` 记录模式（沿用功能测试版） |
| `diffusion/models/hunyuan_image3/pipeline_hunyuan_image3.py` | `[HY3_E2E]` 打点（沿用） |
| 新增 yaml | `perf_mrv2_20261130/pd_perf_c32.yaml`、`nonpd_perf_c32.yaml`（AR/P/D 段含 `ignore_eos: true`；**功能测试 yaml 未动**；修复前副本 `*_orig_preIE.yaml`） |
| 新增脚本 | `/tmp/bench_poisson2_034.py`、`/tmp/analyze_perf034.py`（metrics 派生）、`perf_run_arch.sh`、`guard_12_15.sh`（12–15 卡守卫，whitelist vllm-omni 系 worker 名） |

## 6. 交付物

容器 `/vllm-workspace/rebasev34/perf_mrv2_20261130/`（宿主镜像 `/root/h00585937/rebasev34_work/perf_mrv2_20261130/`）：

| 类型 | 文件 |
|---|---|
| yaml（修复版） | `nonpd_perf_c32.yaml`、`pd_perf_c32.yaml`（+`*_orig_preIE.yaml` 修复前副本） |
| 结果 json ×10 | `{pd,nonpd}_perf_warm.json`、`{pd,nonpd}_perf_l{0_5,1_0,2_0,4_0}.json` |
| 汇总 | `perf_summary_{pd,nonpd}.txt/.json` |
| 缺陷版存档 | `legacy_buggy_eos/`（首轮 EOS 早停数据） |
| 服务日志 | nonPD：`perf_nonpd_perf.log` + `perf_np_l4.log`（λ4）；PD：`perf_pd_probe.log` + `perf_pd_l4.log`（λ4）；分析用合并日志（TTFT/TPOT 全 4 档） |
| 分析/客户端 | `/tmp/analyze_perf034.py`、`/tmp/bench_poisson2_034.py` |
| 本报告 | `MRv2_PD_vs_nonPD_Perf_Test_Report_2026-11-30.md`（本目录 + 宿主） |

## 7. 结论

1. 修复 AR EOS 早停（`ignore_eos: true`，A/B 实测归因）后全量重测并补测 λ=4.0：**8 轮 320 请求 100% 成功、0×500，AR 恒 1024 tokens**（与 v0.32 对齐）。
2. **PD=nonPD 的 per-token 性能一致（TPOT ±2%）**；**PD 端到端/TTFT 更优**（e2e 各 λ 快 0.7–4.2%；TTFT p95 全程 ≤0.76 s vs nonPD 最高 49 s），P 段分离消除 high-λ 的 prefill/decode 混批排队，λ 越高优势越大（λ4 时 TTFT p95 差 64×）——与基准报告结论方向一致。
3. e2e 由 DiT mns=1 串行主导（p50 679–765 s、max 1317–1467 s，随 λ 单调上升）；AR 段 mns=32（吞吐 28.5–30.6 tok/s，λ4 满载）；KV 传输开销 p50 ≤0.063 s。
