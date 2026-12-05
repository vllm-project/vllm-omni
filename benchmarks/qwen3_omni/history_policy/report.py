# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generate a reader-facing report from immutable experiment attempts."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from benchmarks.qwen3_omni.history_policy.analysis import read_jsonl
from benchmarks.qwen3_omni.history_policy.data import write_json

LABELS = {"current_visual": "当前画面理解", "visual_memory": "视觉历史记忆", "conversation_memory": "跨轮会话记忆"}


def load(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def number(value, digits=3):
    return "未取得" if value is None else f"{value:.{digits}f}"


def table(lines: list[str], headers: list[str], rows: list[list]):
    lines += ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def needs_extension(output: Path, label="formal") -> bool:
    """Report missing/uncertain precision evidence; never marks a pass.

    The bounded evaluation plan does not expand its eight/64-video cohorts.
    generate() still fails quality when confidence evidence is insufficient.
    """
    quality = load(output / f"{label}-pooled-quality.json", {})
    return any(
        value["ratio"] is None or value["ci95"] is None or (value["ci95"][0] < 0.9 <= value["ci95"][1])
        for groups in quality.values()
        for name, value in groups.items()
        if name in LABELS
    )


def resources(directory: Path) -> dict:
    cohort = load(directory / "cohort.json", {})
    sessions = cohort.get("sessions", [])
    if not sessions:
        return {}
    if cohort.get("parts"):
        children = [resources(Path(part)) for part in cohort["parts"]]
        return {
            "samples": sum(c.get("samples", 0) for c in children),
            **{
                key: max((c[key] for c in children if c.get(key) is not None), default=None)
                for key in ("peak_rss_sum_gib", "peak_allocated_gpu_mib")
            },
        }
    start, end = min(s["started"] for s in sessions), max(s["ended"] for s in sessions)
    samples = [r for r in read_jsonl(directory / "resources.jsonl") if start <= r["mono"] <= end]
    return {
        "samples": len(samples),
        "peak_rss_sum_gib": max((r["rss_sum_bytes"] / 1024**3 for r in samples), default=None),
        "peak_allocated_gpu_mib": max(
            (sum(float(g.split(",")[-2]) for g in r["gpus"]) for r in samples if not r["query_exit"]), default=None
        ),
    }


def generate(output: Path) -> dict:
    environment = load(output / "environment.json", {})
    chosen = load(output / "chosen-parameters.json")
    plan = load(output / "evaluation-plan.json")
    repeat_count = plan["final_repeats"] if plan else 3
    expected_runs = 2 * repeat_count
    complete_runs = 1 if plan else 2
    legacy = load(output / "legacy-summary-audit.json", {})
    legacy_ok = bool(chosen) and legacy.get("by_hard_limit", {}).get(str(chosen["options"]["summary_tokens"]), {}).get(
        "passed", False
    )
    if chosen and chosen["options"].get("summary_target_tokens") is not None:
        legacy_ok &= legacy.get("summary_target_tokens") == chosen["options"]["summary_target_tokens"]
    label = "formal128" if (output / "formal128-results.json").exists() else "formal"
    formal = load(output / f"{label}-results.json", [])
    pooled = load(output / f"{label}-pooled-quality.json", {})
    live = load(output / "realtime-results.json", [])
    complete = load(output / "complete-replay-results.json", [])
    complete_ok = bool(chosen) and any(
        run["options"] == chosen["options"]
        and len(run["runs"]) == complete_runs
        and all(r["passed"] for r in run["runs"])
        for run in complete
    )
    quality_rows, performance_rows = [], []
    inventory_ok = len(formal) == expected_runs and (
        not plan
        or all(run.get("cohort_videos") == plan["formal_video_counts"].get(str(run["concurrency"])) for run in formal)
    )
    quality_ok, performance_ok = bool(pooled), inventory_ok
    for concurrency in (1, 8):
        for name in LABELS:
            value = pooled.get(str(concurrency), {}).get(name, {})
            interval = value.get("ci95")
            passed = interval is not None and interval[0] >= 0.9
            quality_ok &= passed
            quality_rows.append(
                [
                    concurrency,
                    LABELS[name],
                    value.get("questions", 0),
                    value.get("videos", 0),
                    number(value.get("baseline_accuracy")),
                    number(value.get("candidate_accuracy")),
                    number(value.get("ratio")),
                    " / ".join(number(v) for v in interval) if interval else "未取得",
                ]
            )
        repeats = [value for value in formal if value["concurrency"] == concurrency]
        if len(repeats) != repeat_count:
            performance_ok = False
            continue
        for metric in repeats[0]["performance"]:
            before = [value["performance"][metric]["baseline"] for value in repeats]
            after = [value["performance"][metric]["candidate"] for value in repeats]
            if any(value is None for value in before + after):
                performance_ok = False
                performance_rows.append([concurrency, metric, "缺失", "缺失", "未取得"])
                continue
            baseline, candidate = statistics.mean(before), statistics.mean(after)
            if metric == "qps":
                ratio = baseline / candidate if candidate else None
            else:
                ratio = candidate / baseline if baseline else None
            performance_ok &= ratio is not None and ratio < 1
            performance_rows.append(
                [
                    concurrency,
                    metric,
                    f"{number(baseline)} ± {number(statistics.stdev(before))}"
                    if repeat_count > 1
                    else number(baseline),
                    f"{number(candidate)} ± {number(statistics.stdev(after))}"
                    if repeat_count > 1
                    else number(candidate),
                    number(ratio),
                ]
            )
    reliable = inventory_ok and all(value["gates"]["reliability"] for value in formal)
    sessions = [session for run in live for session in run["cohort"]["sessions"]]
    live_ok = (
        len(live) == expected_runs
        and len(sessions) == 9 * repeat_count
        and all(
            session["status"] == "completed"
            and session["frames"] == 600
            and session["horizon_s"] == 600
            and session.get("accepted_frames") == 600
            and session.get("max_frame_lateness_ms", float("inf")) <= 1000
            and session.get("max_frame_ack_lateness_ms", float("inf")) <= 1000
            for session in sessions
        )
    )
    live_reliable = len(live) == expected_runs and all(run["comparison"]["gates"]["reliability"] for run in live)
    tail_reported = len(live) == expected_runs and all(
        run["comparison"].get("late_half", {}).get("questions", 0) > 0 for run in live
    )
    result = {
        "formal_inventory": label,
        "evaluation_plan": plan,
        "gates": {
            "legacy_failure_regression": legacy_ok,
            "complete_horizon_replay": complete_ok,
            "quality": quality_ok,
            "final_cohort_sizes": inventory_ok,
            "performance": performance_ok,
            "reliability": reliable,
            "ten_minute_sessions": live_ok,
            "live_reliability": live_reliable,
            "late_half_scoring": tail_reported,
        },
        "passed": bool(
            legacy_ok
            and complete_ok
            and quality_ok
            and performance_ok
            and reliable
            and live_ok
            and live_reliable
            and tail_reported
        ),
        "post_window_quality_threshold": None,
        "statistical_scope": (
            "Paired resampling of verified nonoverlapping content groups; original-upload independence is unverified"
        ),
        "needs_more_precision_evidence": needs_extension(output, label),
        "automatic_extension": bool(plan and plan.get("automatic_extension")),
    }
    write_json(output / "acceptance.json", result)
    lines = [
        "# Qwen3-Omni 历史策略实验报告",
        "",
        "实验比较完整原始历史与异步增量摘要。性能和相对精度仅在完整历史可执行的共同前缀上判定；"
        "增量策略超窗后单独统计准确率与可用性。固定时钟会话的题数/600秒不用于证明吞吐提升。",
        "",
        *(
            [
                f"本轮只在8并发下调参；最终单并发固定8条视频、8并发固定64条视频，每策略各测{repeat_count}遍。"
                "不自动扩充数据；置信区间不足时报告证据不足。",
                "",
            ]
            if plan
            else []
        ),
        "## 验收状态",
        "",
    ]
    table(
        lines,
        ["目标", "结果"],
        [[name, "通过" if value else "未达到或尚未完成"] for name, value in result["gates"].items()],
    )
    lines += [
        "## 环境和配置",
        "",
        "```json",
        json.dumps(environment, ensure_ascii=False, indent=2),
        "```",
        "",
        "调优参数：",
        "",
        "```json",
        json.dumps(chosen, ensure_ascii=False, indent=2),
        "```",
        "",
        "每次运行的 `source.json`、`deploy.yaml`、`launch.json` 与 `client-settings.json` "
        "记录实际源码、配置和输入校验值。"
        "显示为 L20X 的硬件按服务器所有者确认记录为 H200；这些绝对延迟不与历史双卡或 H100 结果合并。",
        "",
        "## 可比前缀精度",
        "",
        "缺失答案仍计入分母。置信区间以视频内容组为配对重采样单位，同一视频的所有重复一起保留。"
        "相对准确率的95%区间下界达到0.90才标为通过；完整历史基准正确数为零时不计算比率。",
        "发布方未提供原始上传ID；内容核对排除了至少60秒的可见重叠，"
        "仍无法排除来自同一原上传的不重叠片段。置信区间受这一来源独立性限制。",
        "",
    ]
    table(
        lines, ["并发", "任务", "题次", "内容组", "完整历史准确率", "增量准确率", "相对准确率", "95%区间"], quality_rows
    )
    lines += [
        "## 可比前缀性能",
        "",
        "延迟单位为毫秒，处理吞吐单位为完整问答/活跃处理秒。"
        + (f"表中为{repeat_count}次配对重复的均值±标准差；" if repeat_count > 1 else "表中为单次实测值；")
        + "延迟比率为增量/基线，吞吐比率为基线/增量，均小于1表示改善。",
        "",
    ]
    table(lines, ["并发", "指标", "完整历史", "增量", "性能比率"], performance_rows)
    lines += ["## 旧截断材料回归", "", "该项仅验证原始摘要来源的生成可靠性，不计入流式会话准确率。", ""]
    table(
        lines,
        ["硬上限", "题次", "截断", "全部正常结束"],
        [[limit, v["attempts"], v["truncated"], v["passed"]] for limit, v in legacy.get("by_hard_limit", {}).items()],
    )
    lines += [
        "真实时钟下的处理吞吐以问题提交到回答结束区间的并集计时，计入该范围内失败等待，"
        "排除等待视频播放的空闲时间；它描述固定负载下的答题处理效率，不代表服务器饱和容量。"
        "完整会话墙钟、接入和关闭耗时另存cohort.json；题数除以600秒不用于证明吞吐提升。",
        "",
        "## 完整素材回放",
        "",
        (
            "调参入围候选只在8并发下接收完整600秒素材；不等待摘要。"
            if plan
            else "候选还需在单会话和8并发下接收完整600秒素材；不等待摘要。"
        )
        + "以下回放与较短基线前缀的题数不同，不计算吞吐性能比率。",
        "",
    ]
    table(
        lines,
        ["候选", "并发", "完成题次", "完整回放可靠性", "提示裁掉的未摘要消息"],
        [
            [
                i,
                r.get("concurrency", (1, 8)[j]),
                r["cohort"]["completed_turns"],
                r["passed"],
                r["observation"]["foreground_context_omissions"],
            ]
            for i, attempt in enumerate(complete)
            for j, r in enumerate(attempt["runs"])
        ],
    )
    lines += [
        "## 分阶段延迟",
        "",
        "阶段按视频0–200/200–400/400–600秒及第一次成功写入摘要划分；"
        "缺失阶段不补零。完整共同前缀仍是性能门槛的统计范围。",
        "",
    ]
    table(
        lines,
        ["并发", "重复", "阶段", "题数", "首字P95 完整/增量", "整轮P95 完整/增量"],
        [
            [
                run["concurrency"],
                run["repeat"],
                name,
                segment["questions"],
                " / ".join(number(segment.get("ttft_ms_p95", {}).get(k)) for k in ("baseline", "candidate")),
                " / ".join(number(segment.get("e2e_ms_p95", {}).get(k)) for k in ("baseline", "candidate")),
            ]
            for run in formal
            for name, segment in run.get("segments", {}).items()
        ],
    )
    lines += ["## 后台工作与真实会话", ""]
    table(
        lines,
        ["并发", "重复", "准备/提交/完成/接受/拒绝", "完成摘要输出token", "取消或未完成", "使用记忆的前台prompt"],
        [
            [
                value["concurrency"],
                value["repeat"],
                " / ".join(
                    str(value["observation"][key])
                    for key in ("prepared", "submitted", "completed", "accepted", "rejected")
                ),
                value["observation"]["completed_output_tokens"],
                value["observation"]["cancelled_or_incomplete"],
                value["observation"]["foreground_prompts_using_memory"],
            ]
            for value in formal
        ],
    )
    lines += [
        "## 超窗后的标准答案评分",
        "",
        "以下准确率独立于前缀的相对准确率。计划未规定超窗后的绝对准确率门槛，"
        "因此持续服务通过不能解释为超窗后质量达标。后半段缺失回答继续计错。",
        "",
    ]
    table(
        lines,
        ["并发", "重复", "任务", "超窗题数", "准确率"],
        [
            [run["concurrency"], run["repeat"], LABELS.get(name, name), value["questions"], number(value["accuracy"])]
            for run in live
            for name, value in run["comparison"].get("post_window", {}).items()
        ],
    )
    table(
        lines,
        ["并发", "重复", "后半段题数", "后半段正确数"],
        [
            [
                run["concurrency"],
                run["repeat"],
                run["comparison"].get("late_half", {}).get("questions", 0),
                run["comparison"].get("late_half", {}).get("correct", 0),
            ]
            for run in live
        ],
    )
    lines += ["## 测量区间内存", "", "每次采样对分配的GPU显存求和后取峰值；进程树RSS可能重复计算共享页。", ""]
    table(
        lines,
        ["并发", "重复", "策略", "峰值GPU MiB", "峰值RSS GiB"],
        [
            [
                run["concurrency"],
                run["repeat"],
                mode,
                number(value.get("peak_allocated_gpu_mib")),
                number(value.get("peak_rss_sum_gib")),
            ]
            for run in formal
            for mode in ("full_history", "incremental")
            for value in [resources(output / "runs" / f"{label}-c{run['concurrency']}-r{run['repeat']}-{mode}")]
        ],
    )
    table(
        lines,
        ["并发", "重复", "完成会话", "送入帧数", "会话状态"],
        [
            [
                value["concurrency"],
                value["repeat"],
                len(value["cohort"]["sessions"]),
                " / ".join(str(session["frames"]) for session in value["cohort"]["sessions"]),
                " / ".join(session["status"] for session in value["cohort"]["sessions"]),
            ]
            for value in live
        ],
    )
    lines += [
        "## 证据范围",
        "",
        "后台已完成请求的token与取消次数分开记录；取消时尚未结算的token成本为未知，不按零计算。"
        "所有后台竞争和重试均进入实测墙钟耗时。`resources.jsonl` 保存服务进程树RSS和GPU显存/利用率采样，"
        "RSS求和可能重复计算共享页，不能解释为常量会话内存。",
        "",
        "语音阶段要求本地TTS录音通过无提示的独立ASR核对，录音、完整文字及校验值保存在语音清单中；"
        "这属于本地语音适配，不是官方原生音频基准。播放ACK在收到音频后发送，未模拟真实扬声器播放时长。",
        "",
        "逐题回答、时间、原始错误和会话结束原因保存在各运行的 `results.jsonl`；"
        "正式失败不会被覆盖或替换为重跑成功结果。",
        "",
    ]
    (output / "REPORT.zh.md").write_text("\n".join(lines))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(generate(parser.parse_args().output), ensure_ascii=False))


if __name__ == "__main__":
    main()
