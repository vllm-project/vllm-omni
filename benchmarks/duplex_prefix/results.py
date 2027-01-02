# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fail closed on trace gaps, zero hits, mismatched tools or incorrect clicks."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from . import POLICY
from .replay import CASES, first_correct


def stats(values):
    if not values:
        return {"n": 0, "p50": None, "p95": None}
    return {
        "n": len(values),
        "p50": round(median(values), 3),
        "p95": round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 3) if len(values) >= 20 else None,
    }


def same_input(a, b):
    return all(a[k] == b[k] for k in ("stimulus", "screen_seed", "target")) and all(
        a["trace"].get(k) == b["trace"].get(k) for k in ("digest", "audio", "audio_tokens", "static", "prompt")
    )


def audit(rows, cases, rounds):
    issues = []
    records = {}
    sessions = set()
    for r in rows:
        arm, i, c = r["arm"], r["index"], r["case"]
        label = f"{arm}/{i}/{c}"
        if (arm, i, c) in records:
            issues.append(label + " duplicate")
        records[arm, i, c] = r
        t = r["trace"]
        session = t.get("session")
        if not isinstance(session, str) or not session.strip() or (arm, session) in sessions:
            issues.append(label + " missing or repeated session")
        else:
            sessions.add((arm, session))
        hit = t["reused"]
        on = arm == "on"
        if t["enabled"] != on or t["active"] != on:
            issues.append(label + " wrong effective cache setting")
        if t["static"] is None or not t.get("audio") or not t.get("audio_tokens"):
            issues.append(label + " missing static context or reference")
        if hit != t["proof"] or hit < 0 or hit > min(t["common"], t["static"] or 0) or hit % t["block"]:
            issues.append(label + " illegal reuse or missing joint proof")
        if (not on or c in ("cold", "salt", "reset")) and hit:
            issues.append(label + " expected zero reuse")
        if on and c in ("cold", "reset") and t["reset_ok"] is not True:
            issues.append(label + " cache reset failed")
        if t["salt_injected"] != (c == "salt"):
            issues.append(label + " salt diagnostic missing")
        if t["reused"] + t["computed"] != t["prompt"]:
            issues.append(label + " inconsistent prefill accounting")
        if not first_correct(r):
            issues.append(label + " missing, premature or wrong first click")
    triplets = []
    for i in range(rounds):
        off, cold, warm, control = (
            records.get((arm, i, c))
            for arm, c in (("off", "repeat"), ("on", "cold"), ("on", "repeat"), ("off", "cold"))
        )
        if all((off, cold, warm, control)):
            for item in (control, cold, warm):
                if not same_input(item, off):
                    issues.append(f"{i} OFF/cold/warm inputs differ")
                if item["first"] != off["first"]:
                    issues.append(f"{i} OFF/cold/warm first calls differ")
            triplet = dict(index=i, screen_seed=off["screen_seed"], input_id=off["stimulus"])
            for key, item in (("off", off), ("cold", cold), ("warm", warm)):
                t = item["trace"]
                triplet[key] = dict(
                    first_call=item["first"],
                    reused_tokens=t["reused"],
                    prefill_ms=t["prefill_ms"],
                    first_correct_action_ms=item["correct_ms"],
                )
            triplets.append(triplet)
        for case in cases:
            pair = [records.get((a, i, case)) for a in ("off", "on")]
            if not all(pair):
                issues.append(f"{i}/{case} missing pair")
                continue
            a, b = pair
            if not same_input(a, b):
                issues.append(f"{i}/{case} input mismatch")
            if a["first"] != b["first"]:
                issues.append(f"{i}/{case} tool mismatch")
            base = records.get(("on", i, "cold"))
            if base:
                t = b["trace"]
                u = base["trace"]
                if (t.get("digest") != u.get("digest")) != (case in ("schema", "reference", "instructions")):
                    issues.append(f"{i}/{case} unexpected static identity")
                if (t.get("audio") != u.get("audio")) != (case == "reference") or t.get("audio_tokens") != u.get(
                    "audio_tokens"
                ):
                    issues.append(f"{i}/{case} unexpected reference identity or length")
    groups = []
    for case in cases:
        for arm in ("off", "on"):
            data = [r for r in rows if r["case"] == case and r["arm"] == arm]
            hits = [r["trace"]["reused"] for r in data]
            groups.append(
                dict(
                    case=case,
                    arm=arm,
                    n=len(data),
                    hits=sum(h > 0 for h in hits),
                    mean_reused=round(sum(hits) / len(data), 2) if data else None,
                    prefill_ms=stats([r["trace"]["prefill_ms"] for r in data]),
                    correct_ms=stats([r["correct_ms"] for r in data if r["correct_ms"] is not None]),
                    timeouts=sum(bool(r.get("timeout")) for r in data),
                )
            )
    repeat = next(g for g in groups if g["arm"] == "on" and g["case"] == "repeat")
    verdict = "FAIL" if issues else ("NO_HIT" if not repeat["hits"] else "PASS")
    savings = {}
    for case in cases:
        deltas = {"prefill_ms": [], "correct_ms": []}
        matched = 0
        for i in range(rounds):
            a, b = [records.get((arm, i, case)) for arm in ("off", "on")]
            if a and b and same_input(a, b):
                matched += int(bool(a["first"]) and a["first"] == b["first"])
                deltas["prefill_ms"].append(a["trace"]["prefill_ms"] - b["trace"]["prefill_ms"])
                if a["correct_ms"] is not None and b["correct_ms"] is not None:
                    deltas["correct_ms"].append(a["correct_ms"] - b["correct_ms"])
        savings[case] = {key: stats(v) for key, v in deltas.items()}
        savings[case]["same_first_call"] = matched
    return dict(verdict=verdict, issues=issues, groups=groups, paired_off_minus_on=savings, matched_trials=triplets)


def report(dest, rows, cases, rounds, *, source=None):
    result = audit(rows, cases, rounds)
    source = source or dest
    manifest = source / "manifest.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text())
        result["revision"] = meta["revision"]
        result["tp"] = meta["args"]["tp"]
        result["mode"] = meta["args"]["mode"]
    result["peak_device_MiB"] = {}
    result["peak_by_rank_MiB"] = {}
    for arm in ("off", "on"):
        peak = source / arm / "peak_device_MiB.txt"
        if peak.is_file():
            result["peak_device_MiB"][arm] = int(peak.read_text())
        by_rank = source / arm / "peak_by_rank_MiB.json"
        if by_rank.is_file():
            result["peak_by_rank_MiB"][arm] = json.loads(by_rank.read_text())
        elif result.get("tp") == 1 and arm in result["peak_device_MiB"]:
            result["peak_by_rank_MiB"][arm] = {"0": result["peak_device_MiB"][arm]}
    (dest / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# " + result["verdict"],
        "",
        "Fresh sessions. Prefill uses scheduler wall time. Click time starts at the planned recording end.",
        "P95 requires 20 samples. Missing click times are excluded from latency statistics.",
        "",
        "| Case | APC | Hits / N | Mean reused tokens | Prefill p50 ms | Correct click p50 ms | Timeouts |",
        "|---|---|---|---|---|---|---|",
    ]
    if result.get("revision"):
        lines[2:2] = [
            f"Omni · `{result['revision'][:12]}` · Thinker TP{result['tp']} · {result['mode']} · {rounds} rounds",
            "",
        ]
    comparison = [
        "## Matched first actions",
        "",
        "OFF uses the second uncached session. Cold follows a reset. Warm repeats the input, including misses.",
        "",
        "| Seed | Cache | First tool and arguments | Reused tokens | Prefill ms | First correct action ms |",
        "|---|---|---|---|---|---|",
    ]
    for trial in result["matched_trials"]:
        for key in ("off", "cold", "warm"):
            r = trial[key]
            call = json.dumps(r["first_call"], sort_keys=True).replace("|", "\\u007c").replace("`", "\\u0060")
            ms = r["first_correct_action_ms"]
            comparison.append(
                f"| {trial['screen_seed']} | {key} | `{call}` | {r['reused_tokens']} | "
                f"{r['prefill_ms']:.3f} | {round(ms, 3) if ms is not None else 'missing'} |"
            )
    lines[-2:-2] = comparison + ["", "## All cases", ""]
    for g in result["groups"]:
        lines.append(
            f"| {g['case']} | {g['arm']} | {g['hits']}/{g['n']} | {g['mean_reused']} | "
            f"{g['prefill_ms']['p50']} | {g['correct_ms']['p50']} | {g['timeouts']} |"
        )
    by_rank = result["peak_by_rank_MiB"]
    if len(by_rank) == 2 and by_rank["off"].keys() == by_rank["on"].keys():
        lines += [
            "",
            "## Peak device memory",
            "",
            "Whole-device MiB sampled every 500 ms, including startup. Peaks may occur at different times.",
            "",
            "| Local rank | Cache OFF | Cache ON |",
            "|---|---|---|",
        ]
        for rank in sorted(by_rank["off"]):
            lines.append(f"| {rank} | {by_rank['off'][rank]} | {by_rank['on'][rank]} |")
    elif result["peak_device_MiB"]:
        lines += [
            "",
            "Peak device memory in MiB (sampled every 500 ms, includes startup)",
            "",
            str(result["peak_device_MiB"]),
        ]
    lines += [
        "",
        "## Paired OFF minus ON in ms",
        "",
        "Positive values mean less time with caching. Only interpret timing after checking verdict and hit counts.",
        "",
        "| Case | Prefill p50 | Correct click p50 | Paired clicks | Identical first calls |",
        "|---|---|---|---|---|",
    ]
    for case, sample in result["paired_off_minus_on"].items():
        lines.append(
            f"| {case} | {sample['prefill_ms']['p50']} | "
            f"{sample['correct_ms']['p50']} | {sample['correct_ms']['n']} | {sample['same_first_call']}/{rounds} |"
        )
    if result["issues"]:
        lines += ["", "## Findings", ""] + ["- " + msg for msg in result["issues"]]
    (dest / "summary.md").write_text("\n".join(lines) + "\n")
    with (dest / "trials.csv").open("w", newline="") as f:
        cols = "arm index screen_seed case calls early first_ms correct_ms".split()
        tracecols = "prompt static common reused proof computed chunks prefill_ms block reset_ok".split()
        w = csv.writer(f)
        w.writerow(cols + tracecols + ["first_call"])
        for r in rows:
            w.writerow(
                [r[k] for k in cols] + [r["trace"][k] for k in tracecols] + [json.dumps(r["first"], sort_keys=True)]
            )
    return result["verdict"]


def _require_fields(record, label, *keys):
    if not isinstance(record, dict):
        raise ValueError(f"{label} expected a JSON object")
    for key in keys:
        if key not in record:
            raise ValueError(f"{label} missing {key}")


def _valid_ms(value, *, allow_negative=False):
    return type(value) in (int, float) and math.isfinite(value) and (allow_negative or value >= 0)


def measured_rows(path, config, cases):
    """Read measured sessions without guessing the workload from a partial run."""
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            label = f"{path}:{number}"
            _require_fields(row, label, "index", "case", "arm")
            i, case, arm = row["index"], row["case"], row["arm"]
            if i == -1:
                continue
            trace = row.get("trace")
            if not trace:
                raise ValueError(f"{label} missing scheduler trace")
            _require_fields(
                row, label, "id", "screen_seed", "stimulus", "target", "calls", "first", "first_ms", "correct_ms"
            )
            _require_fields(trace, label, "id", "case", "tp", "declared_policy", "policy", "prefill_ms", "reset_ok")
            if (
                type(i) is not int
                or not 0 <= i < config["rounds"]
                or case not in cases
                or arm not in ("off", "on")
                or row["screen_seed"] != config["seed"] + i
                or trace["id"] != row["id"]
                or row["id"] != f"{i:04d}-{case}"
                or trace["case"] != case
                or trace["tp"] != config["tp"]
            ):
                raise ValueError(f"{label} trial does not match its manifest or trace")
            if trace["declared_policy"] != POLICY or trace["policy"] != (POLICY if arm == "on" else None):
                raise ValueError(f"{label} unexpected prefix policy")
            if not row["stimulus"] or not trace.get("digest"):
                raise ValueError(f"{label} missing input identity")
            positive = ("tp", "prompt", "chunks", "block", "static", "audio_tokens")
            nonnegative = ("computed", "reused", "proof", "common")
            if (
                any(type(trace.get(k)) is not int or trace[k] <= 0 for k in positive)
                or any(type(trace.get(k)) is not int or trace[k] < 0 for k in nonnegative)
                or not trace["audio_tokens"] <= trace["static"] <= trace["prompt"]
            ):
                raise ValueError(f"{label} invalid prefill counts")
            if (
                type(row.get("early")) is not bool
                or type(row.get("timeout", False)) is not bool
                or any(type(trace.get(k)) is not bool for k in ("enabled", "active", "salt_injected"))
                or (trace["reset_ok"] is not None and type(trace["reset_ok"]) is not bool)
            ):
                raise ValueError(f"{label} invalid trial flags")
            calls = row["calls"]
            if type(calls) is not int or calls < 0 or bool(calls) != (row["first"] is not None):
                raise ValueError(f"{label} inconsistent call count")
            first = row["first_ms"]
            click = row["correct_ms"]
            if (
                not _valid_ms(trace["prefill_ms"])
                or bool(calls) != (first is not None)
                or (first is not None and not _valid_ms(first, allow_negative=row["early"]))
                or (click is not None and not _valid_ms(click))
            ):
                raise ValueError(f"{label} invalid timing")
            yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild a duplex prefix report offline from a recorded run.")
    parser.add_argument("source", type=Path, help="Directory containing manifest.json and raw.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the report")
    args = parser.parse_args(argv)
    manifest = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))
    _require_fields(manifest, "manifest.json", "args", "cases", "revision")
    config, cases = manifest["args"], manifest["cases"]
    _require_fields(config, "manifest.json args", "mode", "tp", "rounds", "seed")
    if (
        not isinstance(manifest["revision"], str)
        or not isinstance(cases, list)
        or not isinstance(config["mode"], str)
        or type(config["tp"]) is not int
        or config["tp"] <= 0
        or type(config["seed"]) is not int
    ):
        raise ValueError("Invalid manifest.json metadata")
    rounds = config["rounds"]
    expected = {"full": CASES, "smoke": CASES[:2]}.get(config["mode"])
    if type(rounds) is not int or rounds < 1 or tuple(cases) != expected:
        raise ValueError("Expected positive rounds and a smoke or full case list")
    rows = list(measured_rows(args.source / "raw.jsonl", config, cases))
    args.out.mkdir(parents=True, exist_ok=False)
    verdict = report(args.out, rows, cases, rounds, source=args.source)
    print(verdict, args.out / "summary.md")
    return {"PASS": 0, "FAIL": 1, "NO_HIT": 2}[verdict]


if __name__ == "__main__":
    raise SystemExit(main())
