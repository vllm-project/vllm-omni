# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Validate one independent observation per outcome and constraint before finalizing."""

from .plan import Plan
from .state import Review


def targets(plan: Plan) -> dict[str, str]:
    return {
        **{f"result_{i}": item.outcome for i, item in enumerate(plan.requirements, 1)},
        **{f"limit_{i}": text for i, text in enumerate(plan.constraints, 1)},
    }


def assess(plan: Plan, report: dict) -> Review:
    expected = targets(plan)
    if set(report) != {*expected, "coverage"} or report["coverage"] is not True:
        return Review("unconfirmed", "The review did not cover the full instruction.")
    confirmed: list[str] = []
    pending: list[str] = []
    seen: set[str] = set()
    for key, goal in expected.items():
        check = report[key]
        if not isinstance(check, dict) or set(check) != {"basis", "evidence"}:
            raise ValueError("invalid evidence")
        basis, fact = check["basis"], check["evidence"]
        if not isinstance(fact, str) or not 1 <= len(fact.strip()) <= 200:
            raise ValueError("missing evidence")
        normalized = " ".join(fact.casefold().split())
        if normalized in seen:
            return Review("unconfirmed", "The same evidence was repeated across requirements.")
        seen.add(normalized)
        if basis == "observed":
            confirmed.append(f"{key}: {fact.strip()}")
        elif basis == "unmet" and key.startswith("result_"):
            pending.append(goal)
        elif basis == "unmet":
            return Review("blocked", "The final observation conflicts with a user constraint.")
        else:
            return Review("unconfirmed", f"The final view does not establish {key}.")
    if pending:
        return Review(
            "continue", "Some requested outcomes remain incomplete.", tuple(confirmed), tuple(pending), pending[0]
        )
    return Review("matched", " ".join(confirmed), tuple(confirmed))
