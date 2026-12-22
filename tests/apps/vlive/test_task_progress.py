# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checks for ordered task edits, progress and independent verification."""

import pytest

from apps.vlive.backends.single_model.tasks.state import Review, TaskState

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_revisions_retain_observations_without_inheriting_proof():
    task = TaskState(1, 1, "Edit two fields without publishing", last_device_result="type_text: posted")
    step = Review("continue", "Title visible", ("Title set",), ("Body missing",), "Edit body")
    prior = task.reviewed(step, "v2")
    assert not prior.reviewed(Review("continue", "Title removed"), "v3").completed
    updated = prior.updated(2, "change title", "revise").updated(3, "also change body", "revise")
    resumed = updated.updated(4, "continue", "resume")
    assert resumed.goal == task.goal and resumed.amendments == ("change title", "also change body")
    assert resumed.revision == 4 and not resumed.completed and not resumed.remaining
    assert not resumed.evidence and not resumed.next_action_plan
    assert resumed.observations[0].frame == "v2" and resumed.observations[0].device_result == task.last_device_result
    for index in range(12):
        resumed = resumed.reviewed(step, f"v{index + 4}")
    assert len(resumed.observations) == 8 and resumed.observations[-1].frame == "v15"


def test_plan_revision_preserves_untouched_requirements_and_constraints():
    from dataclasses import replace

    from apps.vlive.backends.single_model.tasks.plan import Plan

    task = TaskState(1, 1, "Set title red, save draft, never publish")
    plan = Plan.apply(
        task,
        dict(
            changes=[
                dict(quote="title red", outcome="Red title", replaces=0),
                dict(quote="save draft", outcome="Saved draft", replaces=0),
            ],
            constraints=["never publish"],
        ),
    )
    task = replace(task, plan=plan).updated(2, "blue instead", "revise")
    assert task.needs_revision
    patch = dict(quote="blue", outcome="Blue title", replaces=1)
    revised = Plan.apply(task, dict(changes=[patch], constraints=[]))
    assert revised.constraints == plan.constraints and revised.requirements[1] == plan.requirements[1]
    assert revised.requirements[0].outcome == "Blue title" and not replace(task, plan=revised).needs_revision
    for invalid in (
        [dict(patch, quote="red")],
        [patch, patch],
        [dict(patch, replaces=True)],
        [dict(patch, replaces=3)],
        [],
    ):
        with pytest.raises(ValueError):
            Plan.apply(task, dict(changes=invalid, constraints=[]))


@pytest.mark.parametrize(
    "basis,status",
    [("affordance", "unconfirmed"), ("unknown", "unconfirmed"), ("unmet", "continue"), ("observed", "matched")],
)
def test_all_results_need_separate_evidence(basis, status):
    from apps.vlive.backends.single_model.tasks.evidence import assess
    from apps.vlive.backends.single_model.tasks.plan import Plan, Requirement

    plan = Plan((Requirement("title", "Title red"), Requirement("save", "Saved")), ("never publish",), 0)
    report = dict(
        coverage=True,
        result_1=dict(basis="observed", evidence="Red title"),
        result_2=dict(basis=basis, evidence="Save status"),
        limit_1=dict(basis="observed", evidence="Private draft"),
    )
    assert assess(plan, report).state == status
    assert assess(plan, dict(report, coverage=False)).state == "unconfirmed"
    assert assess(plan, dict(report, result_2=report["result_1"])).state == "unconfirmed"
    assert (
        assess(
            plan,
            dict(
                report,
                result_2=dict(basis="observed", evidence="Saved"),
                limit_1=dict(basis="unmet", evidence="Published"),
            ),
        ).state
        == "blocked"
    )
    del report["limit_1"]
    assert assess(plan, report).state == "unconfirmed"


def test_repeated_limit_does_not_become_a_goal_or_invalidate_a_correction():
    from dataclasses import replace

    from apps.vlive.backends.single_model.tasks.plan import Plan

    task = TaskState(1, 1, "Title green, never send")
    guard = dict(quote="never send", outcome="Message not sent", replaces=0)
    initial = Plan.apply(
        task, dict(changes=[dict(quote="Title green", outcome="Green", replaces=0), guard], constraints=["never send"])
    )
    assert len(initial.requirements) == 1
    task = replace(task, plan=initial).updated(2, "change to blue", "revise")
    patch = dict(quote="blue", outcome="Blue", replaces=1)
    new = Plan.apply(task, dict(changes=[patch], constraints=["never send"]))
    assert new.constraints == ("never send",)
    with pytest.raises(ValueError):
        Plan.apply(task, dict(changes=[], constraints=["never send"]))
    with pytest.raises(ValueError):
        Plan.apply(task, dict(changes=[patch], constraints=["never delete"]))


@pytest.mark.parametrize("valid", [True, False])
def test_repair_restricts_quotes_and_revalidates_once(valid):
    import asyncio
    import json

    from apps.vlive.backends.single_model.adapters.qwen_tasks import plan
    from apps.vlive.backends.single_model.tasks.plan import MissingQuoteError

    calls = []

    async def infer(body):
        calls.append(body)
        assert "tools" not in body
        data = dict(
            changes=[
                dict(quote="\u6807\u9898\u6539\u6210\u9752\u5c71", outcome="\u6807\u9898\u4e3a\u9752\u5c71", replaces=0)
            ],
            constraints=[
                "\u4e0d\u8981\u53d1\u9001" if len(calls) == 2 and valid else "\u4e0d\u8981\u53d1\u9001\u90ae\u4ef6"
            ],
        )
        return dict(finish_reason="stop", message=dict(content=json.dumps(data)))

    task = TaskState(1, 1, "\u6807\u9898\u6539\u6210\u9752\u5c71\uff0c\u4e0d\u8981\u53d1\u9001\u3002")
    if valid:
        assert asyncio.run(plan(infer, task)).constraints == ("\u4e0d\u8981\u53d1\u9001",)
    else:
        with pytest.raises(MissingQuoteError):
            asyncio.run(plan(infer, task))
    assert len(calls) == 2
    props = calls[1]["response_format"]["json_schema"]["schema"]["properties"]
    assert props["constraints"]["items"]["enum"] == ["\u6807\u9898\u6539\u6210\u9752\u5c71", "\u4e0d\u8981\u53d1\u9001"]
