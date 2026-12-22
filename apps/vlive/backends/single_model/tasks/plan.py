# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A bounded list of user outcomes. Neither a command queue nor a source of authority."""

from dataclasses import dataclass


class MissingQuoteError(ValueError):
    """A result or limit was attributed to words absent from this turn."""


@dataclass(frozen=True)
class Requirement:
    quote: str
    outcome: str


@dataclass(frozen=True)
class Plan:
    requirements: tuple[Requirement, ...]
    constraints: tuple[str, ...]
    amendment_count: int

    @classmethod
    def apply(cls, task, data: dict) -> "Plan":
        previous = task.plan
        requirements = list(previous.requirements) if previous else []
        constraints = list(previous.constraints) if previous else []
        sources = task.amendments[previous.amendment_count :] if previous else (task.goal, *task.amendments)
        if set(data) != {"changes", "constraints"} or not sources:
            raise ValueError("invalid plan revision")
        changes, limits = data["changes"], data["constraints"]
        if not isinstance(changes, list) or not isinstance(limits, list) or not 1 <= len(changes) + len(limits) <= 24:
            raise ValueError("invalid plan size")

        def quote(value):
            if not isinstance(value, str) or not 1 <= len(value.strip()) <= 240 or not any(value in s for s in sources):
                raise MissingQuoteError("missing user quote")
            return value.strip()

        changed: set[int] = set()
        for change in changes:
            if not isinstance(change, dict) or set(change) != {"quote", "outcome", "replaces"}:
                raise ValueError("invalid change")
            index, outcome = change["replaces"], change["outcome"]
            if type(index) is not int or not isinstance(outcome, str) or not 1 <= len(outcome.strip()) <= 240:
                raise ValueError("invalid outcome")
            source = quote(change["quote"])
            if index == 0 and source in limits:
                # A restriction cannot also authorize a new positive result.
                continue
            item = Requirement(source, outcome.strip())
            if index == 0:
                requirements.append(item)
            elif previous and 1 <= index <= len(previous.requirements) and index not in changed:
                requirements[index - 1] = item
                changed.add(index)
            else:
                raise ValueError("unknown or repeated requirement")
        for value in limits:
            # Repeating an already grounded constraint adds no authority. Only
            # new limits need a quote in the current patch.
            if value not in constraints:
                limit = quote(value)
                if limit not in constraints:
                    constraints.append(limit)
        if previous and requirements == list(previous.requirements) and constraints == list(previous.constraints):
            raise ValueError("empty revision")
        if not 1 <= len(requirements) <= 16 or len(constraints) > 8 or len(set(requirements)) != len(requirements):
            raise ValueError("ambiguous or excessive requirements")
        return cls(tuple(requirements), tuple(constraints), len(task.amendments))
