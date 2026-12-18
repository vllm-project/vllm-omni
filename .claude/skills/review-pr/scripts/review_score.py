# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compute the V2 advisory score from the reviewer's evidence classifications."""

import argparse
import json

WEIGHTS = {"scope": 15, "correctness": 35, "validation": 25, "claim_evidence": 20, "simplicity": 5}
POINTS = {"supported": 10, "minor_limit": 8, "bounded_gap": 7, "material_gap": 3, "unsupported": 0}
ARTIFACTS = ("not_applicable", "verified", "reused", "missing", "inaccessible", "wrong_run", "unverified")


def score(
    levels: dict[str, str],
    artifact: str,
    redundant_comment: bool = False,
    *,
    unverified_claims: str = "none",
    stale: bool = False,
    source_sha: str = "",
    source_level: str = "",
    equivalence: str = "",
) -> dict:
    """Apply the artifact rule before rounding and deduct at most one comment point.

    >>> levels = dict.fromkeys(WEIGHTS, "supported")
    >>> audio = score(levels, "inaccessible")
    >>> audio["total"], audio["provisional"], audio["upper_bound"]
    (80, True, 100)
    >>> score(levels, "inaccessible", unverified_claims="all") == audio
    True
    >>> pending = {**levels, "simplicity": "unassessed"}
    >>> score(pending, "inaccessible", True)["upper_bound"]
    99
    >>> score(levels, "missing")["provisional"]
    False
    >>> score(levels, "wrong_run")["total"]
    80
    >>> score({**levels, "validation": "unassessed"}, "inaccessible")["upper_bound"]
    100
    >>> score(levels, "verified")["total"]
    100
    >>> score(levels, "reused")["provisional"]
    True
    >>> prior = dict(source_sha="a" * 12, source_level="minor_limit", equivalence="Only prose changed")
    >>> score(levels, "reused", **prior)["total"]
    96
    >>> score(levels, "reused", **prior)["measurement_source"]
    'aaaaaaaaaaaa'
    >>> score(levels, "not_applicable")["provisional"]
    True
    >>> score(levels, "verified", unverified_claims="some")["total"]
    94
    >>> score(levels, "verified", unverified_claims="all")["provisional"]
    True
    >>> score(levels, "wrong_run", unverified_claims="some")["total"]
    80
    >>> score(levels, "verified", stale=True)["provisional"]
    True
    >>> incomplete = score({**levels, "claim_evidence": "unassessed"}, "missing")
    >>> incomplete["total"], incomplete["provisional"]
    (80, True)
    >>> levels.update(claim_evidence="N/A", validation="minor_limit")
    >>> score(levels, "not_applicable", redundant_comment=True)["total"]
    93
    >>> score(dict.fromkeys(WEIGHTS, "N/A"), "not_applicable")["provisional"]
    True
    """
    if artifact == "reused":
        if (
            not 12 <= len(source_sha) <= 64
            or any(c not in "0123456789abcdef" for c in source_sha.lower())
            or not POINTS.get(source_level)
            or not equivalence.strip()
            or levels["claim_evidence"] not in POINTS
        ):
            artifact = "unverified"
        else:
            levels = {**levels, "claim_evidence": source_level}
    ratings = {}
    pending_weight = 0
    provisional = stale or unverified_claims == "all" or "unassessed" in levels.values()
    for name in WEIGHTS:
        level = levels[name]
        if name == "claim_evidence":
            if artifact in ("missing", "wrong_run"):
                level = "unsupported"
            elif (
                artifact in ("inaccessible", "unverified")
                or (artifact == "not_applicable") != (level == "N/A")
                or (level == "N/A" and unverified_claims != "none")
            ):
                level = "unassessed"
        if level == "unassessed":
            provisional = True
            pending_weight += WEIGHTS[name]
            level = "unsupported"
        ratings[name] = None if level == "N/A" else POINTS[level]

    claim = ratings["claim_evidence"]
    if claim is not None and unverified_claims != "none":
        ratings["claim_evidence"] = min(claim, 7)
    weight = sum(w for name, w in WEIGHTS.items() if ratings[name] is not None)
    points = sum(w * (ratings[name] or 0) for name, w in WEIGHTS.items())
    total = (20 * points + weight) // (2 * weight) if weight else 0
    penalty = int(bool(redundant_comment and ratings["simplicity"] and total))
    upper = (20 * (points + 10 * pending_weight) + weight) // (2 * weight) if weight else 0
    upper_penalty = int(
        bool(redundant_comment and upper and (ratings["simplicity"] or levels["simplicity"] == "unassessed"))
    )
    return {
        **({"upper_bound": upper - upper_penalty} if pending_weight else {}),
        **({"measurement_source": source_sha, "equivalence": equivalence} if artifact == "reused" else {}),
        "score_version": 2,
        "ratings": {k: "N/A" if v is None else v for k, v in ratings.items()},
        "applicable_weight": weight,
        "comment_penalty": penalty,
        "total": total - penalty,
        "provisional": provisional or not weight,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in WEIGHTS:
        parser.add_argument(name, choices=(*POINTS, "N/A", "unassessed"))
    parser.add_argument("--artifact", required=True, choices=ARTIFACTS)
    parser.add_argument("--redundant-comment", action="store_true")
    parser.add_argument("--unverified-claims", choices=("none", "some", "all"), default="none")
    parser.add_argument("--stale", action="store_true")
    parser.add_argument("--source-sha", default="")
    parser.add_argument("--source-level", choices=tuple(POINTS))
    parser.add_argument("--equivalence", default="")
    args = parser.parse_args()
    levels = {name: getattr(args, name) for name in WEIGHTS}
    result = score(
        levels,
        args.artifact,
        args.redundant_comment,
        unverified_claims=args.unverified_claims,
        stale=args.stale,
        source_sha=args.source_sha,
        source_level=args.source_level or "",
        equivalence=args.equivalence,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
