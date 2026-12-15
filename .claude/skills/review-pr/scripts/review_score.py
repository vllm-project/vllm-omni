# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compute the V2 advisory score from the reviewer's evidence classifications."""

import argparse
import json

WEIGHTS = {"scope": 15, "correctness": 35, "validation": 25, "claim_evidence": 20, "simplicity": 5}
POINTS = {"supported": 10, "minor_limit": 8, "bounded_gap": 7, "material_gap": 3, "unsupported": 0}
ARTIFACTS = ("not_applicable", "verified", "missing", "inaccessible", "wrong_run", "unverified")


def score(levels: dict[str, str], artifact: str, redundant_comment: bool = False) -> dict:
    """Apply the artifact rule before rounding and deduct at most one comment point.

    >>> levels = dict.fromkeys(WEIGHTS, "supported")
    >>> score(levels, "inaccessible")["total"]
    80
    >>> score(levels, "verified")["total"]
    100
    >>> score(levels, "not_applicable")["provisional"]
    True
    >>> levels.update(claim_evidence="N/A", validation="minor_limit")
    >>> score(levels, "not_applicable", redundant_comment=True)["total"]
    93
    >>> score(dict.fromkeys(WEIGHTS, "N/A"), "not_applicable")["provisional"]
    True
    """
    ratings = {}
    provisional = False
    for name in WEIGHTS:
        level = levels[name]
        if name == "claim_evidence":
            if artifact in ("missing", "inaccessible", "wrong_run"):
                level = "unsupported"
            elif artifact == "unverified" or (artifact == "not_applicable") != (level == "N/A"):
                level = "unassessed"
        if level == "unassessed":
            provisional = True
            level = "unsupported"
        ratings[name] = None if level == "N/A" else POINTS[level]

    weight = sum(w for name, w in WEIGHTS.items() if ratings[name] is not None)
    points = sum(w * (ratings[name] or 0) for name, w in WEIGHTS.items())
    total = (20 * points + weight) // (2 * weight) if weight else 0
    if redundant_comment and ratings["simplicity"] and total:
        total -= 1
    return {"ratings": ratings, "total": total, "provisional": provisional or not weight}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in WEIGHTS:
        parser.add_argument(name, choices=(*POINTS, "N/A", "unassessed"))
    parser.add_argument("--artifact", required=True, choices=ARTIFACTS)
    parser.add_argument("--redundant-comment", action="store_true")
    args = parser.parse_args()
    levels = {name: getattr(args, name) for name in WEIGHTS}
    print(json.dumps(score(levels, args.artifact, args.redundant_comment)))


if __name__ == "__main__":
    main()
