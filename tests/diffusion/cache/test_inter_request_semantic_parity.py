# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare production matrix search with an independent, per-entry CPU loop."""

import math
from contextlib import closing

import pytest
import torch

from tests.diffusion.cache.test_inter_request_cache_store import make_key
from vllm_omni.diffusion.cache.inter_request.cache_store import DiTCacheStore

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

Row = tuple[torch.Tensor, torch.Tensor | None]


def _reference(rows: list[Row], query: torch.Tensor, threshold: float, penalty: bool):
    # Search in matrix row order. Only a strictly better, positive score replaces the winner.
    query = query / query.norm()
    score, winner = 0.0, None
    for index, (text, image) in enumerate(rows):
        candidate = float(torch.dot(query, text))
        if image is not None and penalty:
            candidate /= 1 + math.exp(-10 * (float(torch.dot(query, image)) - 0.1))
        if candidate > score:
            score, winner = candidate, index
    return (winner if score >= threshold else None), score


def _populate(store: DiTCacheStore, rows: list[Row]):
    for index, (text, image) in enumerate(rows):
        key = make_key(prompt=str(index))
        if not store.put(key, torch.tensor([index]), clip_embedding=text):
            raise AssertionError(f"Could not store row {index}")
        if image is not None and not store.update_image_embedding(key.to_hash(), image):
            raise AssertionError(f"Could not attach image to row {index}")


def _compare(rows: list[Row], queries: torch.Tensor, threshold: float = 0.0, penalty: bool = True):
    max_error = 0.0
    with closing(DiTCacheStore(max_entries=max(1, len(rows)))) as store:
        _populate(store, rows)
        store.set_t2i_penalty(penalty)
        for i, query in enumerate(queries):
            winner, expected = _reference(rows, query, threshold, penalty)
            latent, _, score, prompt, kind = store.semantic_search(query, threshold=threshold)
            expected_kind = None if winner is None else ("hybrid" if rows[winner][1] is not None else "text-text")
            actual = (None if latent is None else latent.item(), prompt, kind)
            target = (winner, None if winner is None else str(winner), expected_kind)
            if actual != target or not abs(score - expected) < 1e-5:
                raise AssertionError(f"Query {i}: matrix {actual} {score}, loop {target} {expected}")
            max_error = max(max_error, abs(score - expected))
    return max_error


# Unit vectors. The query points along the first axis.
_X = (1.0, 0.0)
_Y = (0.0, 1.0)
_DIAG = (0.8, 0.6)
_NEG = (-1.0, 0.0)


@pytest.mark.parametrize(
    ("entries", "threshold", "penalty", "winner"),
    [
        pytest.param([], 0, True, None, id="empty"),
        pytest.param([(_X, None)], 1, True, 0, id="single-at-threshold"),
        pytest.param([(_DIAG, None), (_X, None)], 0, True, 1, id="all-text"),
        pytest.param([(_X, _NEG), (_DIAG, _X)], 0, True, 1, id="all-hybrid"),
        pytest.param([(_X, _Y), (_DIAG, None)], 0, True, 1, id="text-beats-hybrid"),
        pytest.param([(_DIAG, None), (_X, _X)], 0, True, 1, id="hybrid-beats-text"),
        pytest.param([(_DIAG, None)], 0.9, True, None, id="below-threshold"),
        pytest.param([(_NEG, _X), (_NEG, None)], 0, True, None, id="all-negative"),
        pytest.param([(_Y, _X)], 0, True, None, id="zero-hybrid-score"),
        pytest.param([(_X, None), (_X, _X)], 0, False, 0, id="tie-text-first"),
        pytest.param([(_X, _X), (_X, None)], 0, False, 0, id="tie-hybrid-first"),
    ],
)
def test_semantic_search_matches_loop(entries, threshold, penalty, winner):
    rows = [(torch.tensor(text), None if image is None else torch.tensor(image)) for text, image in entries]
    query = torch.tensor([2.0, 0.0])
    assert _reference(rows, query, threshold, penalty)[0] == winner
    _compare(rows, query.unsqueeze(0), threshold, penalty)


def _check_file(path: str, entries: int):
    from safetensors import safe_open

    def unit_rows(name):
        value = data.get_tensor(name)
        if value.ndim != 2 or not value.is_floating_point() or not value.numel():
            raise ValueError(f"{name} must be a nonempty floating-point matrix")
        value = value.float()
        norms = value.norm(dim=1, keepdim=True)
        if not (torch.isfinite(norms) & (norms > 0)).all():
            raise ValueError(f"{name} contains non-finite or zero vectors")
        return value / norms

    with safe_open(path, framework="pt", device="cpu") as data:
        texts = unit_rows("text")
        queries = unit_rows("queries")
        images = unit_rows("image") if "image" in data.keys() else None
    if len(texts) != entries or queries.shape[1] != texts.shape[1]:
        raise ValueError("Expected text [entries, D] and queries [Q, D]")
    if images is not None and images.shape != texts.shape:
        raise ValueError("Expected one image per text with matching dimension")

    rows = [(text, images[i] if images is not None else None) for i, text in enumerate(texts)]
    error = _compare(rows, queries)
    print(f"PASS: entries={entries}, queries={len(queries)}, hybrid={images is not None}, max_abs_error={error:.8g}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", help="Safetensors file containing text, queries and optional image matrices")
    parser.add_argument("--entries", type=int, default=7000)
    args = parser.parse_args()
    _check_file(args.embeddings, args.entries)
