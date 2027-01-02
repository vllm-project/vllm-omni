# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The fused Fast AR kernels against the original code, on a small model with random weights. Needs an NVIDIA GPU."""

import math

import pytest
import torch
import torch.nn as nn
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from tests.helpers.mark import hardware_marks
from tests.model_executor.models.fish_speech.fast_ar_loader import (
    DEV,
    RESIDUAL,
    fused_logits,
    make_inputs,
    original_logits,
    random_fast_ar,
    randomize,
    single_rank,
)
from vllm_omni.model_executor.models.fish_speech.fish_speech_slow_ar import FishSpeechSlowARForConditionalGeneration

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "L4"}),
    pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires CUDA"),
]

SAMPLING = dict(temperature=0.8, top_k=30, top_p=0.9)
MAX_BATCH = 16


def _build():
    fast_ar = random_fast_ar(DEV, max_batch=MAX_BATCH, options={"fish_speech_fused_fast_ar": True})
    finalize_model_weights(fast_ar)
    assert fast_ar._fused is not None
    return fast_ar


@pytest.fixture(scope="module")
def fast_ar():
    with single_rank():
        yield _build()


@pytest.fixture(scope="module")
def fp32(fast_ar):
    return random_fast_ar(DEV).float()


def _inputs(batch, seed):
    return make_inputs(batch, seed, hidden=96, device=DEV)


@pytest.mark.parametrize("batch", [1, 3, MAX_BATCH])
def test_logits_and_cache_are_as_close_to_fp32_as_the_original(fast_ar, fp32, batch):
    fused = fast_ar._fused
    runs = -(-64 // batch)
    old = {"logits": 0.0, "k": 0.0, "v": 0.0}
    new = dict(old)
    for run in range(runs):
        inputs = _inputs(batch, seed=100 * batch + run)
        reference = original_logits(fp32, *inputs)
        original = original_logits(fast_ar, *inputs)
        candidate = (fused_logits(fused, *inputs), fused.k_cache[:, :batch], fused.v_cache[:, :batch])
        for name, ref, a, b in zip(old, reference, original, candidate):
            if name != "logits":
                ref, a, b = (t[:, :, :, : fused.groups] for t in (ref, a, b))
            old[name] += float((a.float() - ref).abs().mean()) / runs
            new[name] += float((b.float() - ref).abs().mean()) / runs
    assert all(new[name] <= 1.2 * old[name] for name in old), (old, new)


def test_run_draws_codes_the_sampling_rules_allow(fast_ar):
    fused = fast_ar._fused
    hid, sem, _ = _inputs(MAX_BATCH, seed=1)
    first, again, other = (fast_ar(hid, sem + 1000, seed=seed, **SAMPLING) for seed in (1, 1, 2))
    assert torch.equal(first, again)
    assert not torch.equal(first, other)
    assert torch.equal(first[:, 0], sem)
    logits = fused_logits(fused, hid, sem, first).float()
    drawn = logits.gather(-1, first[:, 1:].t().unsqueeze(-1))
    assert bool((drawn >= logits.topk(SAMPLING["top_k"], dim=-1).values[..., -1:]).all())


@pytest.mark.parametrize("top_k,top_p", [(30, 0.9), (0, 0.9), (30, 1.0), (0, 1.0)])
@torch.inference_mode()
def test_draws_follow_the_exact_probabilities(fast_ar, top_k, top_p):
    fused = fast_ar._fused
    draws = 4000
    gen = torch.Generator(device=DEV)
    gen.manual_seed(7)
    row = torch.randn(RESIDUAL, device=DEV, generator=gen).mul(2).to(torch.bfloat16)
    scaled = (row.float() / 0.8).to(torch.bfloat16).double()
    keep = scaled >= scaled.topk(top_k).values[-1] if top_k else torch.ones_like(scaled, dtype=torch.bool)
    probs = scaled.masked_fill(~keep, float("-inf")).softmax(-1)
    if top_p < 1.0:
        keep &= (probs[None] * (probs[None] > probs[:, None])).sum(-1) < top_p
        probs = scaled.masked_fill(~keep, float("-inf")).softmax(-1)
    codes = torch.empty(draws, fused.groups, device=DEV, dtype=torch.long)
    uniforms = torch.rand(draws, RESIDUAL, device=DEV, generator=gen)
    rows = row.repeat(draws, 1)
    next_rows = fused._sample(rows, uniforms, codes, 1, temperature=0.8, top_k=top_k, top_p=top_p)
    counts = torch.bincount(codes[:, 1], minlength=RESIDUAL)
    assert int(counts[~keep].sum()) == 0
    limit = 6 * torch.sqrt(probs * (1 - probs) / draws) + 3 / draws
    assert bool(((counts / draws - probs).abs() <= limit).all())
    assert torch.equal(next_rows, fused.embed[codes[:, 1]])


def _talker(fast_ar):
    model = object.__new__(FishSpeechSlowARForConditionalGeneration)
    nn.Module.__init__(model)
    model._semantic_begin_id, model._semantic_end_id = 1000, 5095
    model._codebook_size, model._num_codebooks = 4096, 10
    model.codebook_embeddings = nn.Embedding(10 * 4096, 96, device=DEV, dtype=torch.bfloat16)
    model.fast_ar = fast_ar
    return model


@torch.inference_mode()
def test_talker_mtp_returns_and_embeds_the_fused_codes(fast_ar):
    """Called as the runner calls it for Fish: every sampling value is None, so 0.8 / 30 / 0.9 applies."""
    model = _talker(fast_ar)
    hid, sem, _ = _inputs(MAX_BATCH, seed=41)
    embeds = _inputs(MAX_BATCH, seed=42)[0]
    token_ids = sem + 1000
    token_ids[-1], sem[-1] = 5, 0
    unset = dict.fromkeys(("do_sample", "temperature", "top_k", "top_p"))

    out, codes = model.talker_mtp(token_ids, embeds, hid, torch.zeros_like(embeds), seed=3, **unset)

    generator = torch.Generator(device=DEV)
    generator.manual_seed(3)
    expected = fast_ar._fused.run(hid, sem, generator=generator, **SAMPLING)
    assert torch.equal(codes, expected)
    offsets = torch.arange(10, device=DEV) * 4096
    mixed = (embeds + model.codebook_embeddings(expected + offsets).sum(1)) / math.sqrt(11)
    assert torch.equal(out[:-1], mixed[:-1])
    assert torch.equal(out[-1], embeds[-1])


def test_one_user_gets_the_same_logits_alone_and_in_a_batch(fast_ar, fp32):
    fused = fast_ar._fused
    inputs = _inputs(MAX_BATCH, seed=21)
    together = fused_logits(fused, *inputs).float()
    alone = torch.cat([fused_logits(fused, *(t[i : i + 1] for t in inputs)) for i in range(MAX_BATCH)], 1).float()
    reference = original_logits(fp32, *inputs)[0]
    assert float((alone - together).abs().mean()) <= float((alone - reference).abs().mean())


@torch.inference_mode()
def test_captured_graph_uses_reloaded_weights(fast_ar):
    model = _build()
    fused = model._fused
    inputs = _inputs(4, seed=31)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused_logits(fused, *inputs)
    graph.replay()
    before = captured.clone()
    torch.testing.assert_close(before, fused_logits(fused, *inputs), rtol=0, atol=1e-3)

    randomize(model, seed=1)
    finalize_model_weights(model)
    graph.replay()
    after = captured.clone()
    torch.testing.assert_close(after, fused_logits(fused, *inputs), rtol=0, atol=1e-3)
    assert float((after.float() - before.float()).abs().mean()) > 0.1


def test_seeded_rows_do_not_depend_on_their_batch(fast_ar, monkeypatch):
    """In batch invariant mode a seed gives the same frames alone, at any place of a batch and after others left it."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    everyone = list(range(MAX_BATCH))
    frames = [(everyone, 51), (everyone[::-1], 52), (everyone[1::2], 53)]

    def seeded():
        return [torch.Generator(device=DEV).manual_seed(seed) for seed in everyone]

    together, alone = seeded(), seeded()
    for rows, seed in frames:
        hid, sem, _ = _inputs(MAX_BATCH, seed=seed)
        batch = fast_ar(hid[rows], sem[rows] + 1000, generators=[together[row] for row in rows], **SAMPLING)
        single = [fast_ar(hid[[row]], sem[[row]] + 1000, generator=alone[row], **SAMPLING) for row in rows]
        assert torch.equal(batch, torch.cat(single))


@torch.inference_mode()
def test_talker_mtp_takes_one_generator_per_row(fast_ar):
    """The runner then keeps seeded requests in one call, instead of one call for each."""
    model = _talker(fast_ar)
    assert model.mtp_accepts_per_row_generators
    hid, sem, _ = _inputs(2, seed=61)
    generators = [torch.Generator(device=DEV).manual_seed(seed) for seed in (3, 4)]
    _, codes = model.talker_mtp(sem + 1000, hid, hid, hid, generators=generators)
    generators = [torch.Generator(device=DEV).manual_seed(seed) for seed in (3, 4)]
    assert torch.equal(codes, fast_ar._fused.run(hid, sem, generator=generators, **SAMPLING))
