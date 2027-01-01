# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reverb-TTS generator: checkpoint loading, prefix caching and the 8+2 sampler.

A tiny random checkpoint in Reverb's on-disk format stands in for the 297M
release. The generator is checked against values the reference package
(reverb-tts 1.0.1) recorded on it; when that package is installed
(``pip install reverb-tts``), also pass by pass and token by token, and the
recorded values against a fresh run.
"""

from __future__ import annotations

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from vllm_omni.model_executor.models.omnivoice import reverb_generator
from vllm_omni.model_executor.models.omnivoice.reverb_generator import (
    ReverbGenerator,
    ReverbPrompt,
    ReverbSamplerConfig,
    _ReverbBatch,
)
from vllm_omni.transformers_utils.configs.omnivoice import OmniVoiceConfig, ReverbConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CODEBOOKS, ENTRIES, MASK, VOCAB, RANK = 8, 1025, 1024, 100, 8
LLM = {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 128,
    "vocab_size": VOCAB,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 4096,
    "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
}
CONFIG = {
    "architectures": ["ReverbModel"],
    "model_type": "omnivoice",
    "llm_config": LLM,
    "audio_vocab_size": ENTRIES,
    "audio_mask_id": MASK,
    "num_audio_codebook": CODEBOOKS,
    "reverb": {"architecture": {"embedding_rank": RANK}, "prefix_blocking": {"enabled": True}},
}


def _reverb_state_dict(seed: int = 0) -> dict[str, torch.Tensor]:
    """Random weights under the release's tensor names (llm.*, separate q/k/v and gate/up)."""
    generator = torch.Generator().manual_seed(seed)

    def weight(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator) * 0.5

    hidden, heads, kv_heads, head_dim, ffn = 64, 4, 2, 16, 128
    state = {
        "llm.embed_tokens.table.weight": weight(VOCAB, RANK),
        "llm.embed_tokens.project.weight": weight(hidden, RANK),
        "llm.norm.weight": 1 + weight(hidden) * 0.1,
        "audio_embeddings.weight": weight(CODEBOOKS * ENTRIES, hidden),
        "audio_heads.weight": weight(CODEBOOKS * ENTRIES, hidden),
        "codebook_layer_offsets": torch.arange(CODEBOOKS) * ENTRIES,
    }
    for i in range(2):
        layer = f"llm.layers.{i}"
        state |= {
            f"{layer}.self_attn.q_proj.weight": weight(heads * head_dim, hidden),
            f"{layer}.self_attn.k_proj.weight": weight(kv_heads * head_dim, hidden),
            f"{layer}.self_attn.v_proj.weight": weight(kv_heads * head_dim, hidden),
            f"{layer}.self_attn.o_proj.weight": weight(hidden, heads * head_dim),
            f"{layer}.self_attn.q_norm.weight": 1 + weight(head_dim) * 0.1,
            f"{layer}.self_attn.k_norm.weight": 1 + weight(head_dim) * 0.1,
            f"{layer}.mlp.gate_proj.weight": weight(ffn, hidden),
            f"{layer}.mlp.up_proj.weight": weight(ffn, hidden),
            f"{layer}.mlp.down_proj.weight": weight(hidden, ffn),
            f"{layer}.input_layernorm.weight": 1 + weight(hidden) * 0.1,
            f"{layer}.post_attention_layernorm.weight": 1 + weight(hidden) * 0.1,
        }
    return state


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("reverb")
    save_file(_reverb_state_dict(), str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps(CONFIG))
    return folder


@pytest.fixture(scope="module")
def generator(checkpoint):
    model = ReverbGenerator(ReverbConfig(**CONFIG)).float()
    model.load_weights(str(checkpoint), torch.device("cpu"))
    return model.eval()


def _prompts(seed: int = 1) -> list[ReverbPrompt]:
    """Takes of different text, reference and target lengths, so batches pad in every part."""
    g = torch.Generator().manual_seed(seed)
    return [
        ReverbPrompt(
            torch.randint(0, VOCAB, (text,), generator=g),
            torch.randint(0, MASK, (CODEBOOKS, reference), generator=g),
            frames,
            100 + i,
        )
        for i, (text, reference, frames) in enumerate([(7, 20, 30), (11, 13, 17), (5, 25, 41)])
    ]


def test_reverb_config_reads_the_release_config():
    """Reverb's settings come from its config section and defaults; OmniVoice's defaults are untouched."""
    config = ReverbConfig(**CONFIG)
    assert (config.text_embedding_rank, config.num_step, config.end_cut) == (RANK, 8, 0.2)
    assert config.llm_rope_theta == 1000000
    assert config.audio_tokenizer_id == "eustlb/higgs-audio-v2-tokenizer"
    omnivoice = OmniVoiceConfig()
    assert (omnivoice.num_step, omnivoice.audio_tokenizer_id) == (32, None)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"quantization": {"bits": 8}}, "Quantized"),
        ({"reverb": {"prefix_blocking": {"enabled": False}}}, "prefix blocking"),
        ({"reverb": {"prefix_blocking": {"enabled": True}}}, "embedding_rank"),
    ],
)
def test_reverb_config_rejects_unsupported_checkpoints(change, message):
    with pytest.raises(ValueError, match=message):
        ReverbConfig(**(CONFIG | change))


def test_load_writes_every_parameter_and_centres_the_heads(checkpoint, generator):
    """Centring each codebook's head rows shifts its logits by a constant, so the softmax is unchanged."""
    state = _reverb_state_dict()
    torch.testing.assert_close(generator.text_embedding.table.weight, state["llm.embed_tokens.table.weight"])
    qkv = generator.layers[1].self_attn.qkv_proj.weight
    torch.testing.assert_close(qkv[:64], state["llm.layers.1.self_attn.q_proj.weight"])
    torch.testing.assert_close(qkv[64:96], state["llm.layers.1.self_attn.k_proj.weight"])
    heads = generator.audio_heads.weight.view(CODEBOOKS, ENTRIES, -1)
    torch.testing.assert_close(heads.mean(1), torch.zeros(CODEBOOKS, 64), atol=1e-6, rtol=0)
    hidden = torch.randn(3, 64)
    original = (hidden @ state["audio_heads.weight"].T).view(3, CODEBOOKS, ENTRIES)
    centred = (hidden @ generator.audio_heads.weight.T).view(3, CODEBOOKS, ENTRIES)
    torch.testing.assert_close(original.log_softmax(-1), centred.log_softmax(-1), atol=1e-4, rtol=1e-4)


def test_load_rejects_a_checkpoint_with_missing_tensors(tmp_path):
    state = _reverb_state_dict()
    del state["llm.layers.0.mlp.up_proj.weight"]
    save_file(state, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="up_proj"):
        ReverbGenerator(ReverbConfig(**CONFIG)).load_weights(str(tmp_path), torch.device("cpu"))
    del state["llm.layers.0.mlp.gate_proj.weight"]
    save_file(state, str(tmp_path / "model.safetensors"))
    with pytest.raises(RuntimeError, match="Missing key"):
        ReverbGenerator(ReverbConfig(**CONFIG)).load_weights(str(tmp_path), torch.device("cpu"))


@torch.inference_mode()
def test_cached_prefix_matches_a_full_forward(generator):
    """A pass over the target with the cached prefix equals one forward over prefix + target.

    In that forward the prefix attends only to itself and the target to everything.
    """
    prompt = _prompts()[0]
    batch = _ReverbBatch(generator, [prompt], polish_bias=1.0)
    g = torch.Generator().manual_seed(2)
    tokens = torch.randint(0, MASK, (1, CODEBOOKS, prompt.frames), generator=g)
    tokens[:, :, ::3] = MASK
    cached = batch.log_probs(tokens, range(0, CODEBOOKS))

    offsets = generator.codebook_offsets[:, None]
    prefix = torch.cat(
        [generator.text_embedding(prompt.ids), generator.audio_embeddings(prompt.reference + offsets).sum(0)]
    )
    target = generator.audio_embeddings(tokens[0] + offsets).sum(0)
    length, total = prefix.shape[0], prefix.shape[0] + prompt.frames
    mask = torch.ones(total, total, dtype=torch.bool)
    mask[:length, length:] = False
    shape = (1, LLM["num_attention_heads"], total, LLM["head_dim"])
    cache = [(torch.empty(shape), torch.empty(shape)) for _ in generator.layers]
    rope_rows = generator._rope_rows(torch.arange(total)[None], total)
    hidden = generator._run(torch.cat([prefix, target])[None], rope_rows, cache, 0, mask)
    logits = (hidden[0, length:] @ generator.audio_heads.weight.T).view(prompt.frames, CODEBOOKS, ENTRIES)
    full = logits.transpose(0, 1).log_softmax(-1)[..., :MASK]
    torch.testing.assert_close(cached[0], full, atol=1e-4, rtol=1e-4)


@torch.inference_mode()
def test_takes_do_not_depend_on_their_batch(generator):
    """Padding is masked: a take comes out the same alone or batched with longer ones, and fully decided.

    Another seed gives another take.
    """
    prompts = _prompts()
    sampler = ReverbSamplerConfig()
    together = generator.generate(prompts, sampler)
    for prompt, take in zip(prompts, together):
        assert take.shape == (CODEBOOKS, prompt.frames)
        assert int(take.max()) < MASK
        torch.testing.assert_close(generator.generate([prompt], sampler)[0], take, atol=0, rtol=0)
    reseeded = [ReverbPrompt(p.ids, p.reference, p.frames, p.seed + 1) for p in prompts]
    assert not torch.equal(generator.generate(reseeded, sampler)[2], together[2])


def test_takes_are_batched_by_target_length(generator, monkeypatch):
    """A frame budget splits the takes into batches of similar length; each take keeps its place."""
    prompts = _prompts()
    sampler = ReverbSamplerConfig()
    together = generator.generate(prompts, sampler)
    sizes = []
    original = reverb_generator._ReverbBatch

    def batch(generator, group, polish_bias):
        sizes.append(sorted(prompt.frames for prompt in group))
        return original(generator, group, polish_bias)

    monkeypatch.setattr(reverb_generator, "_ReverbBatch", batch)
    monkeypatch.setattr(reverb_generator, "BATCH_FRAMES", 2 * max(p.frames for p in prompts) - 1)
    split = generator.generate(prompts, sampler)
    assert len(sizes) > 1 and all(len(group) * group[-1] < 2 * max(p.frames for p in prompts) for group in sizes)
    assert sorted(frames for group in sizes for frames in group) == sorted(p.frames for p in prompts)
    for expected, actual in zip(together, split):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_sampler_config_from_reverb_config():
    config = ReverbConfig(**CONFIG)
    assert ReverbSamplerConfig.from_config(config) == ReverbSamplerConfig()
    assert ReverbSamplerConfig.from_config(config, steps=None).steps == 8
    assert ReverbSamplerConfig.from_config(config, steps=12).steps == 12
    with pytest.raises(ValueError, match="steps"):
        ReverbSamplerConfig.from_config(config, steps=0)


RECORDED_LOG_PROBS = {
    False: (
        [
            [-13.8852, -13.4609, -14.1851, -14.2302, -13.4971, -13.4931, -13.5764, -13.1515],
            [-14.7848, -13.0806, -13.6546, -13.7394, -14.2614, -13.9445, -13.3296, -13.4684],
            [-13.8061, -14.1684, -14.541, -14.2636, -13.6082, -13.6094, -13.7476, -13.5096],
        ],
        [
            [-8.9262, -5.3983, -14.509, -14.3269, -10.1781, -13.9107, -12.75, -9.0418],
            [-9.8383, -4.7995, -16.7217, -16.0883, -5.8255, -17.528, -9.2848, -11.9279],
            [-7.9917, -8.9646, -11.5192, -15.1339, -8.5651, -12.3244, -11.3763, -10.6122],
        ],
    ),
    True: (
        [
            [-14.9897, -13.0348, -14.3224, -13.563, -13.8462, -14.0241, -13.8955, -13.6383],
            [-13.9461, -13.6772, -13.3958, -14.4512, -13.581, -14.2772, -13.3987, -13.2177],
            [-14.3065, -13.0671, -15.2134, -13.9783, -13.2663, -13.0801, -13.2738, -14.349],
        ],
        [
            [-11.1165, -5.4209, -12.8426, -11.8977, -12.5945, -15.0088, -12.4933, -11.9759],
            [-9.5822, -7.8293, -17.5825, -18.3887, -9.6375, -18.6586, -9.0147, -12.4646],
            [-8.0183, -12.9055, -10.4557, -15.6084, -6.9499, -13.1034, -10.2515, -11.998],
        ],
    ),
}
RECORDED_TAKES = {
    (8, True): "f060757cee88e3e35cc174a81d17891358d133057e6a1fa2479abf864ab86722",
    (4, False): "1dfbf33ae5b7cc31203f0ed725909d78b4da07e808aaee5aecb2ad37191b24dd",
    (1, True): "6edc94a146a5d96a3b2ac3a6dc9fc9dcb0a00ecba4461cb9256260fc76c84867",
}


def _probe_tokens(frames: int) -> torch.Tensor:
    """Three takes with their first 5 frames decided and the rest masked."""
    g = torch.Generator().manual_seed(3)
    tokens = torch.full((3, CODEBOOKS, frames), MASK)
    tokens[:, :, :5] = torch.randint(0, MASK, (3, CODEBOOKS, 5), generator=g)
    return tokens


def _summary(log_probs: torch.Tensor, prompts: list[ReverbPrompt]) -> tuple[torch.Tensor, torch.Tensor]:
    means = torch.stack([log_probs[i, :, : p.frames].mean((1, 2)) for i, p in enumerate(prompts)])
    return means, log_probs[:, :, 5, 0]


def _digest(takes: list[torch.Tensor]) -> str:
    return hashlib.sha256(b"".join(t.to(torch.int64).contiguous().numpy().tobytes() for t in takes)).hexdigest()


@torch.inference_mode()
@pytest.mark.parametrize("polish", [False, True])
def test_passes_match_the_recorded_reference(generator, polish):
    """One pass matches what reverb-tts 1.0.1 computed on the tiny checkpoint, so CI checks parity without it.

    RECORDED_LOG_PROBS holds, by polish, per take and codebook, the mean log-probability over the
    target and entry 0 at frame 5 (the first masked frame).
    """
    prompts = _prompts()
    batch = _ReverbBatch(generator, prompts, 1.0)
    actual = _summary(batch.log_probs(_probe_tokens(batch.F), range(0, CODEBOOKS), polish), prompts)
    for got, recorded in zip(actual, RECORDED_LOG_PROBS[polish]):
        torch.testing.assert_close(got, torch.tensor(recorded), atol=2e-4, rtol=0)


@torch.inference_mode()
@pytest.mark.parametrize(("steps", "remasking"), list(RECORDED_TAKES))
def test_takes_match_the_recorded_reference(generator, steps, remasking):
    """The three takes match reverb-tts 1.0.1's: RECORDED_TAKES holds their sha256 by (steps, remasking)."""
    takes = generator.generate(_prompts(), ReverbSamplerConfig(steps=steps, remasking=remasking))
    assert _digest(takes) == RECORDED_TAKES[steps, remasking]


@pytest.fixture(scope="module")
def reference(checkpoint):
    reverb_tts = pytest.importorskip("reverb_tts.model", reason="reference package reverb-tts not installed")
    return reverb_tts.Network.load(checkpoint).float()


@torch.inference_mode()
@pytest.mark.parametrize("polish", [False, True])
def test_passes_match_the_reference_package(reference, generator, polish):
    from reverb_tts.sampler import Batch, Prompt

    prompts = _prompts()
    theirs = Batch(reference, [Prompt(p.ids, p.reference, p.frames, p.seed) for p in prompts], 1.0)
    ours = _ReverbBatch(generator, prompts, 1.0)
    g = torch.Generator().manual_seed(3)
    tokens = torch.full((3, CODEBOOKS, ours.F), MASK)
    tokens[:, :, :5] = torch.randint(0, MASK, (3, CODEBOOKS, 5), generator=g)
    expected = theirs.log_probs(tokens, range(0, CODEBOOKS), polish)
    actual = ours.log_probs(tokens, range(0, CODEBOOKS), polish)
    valid = ours.target[:, None, :, None].expand_as(actual)
    torch.testing.assert_close(actual[valid], expected[valid], atol=1e-4, rtol=1e-4)


@torch.inference_mode()
@pytest.mark.parametrize(("steps", "remasking"), [(8, True), (4, False), (12, True), (1, True)])
def test_takes_match_the_reference_package(reference, generator, steps, remasking):
    from reverb_tts.sampler import Batch, Prompt, SamplerConfig, sample

    prompts = _prompts()
    theirs = sample(
        Batch(reference, [Prompt(p.ids, p.reference, p.frames, p.seed) for p in prompts], 1.0),
        [p.seed for p in prompts],
        SamplerConfig(steps=steps, remasking=remasking),
    )
    ours = generator.generate(prompts, ReverbSamplerConfig(steps=steps, remasking=remasking))
    for expected, actual in zip(theirs, ours):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.inference_mode()
def test_recorded_reference_is_current(reference):
    """The recorded values are what the installed reference package computes; refresh them if not."""
    from reverb_tts.sampler import Batch, Prompt, SamplerConfig, sample

    prompts = _prompts()

    def batch():
        return Batch(reference, [Prompt(p.ids, p.reference, p.frames, p.seed) for p in prompts], 1.0)

    for polish, recorded in RECORDED_LOG_PROBS.items():
        tokens = _probe_tokens(max(p.frames for p in prompts))
        for got, expected in zip(_summary(batch().log_probs(tokens, range(0, CODEBOOKS), polish), prompts), recorded):
            torch.testing.assert_close(got, torch.tensor(expected), atol=2e-4, rtol=0)
    for (steps, remasking), digest in RECORDED_TAKES.items():
        takes = sample(batch(), [p.seed for p in prompts], SamplerConfig(steps=steps, remasking=remasking))
        assert _digest(takes) == digest, (steps, remasking)
