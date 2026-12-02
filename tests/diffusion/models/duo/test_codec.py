# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace

import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3Audio

from vllm_omni.diffusion.models.duo.vae_bridge import load_codec

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("rope", ["old", "new"])
def test_realization_text_rope_and_media_clock(rope):
    from vllm_omni.diffusion.models.duo.assembly import assemble_condition
    from vllm_omni.diffusion.models.duo.condition import RealizationConditionTicket

    inputs = dict(
        reference=torch.zeros(24, 1, 4, 4),
        shared=torch.zeros(3, 5120),
        body=torch.zeros(2, 5120),
        shared_lengths=(1, 2),
        seed=42,
    )
    policy = dict(rope=rope) if rope == "old" else {}  # The reference service defaults to new.
    first = assemble_condition(RealizationConditionTicket("call", 0, 0), **inputs, **policy)
    torch.testing.assert_close(
        first.prefix.positions[first.prefix.text_indices, 0],
        torch.tensor([-1, -1, -1] if rope == "old" else [-3, -2, -1], dtype=torch.float64),
    )
    for index in (0, 1):
        current = assemble_condition(RealizationConditionTicket("call", 0, index), **inputs, **policy).sequence
        origin = index * 17 * 1000 / 24 * 0.04
        expected = torch.tensor([origin, origin if rope == "old" else origin + 1], dtype=torch.float64)
        torch.testing.assert_close(current.positions[current.text_indices, 0], expected)
        torch.testing.assert_close(
            current.positions[current.video_indices[:4], 0], torch.full((4,), origin, dtype=torch.float64)
        )
        torch.testing.assert_close(
            current.positions[current.audio_indices[:29], 0],
            (origin + torch.arange(29)).double(),
        )


def test_audio_statistics_do_not_shadow_diffusers_config(tmp_path, monkeypatch):
    config = dict(latent_channels=2, latents_mean=[1.0, 2.0], latents_std=[3.0, 4.0])
    path = tmp_path / "audio_vae"
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    model = AutoencoderKLMiniMaxH3Audio.__new__(AutoencoderKLMiniMaxH3Audio)
    torch.nn.Module.__init__(model)
    model.register_to_config(**config)
    monkeypatch.setattr(AutoencoderKLMiniMaxH3Audio, "from_pretrained", lambda path: model)

    loaded = load_codec("audio", tmp_path, trust_remote_code=False)

    assert loaded is model and loaded.config.latents_mean == config["latents_mean"]
    torch.testing.assert_close(loaded.duo_latents_mean, torch.tensor(config["latents_mean"]))
    torch.testing.assert_close(loaded.duo_latents_std, torch.tensor(config["latents_std"]))
    assert "duo_latents_mean" in dict(loaded.named_buffers())


def test_loaded_weight_names_survive_adapter_wrapping(monkeypatch):
    from vllm_omni.diffusion.models.duo import pipeline

    model = pipeline.DuoPipeline.__new__(pipeline.DuoPipeline)
    torch.nn.Module.__init__(model)
    model.transformer = torch.nn.Sequential(torch.nn.Linear(2, 2))
    model.options = dict(adapter_path="adapter.safetensors", adapter_modules=[])
    before = set(dict(model.named_parameters()))
    model.transformer.load_weights = lambda weights: {"0.weight", "0.bias"}

    def wrap(transformer, path, *, target_modules):
        transformer[0] = torch.nn.Sequential(transformer[0])

    monkeypatch.setattr(pipeline, "load_training_adapter", wrap)
    loaded = model.load_weights(iter(()))

    assert before <= loaded
    assert set(dict(model.named_parameters())) <= loaded


@pytest.mark.parametrize("codec", [False, True])
def test_closed_epochs_do_not_accumulate_or_accept_late_blocks(monkeypatch, codec):
    from vllm_omni.diffusion.models.duo.codec import DuoCodecBlock, DuoCodecPipeline
    from vllm_omni.diffusion.models.duo.model_runner import DuoModelRunner
    from vllm_omni.diffusion.models.duo.pipeline import DuoPipeline
    from vllm_omni.diffusion.worker import diffusion_model_runner

    cls = DuoCodecPipeline if codec else DuoPipeline
    pipeline = cls.__new__(cls)
    torch.nn.Module.__init__(pipeline)
    pipeline.options = dict(max_sessions=1)
    pipeline.sessions, pipeline.admitted_sessions = {}, set()
    released: list[object] = []
    pipeline.pool = SimpleNamespace(release=released.append)
    runner = DuoModelRunner.__new__(DuoModelRunner)
    runner.pipeline, runner.state_cache = pipeline, {}
    monkeypatch.setattr(diffusion_model_runner, "_dit_any_rank_failed", lambda failed: failed)
    monkeypatch.setattr(
        diffusion_model_runner.DiffusionModelRunner,
        "_prepare_batch_inputs",
        lambda self, states, new, use_mixfusion=False: (states, None, []),
    )
    for epoch in range(8):
        sid = f"call/epoch/{epoch}"
        runner.reset_session(sid)
        assert pipeline.admitted_sessions == {sid}
        pipeline.sessions[sid] = SimpleNamespace(fence=epoch, cache=object())
        runner.close_session(sid)
        assert not pipeline.sessions and not pipeline.admitted_sessions
        late = SimpleNamespace(
            request_id=f"late-{epoch}", step_index=0, prepared_layout=SimpleNamespace(session_id=sid, fence=epoch)
        )
        runner.state_cache[late.request_id] = late
        states, _, aborted = runner._prepare_batch_inputs([late], [late.request_id])
        assert not states and aborted[0].result.aborted and not runner.state_cache
        if codec:
            block = DuoCodecBlock(sid, epoch, 0, torch.zeros(24, 5, 2, 2), torch.zeros(2, 32, 29))
            with pytest.raises(ValueError, match="not admitted"):
                pipeline._decode_block(block)
    if not codec:
        assert len(released) == 8
