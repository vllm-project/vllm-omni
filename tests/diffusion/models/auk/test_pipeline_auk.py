# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AuK stage-1 pipeline: request parsing on CPU, generation parity on a GPU.

The CPU tests stub the transformer, the codec and the ODE so they exercise only
what the pipeline itself owns: how a request turns into a target length, a
sampling schedule and a noise generator.

The parity test replays the saved upstream reference for the zero-shot TTS case
and reports latent, per-frame and waveform distances rather than asserting bit
equality, because two differences live in the conditioning rather than in the
port: the saved text condition is an fp32 thinker forward while the reference
generated under bf16 autocast, and the reference's stochastic VAE draw came from
the process-global RNG seeded at 1234.

It replays with ``vae_sample=False``. That is the deliberate choice: the
reference re-seeds the global RNG immediately before drawing the ODE noise, so a
per-request generator reproduces that noise exactly (verified bit-identical) as
long as nothing else has drawn from it. Sampling the VAE posterior consumes the
generator first, which moves the noise and produces a different, equally valid
realization; comparing latents then measures the noise, not the port. The
posterior mean costs a reference latent that is 0.045 MSE (0.969 cosine) away
from the draw the reference used, which is the smaller of the two errors.
Generate the reference artifacts once with the upstream package installed
(``tools/auk_parity_reference.py --auk-repo ... --ckpt-dir ... --qwen-dir ...
--out /path/to/auk-parity``; it writes ``parity_ref/<variant>`` and
``fusion_ref``), then run::

    AUK_OMNI_CKPT_DIR=/path/to/auk-omni-base \
    AUK_PARITY_REF=/path/to/auk-parity/parity_ref/base \
    python -m pytest -s tests/diffusion/models/auk/test_pipeline_auk.py

``AUK_OMNI_CKPT_DIR`` is the assembled directory this pipeline loads, which is
not the same thing as the released AuK snapshot that the transformer and codec
parity tests in this directory read from ``AUK_CKPT_DIR``. ``AUK_CKPT_DIR`` is
accepted as a fallback, and the test skips rather than fails when the directory
it resolves to is not an assembled one.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.auk import pipeline_auk
from vllm_omni.diffusion.models.auk.pipeline_auk import AuKPipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

LATENT_DIM = 64
HOP = 480
SAMPLE_RATE = 24000
TEXT_HIDDEN_DIM = 2048

# The distilled student's grid, exact values from the released checkpoint.
FLASH_T_GRID = [0.0, 0.07612049579620361, 0.2928932309150696, 0.6173166036605835, 1.0]

CKPT_DIR = os.environ.get("AUK_OMNI_CKPT_DIR") or os.environ.get("AUK_CKPT_DIR")
PARITY_REF = os.environ.get("AUK_PARITY_REF")
# An assembled directory is the only thing this pipeline can load.
IS_ASSEMBLED = CKPT_DIR is not None and (Path(CKPT_DIR).expanduser() / "config.json").is_file()

# Measured on the released base checkpoint: mean frame cosine 0.961 to 0.968,
# relative latent MSE 0.051 to 0.063, log-mel distance 0.34. That spread is
# bf16 against fp32 DiT weights plus where the codec folds its weight norm,
# neither of which is worth gating on. A port that has lost the conditioning
# sits at 0.110 cosine, 1.82 relative MSE and 2.88 log-mel, so these gates
# still separate the two by an order of magnitude.
PARITY_MIN_FRAME_COSINE = 0.93
PARITY_MAX_RELATIVE_MSE = 0.15
PARITY_MAX_MEL_DISTANCE = 0.6


class _StubTransformer(nn.Module):
    """Records its construction arguments; owns one weight so strict loading runs."""

    def __init__(
        self,
        *,
        dim: int,
        heads: int,
        dim_head: int,
        ff_mult: float,
        latent_dim: int,
        text_hidden_dim: int,
        num_layers: int,
        num_single_layers: int,
        attn_mask_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.init_kwargs = {
            "dim": dim,
            "heads": heads,
            "dim_head": dim_head,
            "ff_mult": ff_mult,
            "latent_dim": latent_dim,
            "text_hidden_dim": text_hidden_dim,
            "num_layers": num_layers,
            "num_single_layers": num_single_layers,
            "attn_mask_enabled": attn_mask_enabled,
        }
        self.attn_mask_enabled = attn_mask_enabled
        self.latent_dim = latent_dim
        self.proj = nn.Linear(latent_dim, latent_dim, bias=False)


class _StubVAE(nn.Module):
    """Deterministic stand-in for the codec, one latent frame per hop."""

    hop_size = HOP
    sample_rate = SAMPLE_RATE
    latent_dim = LATENT_DIM

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("global_mean", torch.full((LATENT_DIM,), 0.25))
        self.register_buffer("global_log_std", torch.full((LATENT_DIM,), 4.0))
        self.encode_calls: list[dict[str, Any]] = []
        self.decode_calls = 0
        self.weights_path: str | None = None
        self.config: dict[str, Any] = {}

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> _StubVAE:
        vae = cls()
        vae.config = dict(cfg)
        return vae

    def load_weights(self, path: str, **_: Any) -> tuple[list[str], list[str]]:
        self.weights_path = str(path)
        return [], []

    def encode(
        self,
        wav: torch.Tensor,
        *,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        frames = wav.shape[-1] // HOP
        self.encode_calls.append({"samples": int(wav.shape[-1]), "sample": sample, "generator": generator})
        if sample:
            return torch.randn(1, frames, LATENT_DIM, generator=generator, device=wav.device)
        return torch.zeros(1, frames, LATENT_DIM, device=wav.device)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        self.decode_calls += 1
        return torch.zeros(latents.shape[0], latents.shape[1] * HOP, device=latents.device)

    def decode_context_frames(self) -> tuple[int, int]:
        # A stateless stub: no context, so any tile size is valid.
        return 0, 0


def _stub_sampler(calls: list[dict[str, Any]]):
    """Record the ODE arguments and return noise drawn from the request generator."""

    def sample_latents(dit: nn.Module, **kwargs: Any) -> torch.Tensor:
        calls.append(kwargs)
        shape = (kwargs["text"].shape[0], kwargs["gen_frames"], kwargs["latent_dim"])
        generator = kwargs.get("generator")
        noise_frames = kwargs.get("noise_frames")
        if isinstance(generator, list):
            rows = []
            for idx, g in enumerate(generator):
                row_frames = kwargs["gen_frames"] if noise_frames is None else int(noise_frames[idx])
                if g is not None:
                    row = torch.randn(
                        row_frames, kwargs["latent_dim"], generator=g, device=kwargs["device"], dtype=kwargs["dtype"]
                    )
                else:
                    row = torch.zeros(row_frames, kwargs["latent_dim"], device=kwargs["device"], dtype=kwargs["dtype"])
                if row_frames < kwargs["gen_frames"]:
                    row = F.pad(row, (0, 0, 0, kwargs["gen_frames"] - row_frames))
                rows.append(row)
            return torch.stack(rows)
        row_frames = kwargs["gen_frames"] if noise_frames is None else int(noise_frames[0])
        if generator is None:
            return torch.zeros(*shape, device=kwargs["device"], dtype=kwargs["dtype"])
        row = torch.randn(
            shape[0],
            row_frames,
            kwargs["latent_dim"],
            generator=generator,
            device=kwargs["device"],
            dtype=kwargs["dtype"],
        )
        if row_frames < kwargs["gen_frames"]:
            row = F.pad(row, (0, 0, 0, kwargs["gen_frames"] - row_frames))
        return row

    return sample_latents


def _write_checkpoint(root: Path, variant: str) -> Path:
    """Write a tiny assembled checkpoint the stubs can load."""

    from safetensors.torch import save_file

    model_dir = root / f"auk-{variant}"
    model_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "auk",
        "architectures": ["AuKForConditionalGeneration"],
        "dit": {
            "dim": 16,
            "heads": 2,
            "dim_head": 8,
            "ff_mult": 2,
            "text_hidden_dim": TEXT_HIDDEN_DIM,
            "num_layers": 1,
            "num_single_layers": 1,
            "attn_mask_enabled": True,
        },
        "vae": {
            "latent_dim": LATENT_DIM,
            "downsample_rate": HOP,
            "target_sample_rate": SAMPLE_RATE,
            "model_init_kwargs": {"latent_dim": LATENT_DIM},
        },
        "variant": variant,
        "flash_t_grid": FLASH_T_GRID,
        "defaults": {"nfe": 32, "cfg": 2.0, "sway": -1.0},
    }
    (model_dir / "config.json").write_text(json.dumps(config))
    save_file(
        {
            "transformer.proj.weight": torch.zeros(LATENT_DIM, LATENT_DIM),
            "layer_weights": torch.zeros(36),
            "layer_scale": torch.ones(1),
        },
        str(model_dir / "auk.safetensors"),
    )
    save_file({"global_mean": torch.zeros(LATENT_DIM)}, str(model_dir / "vae.safetensors"))
    return model_dir


@pytest.fixture
def build_pipeline(tmp_path, monkeypatch):
    """Build an AuKPipeline whose transformer, codec and ODE are stubs."""

    monkeypatch.setattr(pipeline_auk, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(pipeline_auk, "AuKTransformer", _StubTransformer)
    monkeypatch.setattr(pipeline_auk, "AuKVAE", _StubVAE)

    def _build(
        variant: str = "base",
        *,
        model_config: dict[str, Any] | None = None,
        quantization: Any = None,
        enforce_eager: bool = False,
    ) -> tuple[AuKPipeline, list[dict[str, Any]]]:
        calls: list[dict[str, Any]] = []
        monkeypatch.setattr(pipeline_auk, "sample_latents", _stub_sampler(calls))
        od_config = OmniDiffusionConfig(
            model=str(_write_checkpoint(tmp_path, variant)),
            dtype=torch.float32,
            model_class_name="AuKPipeline",
            model_config=model_config or {},
            quantization_config=quantization,
            enforce_eager=enforce_eager,
        )
        return AuKPipeline(od_config=od_config), calls

    return _build


def _prompt(
    *,
    tokens: int = 8,
    audio: Any = None,
    knobs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the diffusion prompt the stage input processor would emit."""

    prompt: dict[str, Any] = {
        "prompt": "",
        "prompt_embeds": torch.zeros(tokens, TEXT_HIDDEN_DIM),
        "additional_information": {"auk": dict(knobs or {})},
    }
    if audio is not None:
        prompt["multi_modal_data"] = {"audio": audio}
    return prompt


def _batch(prompt: dict[str, Any], **sampling: Any) -> DiffusionRequestBatch:
    request = OmniDiffusionRequest(
        prompt=prompt,
        sampling_params=OmniDiffusionSamplingParams(**sampling),
        request_id="auk-test-0",
    )
    return DiffusionRequestBatch(requests=[request])


def _silence(seconds: float, sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    return np.zeros(int(seconds * sample_rate), dtype=np.float32), sample_rate


@pytest.mark.core_model
@pytest.mark.cpu
class TestRequestParsing:
    @pytest.mark.parametrize(
        "model_config, expected_slots",
        [({}, 32), ({"max_dit_graphs": 1}, 1), ({"max_dit_graphs": 3}, 3), ({"max_dit_graphs": 64}, 64)],
    )
    def test_max_dit_graphs_reaches_lazy_cache(self, build_pipeline, model_config, expected_slots):
        pipeline, _ = build_pipeline(model_config=model_config)
        assert pipeline.cudagraph_wrapper.max_graphs == expected_slots
        assert not pipeline.cudagraph_wrapper._cache

    @pytest.mark.parametrize("max_dit_graphs", [0, -1, True, False, 1.5, "3", None])
    def test_invalid_max_dit_graphs_is_rejected(self, build_pipeline, max_dit_graphs):
        with pytest.raises(ValueError, match="AuK max_dit_graphs must be a positive integer"):
            build_pipeline(model_config={"max_dit_graphs": max_dit_graphs})

    @pytest.mark.parametrize(
        "model_config, expected", [({}, 16), ({"auk_ref_cache_size": 0}, 0), ({"auk_ref_cache_size": 4}, 4)]
    )
    def test_ref_cache_size_is_taken_from_model_config(self, build_pipeline, model_config, expected):
        pipeline, _ = build_pipeline(model_config=model_config)
        assert pipeline._ref_cache_size == expected

    @pytest.mark.parametrize("size", [-1, 1.9, True, False, "4", None])
    def test_invalid_ref_cache_size_is_rejected(self, build_pipeline, size):
        with pytest.raises(ValueError, match="AuK auk_ref_cache_size must be a non-negative integer"):
            build_pipeline(model_config={"auk_ref_cache_size": size})

    def test_dit_stays_in_the_model_dtype_by_default(self, build_pipeline, monkeypatch):
        monkeypatch.setattr(pipeline_auk, "fp8_supported", lambda device: True)
        monkeypatch.setattr(
            pipeline_auk, "quantize_block_linears", lambda dit, **_: pytest.fail("FP8 was not requested")
        )
        pipeline, _ = build_pipeline()
        assert pipeline.dit_fp8 is False

    def test_fp8_quantization_swaps_the_block_linears(self, build_pipeline, monkeypatch):
        swapped = []

        def record(dit, **kwargs) -> int:
            swapped.append(dit)
            return 160

        monkeypatch.setattr(pipeline_auk, "fp8_supported", lambda device: True)
        monkeypatch.setattr(pipeline_auk, "quantize_block_linears", record)
        pipeline, _ = build_pipeline(quantization="fp8")
        assert pipeline.dit_fp8 is True
        assert swapped == [pipeline.dit]

    def test_fp8_quantization_is_skipped_on_an_unsupported_device(self, build_pipeline, monkeypatch):
        monkeypatch.setattr(pipeline_auk, "quantize_block_linears", lambda dit, **_: pytest.fail("no FP8 GEMMs on CPU"))
        pipeline, _ = build_pipeline(quantization="fp8")
        assert pipeline.dit_fp8 is False

    def test_other_quantization_methods_are_rejected(self, build_pipeline):
        with pytest.raises(ValueError, match="AuK supports only 'fp8' quantization"):
            build_pipeline(quantization="int8")

    @pytest.mark.parametrize(
        ("quantization", "expected"),
        [
            ({"dit": {"method": "fp8"}, "vae": None}, True),
            ({"dit": None}, False),
            ({"dit": None, "vae": None}, False),
        ],
    )
    def test_per_component_config_resolves_the_dit_entry(self, build_pipeline, monkeypatch, quantization, expected):
        swapped = []

        def record_quantize(dit, **_):
            swapped.append(dit)
            return 160

        monkeypatch.setattr(pipeline_auk, "fp8_supported", lambda device: True)
        monkeypatch.setattr(pipeline_auk, "quantize_block_linears", record_quantize)
        pipeline, _ = build_pipeline(quantization=quantization)
        assert pipeline.dit_fp8 is expected
        assert swapped == ([pipeline.dit] if expected else [])

    def test_quantizing_a_component_other_than_the_dit_is_rejected(self, build_pipeline):
        with pytest.raises(ValueError, match="AuK quantizes only the DiT"):
            build_pipeline(quantization={"dit": {"method": "fp8"}, "vae": {"method": "fp8"}})

    @pytest.mark.parametrize(
        "quantization",
        [
            # A child-only scope would otherwise quantize nothing.
            {"dit.transformer_blocks.0": {"method": "fp8"}},
            # A null child under an FP8 DiT would otherwise still be quantized.
            {"dit": {"method": "fp8"}, "dit.transformer_blocks.0": None},
            # A different method on a child would otherwise be ignored.
            {"dit": {"method": "fp8"}, "dit.transformer_blocks.0": {"method": "int8"}},
        ],
        ids=["child-only", "child-null", "child-other-method"],
    )
    def test_scopes_below_the_dit_are_rejected(self, build_pipeline, monkeypatch, quantization):
        monkeypatch.setattr(pipeline_auk, "fp8_supported", lambda device: True)
        monkeypatch.setattr(pipeline_auk, "quantize_block_linears", lambda dit, **_: pytest.fail("must not quantize"))
        with pytest.raises(ValueError, match="does not support the sub-scopes"):
            build_pipeline(quantization=quantization)

    def test_ignored_layers_reach_the_fp8_swap(self, build_pipeline, monkeypatch):
        calls = []

        def record_ignored(dit, **kwargs):
            calls.append(kwargs)
            return 159

        monkeypatch.setattr(pipeline_auk, "fp8_supported", lambda device: True)
        monkeypatch.setattr(pipeline_auk, "quantize_block_linears", record_ignored)
        layer = "dit.transformer_blocks.0.attn.to_qkv"
        build_pipeline(quantization={"dit": {"method": "fp8", "ignored_layers": [layer]}, "vae": None})
        assert calls == [{"ignored_layers": [layer], "match_mode": "exact"}]

    @pytest.mark.parametrize(
        ("options", "rejected"),
        [
            ({"activation_scheme": "static"}, "activation_scheme"),
            ({"is_checkpoint_fp8_serialized": True}, "is_checkpoint_fp8_serialized"),
        ],
    )
    def test_fp8_options_the_dit_cannot_honour_are_rejected(self, build_pipeline, options, rejected):
        with pytest.raises(ValueError, match=rejected):
            build_pipeline(quantization={"method": "fp8", **options})

    def test_pipeline_declares_audio_output(self, build_pipeline):
        pipeline, _ = build_pipeline()

        assert pipeline.support_audio_output is True
        assert pipeline.audio_sample_rate == SAMPLE_RATE
        assert pipeline.supports_request_batch is True
        # The warmup request cannot carry an encoder-stage text condition.
        assert pipeline.dummy_run_num_frames == 0

    def test_config_reaches_the_transformer(self, build_pipeline):
        pipeline, _ = build_pipeline()

        assert pipeline.dit.init_kwargs["latent_dim"] == LATENT_DIM
        assert pipeline.dit.init_kwargs["text_hidden_dim"] == TEXT_HIDDEN_DIM
        assert pipeline.dit.init_kwargs["attn_mask_enabled"] is True

    def test_gen_seconds_sets_the_target_length(self, build_pipeline):
        pipeline, calls = build_pipeline()

        outputs = pipeline.forward(_batch(_prompt(audio=_silence(2.0), knobs={"gen_seconds": 6.0}), seed=1))

        assert calls[0]["gen_frames"] == math.ceil(6.0 * SAMPLE_RATE / HOP)
        assert calls[0]["ref"].shape == (1, 100, LATENT_DIM)
        assert calls[0]["ref_mask"].shape == (1, 100)
        assert calls[0]["c_mask"].shape == (1, 8)
        assert calls[0]["sampler"] is pipeline.cudagraph_wrapper
        assert outputs[0].output.shape == (300 * HOP,)
        assert outputs[0].output.dtype is torch.float32

    def test_target_length_falls_back_to_the_source_clip(self, build_pipeline):
        pipeline, calls = build_pipeline()

        pipeline.forward(_batch(_prompt(audio=_silence(2.0), knobs={"gen_seconds": None}), seed=1))

        assert calls[0]["gen_frames"] == 100

    def test_text_only_request_without_a_duration_is_rejected(self, build_pipeline):
        pipeline, calls = build_pipeline()

        with pytest.raises(ValueError, match="gen_seconds"):
            pipeline.forward(_batch(_prompt(knobs={"gen_seconds": None}), seed=1))
        assert calls == []

    def test_text_only_request_gets_an_empty_reference(self, build_pipeline):
        pipeline, calls = build_pipeline()

        pipeline.forward(_batch(_prompt(knobs={"gen_seconds": 3.5}), seed=1))

        assert calls[0]["ref"].shape == (1, 0, LATENT_DIM)
        assert calls[0]["gen_frames"] == 175

    def test_source_clip_is_resampled_to_the_codec_rate(self, build_pipeline):
        pipeline, _ = build_pipeline()

        pipeline.forward(_batch(_prompt(audio=_silence(1.0, 16000), knobs={"gen_seconds": 1.0}), seed=1))

        assert pipeline.vae.encode_calls[0]["samples"] == SAMPLE_RATE

    def test_stereo_source_is_mixed_to_mono(self, build_pipeline):
        pipeline, _ = build_pipeline()
        stereo: Any = np.zeros((2, SAMPLE_RATE), dtype=np.float32)

        pipeline.forward(_batch(_prompt(audio=(stereo, SAMPLE_RATE), knobs={"gen_seconds": 1.0}), seed=1))

        assert pipeline.vae.encode_calls[0]["samples"] == SAMPLE_RATE

    def test_missing_text_condition_is_rejected(self, build_pipeline):
        pipeline, _ = build_pipeline()
        prompt = _prompt(knobs={"gen_seconds": 1.0})
        del prompt["prompt_embeds"]

        with pytest.raises(ValueError, match="prompt_embeds"):
            pipeline.forward(_batch(prompt, seed=1))

    def test_base_variant_uses_the_requested_schedule(self, build_pipeline):
        pipeline, calls = build_pipeline()

        pipeline.forward(
            _batch(
                _prompt(audio=_silence(1.0), knobs={"gen_seconds": 1.0, "sway": -1.0}),
                seed=1,
                num_inference_steps=16,
                guidance_scale=3.0,
            )
        )

        assert calls[0]["nfe"] == 16
        assert calls[0]["cfg_strength"] == 3.0
        assert calls[0]["sway_sampling_coef"] == -1.0
        assert calls[0]["t_grid"] is None

    def test_schedule_defaults_come_from_the_checkpoint(self, build_pipeline):
        pipeline, calls = build_pipeline()

        pipeline.forward(_batch(_prompt(audio=_silence(1.0), knobs={"gen_seconds": 1.0, "sway": None}), seed=1))

        assert calls[0]["nfe"] == 32
        assert calls[0]["cfg_strength"] == 2.0
        assert calls[0]["sway_sampling_coef"] == -1.0

    def test_flash_variant_locks_the_distilled_recipe(self, build_pipeline):
        pipeline, calls = build_pipeline("flash")

        pipeline.forward(
            _batch(
                _prompt(audio=_silence(1.0), knobs={"gen_seconds": 1.0, "sway": -1.0}),
                seed=1,
                num_inference_steps=32,
                guidance_scale=2.0,
            )
        )

        assert calls[0]["nfe"] == 4
        assert calls[0]["cfg_strength"] == 0.0
        assert calls[0]["sway_sampling_coef"] is None
        assert calls[0]["t_grid"] == FLASH_T_GRID

    def test_noise_comes_from_a_seeded_request_generator(self, build_pipeline):
        pipeline, calls = build_pipeline()

        outputs = pipeline.forward(
            _batch(_prompt(knobs={"gen_seconds": 1.0}), seed=0, output_type="latent"),
        )

        expected = torch.randn(1, 50, LATENT_DIM, generator=torch.Generator().manual_seed(0))
        assert torch.equal(outputs[0].output, expected)
        # The global RNG is never seeded on the pipeline's behalf.
        assert calls[0]["seed"] is None
        assert isinstance(calls[0]["generator"], torch.Generator)

    def test_setup_compile_warms_the_decode_buckets_on_the_pipeline_device(self, build_pipeline, mocker):
        pipeline, _ = build_pipeline()
        warmup = mocker.patch.object(pipeline.vae_decode, "warmup")
        regional = mocker.patch.object(pipeline_auk, "regionally_compile")
        mocker.patch.object(pipeline, "_warmup_dit")

        pipeline.setup_compile()

        warmup.assert_called_once_with(pipeline.device, batch_sizes=pipeline._vae_warmup_batches)
        # Regional is the default: the DiT's repeated blocks are compiled.
        regional.assert_called_once_with(pipeline.dit, dynamic=pipeline.od_config.diffusion_compile_dynamic)

    def test_setup_compile_honours_full_dit_granularity(self, build_pipeline, mocker):
        pipeline, _ = build_pipeline()
        pipeline.od_config.diffusion_compile_granularity = "full"
        pipeline.od_config.diffusion_compile_dynamic = False
        mocker.patch.object(pipeline.vae_decode, "warmup")
        mocker.patch.object(pipeline, "_warmup_dit")
        step = mocker.Mock()
        pipeline.dit.step = step
        compile_fn = mocker.patch.object(pipeline_auk.torch, "compile", side_effect=lambda fn, **_: fn)

        pipeline.setup_compile()

        # The samplers call step() directly, so that is what gets compiled.
        compile_fn.assert_called_once_with(step, dynamic=False)

    @pytest.mark.parametrize("loop_graph", [False, True])
    @pytest.mark.parametrize("variant, cfg", [("base", 2.0), ("flash", 0.0)])
    def test_setup_compile_warms_the_dit_graph_buckets(self, build_pipeline, mocker, variant, cfg, loop_graph):
        pipeline, _ = build_pipeline(
            variant,
            model_config={"auk_dit_warmup_nfe": 4, "auk_dit_loop_graph": loop_graph},
        )
        mocker.patch.object(pipeline.vae_decode, "warmup")
        mocker.patch.object(pipeline_auk, "regionally_compile")
        wrapper = mocker.Mock(enabled=True, loop_graph=loop_graph)
        pipeline.cudagraph_wrapper = wrapper

        pipeline.setup_compile()

        calls = wrapper.sample_loop.call_args_list if loop_graph else wrapper.call_args_list
        if loop_graph:
            wrapper.assert_not_called()
        else:
            wrapper.sample_loop.assert_not_called()
        default_len = 33 if loop_graph else 32
        serve_len = 5 if loop_graph else 4
        if variant == "base":
            default = [call for call in calls if call.kwargs["timesteps"].numel() == default_len]
            serving = [call for call in calls if call.kwargs["timesteps"].numel() == serve_len]
            assert [(call.kwargs["x"].shape[1], call.kwargs["ref"].shape[1]) for call in default] == [
                (150, 0),
                (300, 0),
                (600, 0),
                (150, 150),
                (300, 150),
                (600, 150),
            ]
            assert [(call.kwargs["x"].shape[1], call.kwargs["ref"].shape[1]) for call in serving] == [
                (150, 0),
                (300, 0),
                (600, 0),
            ]
            assert all(call.kwargs["x"].shape[0] == 1 for call in calls)
        else:
            assert [(call.kwargs["x"].shape[1], call.kwargs["ref"].shape[1]) for call in calls] == [
                (150, 0),
                (300, 0),
                (600, 0),
                (150, 150),
                (300, 150),
                (600, 150),
            ]
            assert all(call.kwargs["timesteps"].numel() == serve_len for call in calls)
        for call in calls:
            assert call.kwargs["cfg_strength"] == cfg
            assert call.kwargs["text"].shape[-2:] == (96, TEXT_HIDDEN_DIM)

    @pytest.mark.parametrize("model_config, enabled", [({"auk_dit_warmup_frames": []}, True), ({}, False)])
    def test_dit_warmup_can_be_skipped(self, build_pipeline, mocker, model_config, enabled):
        pipeline, _ = build_pipeline(model_config=model_config)
        wrapper = mocker.Mock(enabled=enabled, loop_graph=True)
        pipeline.cudagraph_wrapper = wrapper

        pipeline._warmup_dit()

        wrapper.assert_not_called()
        wrapper.sample_loop.assert_not_called()

    def test_dit_warmup_captures_serving_batch(self, build_pipeline, mocker):
        pipeline, _ = build_pipeline(model_config={"auk_dit_warmup_nfe": 4, "auk_dit_loop_graph": True})
        pipeline._vae_warmup_batches = (1, 8)
        wrapper = mocker.Mock(enabled=True, loop_graph=True)
        pipeline.cudagraph_wrapper = wrapper

        pipeline._warmup_dit()

        big = [call for call in wrapper.sample_loop.call_args_list if call.kwargs["x"].shape[0] == 8]
        assert len(big) == 1
        assert big[0].kwargs["x"].shape[1] == 150
        assert big[0].kwargs["ref"].shape[1] == 0
        assert big[0].kwargs["timesteps"].numel() == 5
        assert big[0].kwargs["text"].shape == (8, 96, TEXT_HIDDEN_DIM)

    def test_auk_dit_loop_graph_defaults_and_validation(self, build_pipeline):
        default_pipeline, _ = build_pipeline()
        assert default_pipeline._dit_loop_graph is False
        assert default_pipeline.cudagraph_wrapper.loop_graph is False

        enabled_pipeline, _ = build_pipeline(model_config={"auk_dit_loop_graph": True})
        assert enabled_pipeline._dit_loop_graph is True
        assert enabled_pipeline.cudagraph_wrapper.loop_graph is True

        with pytest.raises(ValueError, match="auk_dit_loop_graph must be a boolean"):
            build_pipeline(model_config={"auk_dit_loop_graph": "true"})

    def test_latent_output_type_skips_the_decoder(self, build_pipeline):
        pipeline, _ = build_pipeline()

        outputs = pipeline.forward(_batch(_prompt(knobs={"gen_seconds": 1.0}), seed=1, output_type="latent"))

        assert outputs[0].output.shape == (1, 50, LATENT_DIM)
        assert pipeline.vae.decode_calls == 0

    def test_vae_sample_draws_from_the_request_generator(self, build_pipeline):
        pipeline, _ = build_pipeline()

        pipeline.forward(_batch(_prompt(audio=_silence(1.0), knobs={"gen_seconds": 1.0, "vae_sample": True}), seed=1))

        call = pipeline.vae.encode_calls[0]
        assert call["sample"] is True
        assert isinstance(call["generator"], torch.Generator)

    def test_reference_latents_are_cached_by_content(self, build_pipeline):
        pipeline, calls = build_pipeline()
        clip = _silence(1.0)

        for _ in range(3):
            pipeline.forward(_batch(_prompt(audio=clip, knobs={"gen_seconds": 1.0}), seed=1))
        # A different clip is a new entry, the first one still hits.
        other = (np.full_like(clip[0], 0.25), clip[1])
        pipeline.forward(_batch(_prompt(audio=other, knobs={"gen_seconds": 1.0}), seed=1))
        pipeline.forward(_batch(_prompt(audio=clip, knobs={"gen_seconds": 1.0}), seed=1))

        assert len(pipeline.vae.encode_calls) == 2
        assert calls[0]["ref"] is calls[1]["ref"] is calls[4]["ref"]

    def test_posterior_draws_and_disabled_cache_always_encode(self, build_pipeline):
        pipeline, _ = build_pipeline()
        for _ in range(2):
            pipeline.forward(
                _batch(_prompt(audio=_silence(1.0), knobs={"gen_seconds": 1.0, "vae_sample": True}), seed=1)
            )
        assert len(pipeline.vae.encode_calls) == 2

        pipeline, _ = build_pipeline(model_config={"auk_ref_cache_size": 0})
        for _ in range(2):
            pipeline.forward(_batch(_prompt(audio=_silence(1.0), knobs={"gen_seconds": 1.0}), seed=1))
        assert len(pipeline.vae.encode_calls) == 2

    def test_reference_cache_is_bounded(self, build_pipeline):
        pipeline, _ = build_pipeline(model_config={"auk_ref_cache_size": 2})
        for level in (0.1, 0.2, 0.3):
            clip: Any = (np.full(SAMPLE_RATE, level, dtype=np.float32), SAMPLE_RATE)
            pipeline.forward(_batch(_prompt(audio=clip, knobs={"gen_seconds": 1.0}), seed=1))
        assert len(pipeline._ref_cache) == 2

    def test_multiple_requests_per_forward(self, build_pipeline):
        pipeline, _ = build_pipeline()
        batch = _batch(_prompt(knobs={"gen_seconds": 1.0}), seed=1)
        req2 = OmniDiffusionRequest(
            prompt=_prompt(knobs={"gen_seconds": 1.0}),
            sampling_params=OmniDiffusionSamplingParams(seed=2),
            request_id="auk-test-1",
        )
        batch.requests.append(req2)

        outputs = pipeline.forward(batch)
        assert len(outputs) == 2

    def test_batch_groups_schedules_and_preserves_output_order(self, build_pipeline):
        pipeline, calls = build_pipeline()
        requests = [
            _batch(
                _prompt(audio=_silence(ref_seconds) if ref_seconds else None, knobs={"gen_seconds": seconds}),
                seed=seed,
                output_type="latent",
            ).requests[0]
            for seconds, ref_seconds, seed in [(1.0, 0.0, 7), (2.0, 0.5, 11), (1.0, 1.0, 17)]
        ]
        requests[2].prompt["prompt_embeds"] = torch.ones(5, TEXT_HIDDEN_DIM)
        outputs = pipeline.forward(DiffusionRequestBatch(requests))
        assert len(calls) == 2
        assert [call["text"].shape[0] for call in calls] == [2, 1]
        assert calls[0]["c_mask"].sum(dim=1).tolist() == [8, 5]
        assert calls[0]["ref_mask"].sum(dim=1).tolist() == [0, 50]
        for output, (seconds, seed) in zip(outputs, [(1.0, 7), (2.0, 11), (1.0, 17)]):
            expected = torch.randn(
                1, int(seconds * SAMPLE_RATE / HOP), LATENT_DIM, generator=torch.Generator().manual_seed(seed)
            )
            torch.testing.assert_close(output.output, expected, atol=0, rtol=0)
        assert pipeline.vae.decode_calls == 0

    def test_reference_encoding_runs_under_inference_mode(self, build_pipeline, mocker):
        pipeline, _ = build_pipeline()
        encode = pipeline.vae.encode
        states = []

        def record_mode(*args, **kwargs):
            states.append(torch.is_inference_mode_enabled())
            return encode(*args, **kwargs)

        mocker.patch.object(pipeline.vae, "encode", side_effect=record_mode)
        pipeline.forward(_batch(_prompt(audio=_silence(1.0), knobs={"gen_seconds": 1.0}), seed=1))
        assert states == [True]

    def test_mixed_target_lengths_batch_together_and_slice_correctly(self, build_pipeline):
        pipeline, calls = build_pipeline()
        # 2.9s -> round(2.9*50) = 145 frames; 3.1s -> round(3.1*50) = 155 frames
        # Both round up to target_bucket = round_up(..., 32) = 160 frames!
        req1 = _batch(
            _prompt(audio=_silence(0.5), knobs={"gen_seconds": 2.9}),
            seed=7,
            output_type="latent",
        ).requests[0]
        req2 = _batch(
            _prompt(audio=_silence(0.5), knobs={"gen_seconds": 3.1}),
            seed=11,
            output_type="latent",
        ).requests[0]

        outputs = pipeline.forward(DiffusionRequestBatch([req1, req2]))

        # Both should be batched together in a SINGLE sampler call
        assert len(calls) == 1
        assert calls[0]["text"].shape[0] == 2
        assert calls[0]["gen_frames"] == 160  # target_bucket
        assert calls[0]["x_mask"].shape == (2, 160)
        assert calls[0]["x_mask"][0].sum().item() == 145
        assert calls[0]["x_mask"][1].sum().item() == 155

        # Each request must get sliced to its own exact requested frame count
        expected_f1 = int(round(2.9 * SAMPLE_RATE / HOP))  # 145
        expected_f2 = int(round(3.1 * SAMPLE_RATE / HOP))  # 155
        assert outputs[0].output.shape == (1, expected_f1, LATENT_DIM)
        assert outputs[1].output.shape == (1, expected_f2, LATENT_DIM)

        expected_latents1 = torch.randn(1, expected_f1, LATENT_DIM, generator=torch.Generator().manual_seed(7))
        expected_latents2 = torch.randn(1, expected_f2, LATENT_DIM, generator=torch.Generator().manual_seed(11))
        torch.testing.assert_close(outputs[0].output, expected_latents1, atol=0, rtol=0)
        torch.testing.assert_close(outputs[1].output, expected_latents2, atol=0, rtol=0)
        assert calls[0]["noise_frames"] == [expected_f1, expected_f2]

    def test_mixed_target_lengths_preserve_reusable_generator_state(self, build_pipeline):
        pipeline, _ = build_pipeline()

        def make_requests(gen: torch.Generator):
            return [
                OmniDiffusionRequest(
                    prompt=_prompt(audio=_silence(0.5), knobs={"gen_seconds": sec}),
                    sampling_params=OmniDiffusionSamplingParams(generator=gen, output_type="latent"),
                    request_id=f"auk-rng-{idx}",
                )
                for idx, sec in enumerate((2.9, 3.1))
            ]

        serial_gen = torch.Generator().manual_seed(123)
        serial_outputs = [pipeline.forward(DiffusionRequestBatch([r]))[0].output for r in make_requests(serial_gen)]

        batched_gen = torch.Generator().manual_seed(123)
        batched_outputs = [out.output for out in pipeline.forward(DiffusionRequestBatch(make_requests(batched_gen)))]

        for batched, serial in zip(batched_outputs, serial_outputs, strict=True):
            torch.testing.assert_close(batched, serial, atol=0, rtol=0)
        assert torch.equal(batched_gen.get_state(), serial_gen.get_state())

    def test_auk_deploy_config_enables_batching_with_zero_default_wait(self):
        from tests.helpers.stage_config import get_deploy_config_path
        from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
        from vllm_omni.model_executor.models.auk.pipeline import AUK_PIPELINE

        cfg = load_deploy_config(get_deploy_config_path("auk.yaml"))
        assert cfg.stages[0].max_num_seqs == 128
        assert cfg.stages[0].max_num_batched_tokens == 65536
        assert cfg.stages[1].max_num_seqs == 128
        assert "request_batch_max_wait_ms" not in cfg.stages[1].engine_extras

        model_cfg = dict(cfg.stages[1].engine_extras["model_config"])
        assert model_cfg["auk_vae_compile_shapes"] == [160, 320, 640]
        assert model_cfg["auk_vae_max_batch_frames"] == 2560
        assert model_cfg["max_dit_graphs"] == 32
        assert model_cfg["auk_dit_loop_graph"] is True
        assert model_cfg["auk_dit_max_batch_ref_frames"] == 32768
        assert model_cfg["auk_vae_warmup_batches"] == [1, 16]
        assert model_cfg["auk_dit_warmup_batches"] == [1, 64, 128]

        merged = merge_pipeline_deploy(AUK_PIPELINE, cfg)
        assert "request_batch_max_wait_ms" not in merged[1].yaml_engine_args
        merged_model_cfg = dict(merged[1].yaml_engine_args["model_config"])
        for key, value in model_cfg.items():
            assert merged_model_cfg.get(key) == value

    def test_batched_unequal_target_lengths_vae_tail_isolation(self, build_pipeline):
        pipeline, _ = build_pipeline()
        # Record the decoded latents passed into vae_decode
        decode_calls = []
        original_decode = pipeline.vae_decode

        class _RecordDecode:
            pad_for = staticmethod(original_decode.pad_for)

            def __call__(self, latents: torch.Tensor) -> torch.Tensor:
                decode_calls.append(latents.clone())
                return original_decode(latents)

        pipeline.vae_decode = _RecordDecode()
        req1 = _batch(
            _prompt(audio=_silence(0.5), knobs={"gen_seconds": 2.9}),
            seed=7,
            output_type="pt",
        ).requests[0]
        req2 = _batch(
            _prompt(audio=_silence(0.5), knobs={"gen_seconds": 3.1}),
            seed=11,
            output_type="pt",
        ).requests[0]

        outputs = pipeline.forward(DiffusionRequestBatch([req1, req2]))
        assert len(decode_calls) == 1
        decoded_latents = decode_calls[0]
        expected_pad = original_decode.pad_for(decoded_latents.device)
        # target_bucket is 160. Row 0 has 145 valid frames, row 1 has 155 valid frames.
        # Padded frames [145:] in row 0 and [155:] in row 1 must be filled with normalized silence pad_for.
        torch.testing.assert_close(decoded_latents[0, 145:], expected_pad.expand(15, -1))
        torch.testing.assert_close(decoded_latents[1, 155:], expected_pad.expand(5, -1))
        assert len(outputs) == 2
        assert outputs[0].output.shape == (145 * HOP,)
        assert outputs[1].output.shape == (155 * HOP,)

        # Compare batched padded decode against exact-length serial decode: interior samples
        # agree closely while the trailing 480 samples (one upsampler lookahead frame) reflect
        # right-edge replicate padding in the alias-free upsamplers (< 1e-3 on synthetic VAE).
        pipeline.vae_decode = original_decode
        serial1 = pipeline.forward(DiffusionRequestBatch([req1]))[0].output
        serial2 = pipeline.forward(DiffusionRequestBatch([req2]))[0].output
        torch.testing.assert_close(outputs[0].output[:-HOP], serial1[:-HOP], atol=1e-5, rtol=0)
        torch.testing.assert_close(outputs[1].output[:-HOP], serial2[:-HOP], atol=1e-5, rtol=0)
        torch.testing.assert_close(outputs[0].output[-HOP:], serial1[-HOP:], atol=1e-3, rtol=0)
        torch.testing.assert_close(outputs[1].output[-HOP:], serial2[-HOP:], atol=1e-3, rtol=0)

    def test_long_reference_outlier_splits_wave_without_padding_peers(self, build_pipeline, monkeypatch):
        from vllm_omni.diffusion.models.auk import pipeline_auk

        pipeline, _ = build_pipeline(model_config={"auk_dit_max_batch_ref_frames": 32768})
        for bad in (0, -1, True, "32"):
            with pytest.raises(ValueError, match="auk_dit_max_batch_ref_frames must be a positive integer"):
                build_pipeline(model_config={"auk_dit_max_batch_ref_frames": bad})

        # Mock reference encoding and sampler so the 10,000-frame outlier can be tested
        # on CPU without allocating the large ConvPosEmbedding workspace.
        def fake_encode(audio, *, sample=False, generator=None):
            del sample, generator
            frames = int(audio) if isinstance(audio, int) else 0
            return torch.zeros(1, frames, pipeline.latent_dim)

        monkeypatch.setattr(pipeline, "_encode_source", fake_encode)

        recorded_shapes: list[tuple[int, int]] = []

        def fake_sample_latents(dit, *, ref, gen_frames, **kwargs):
            del dit, kwargs
            recorded_shapes.append((ref.shape[0], ref.shape[1]))
            return torch.zeros(ref.shape[0], gen_frames, pipeline.latent_dim)

        monkeypatch.setattr(pipeline_auk, "sample_latents", fake_sample_latents)

        # Put the 10,000-frame outlier first alongside 127 text-only / short-ref peers.
        requests = [_batch(_prompt(audio=10000, knobs={"gen_seconds": 2.0}), seed=0, output_type="latent").requests[0]]
        for idx in range(127):
            ref_len = 0 if idx % 2 == 0 else 150
            requests.append(
                _batch(_prompt(audio=ref_len, knobs={"gen_seconds": 2.0}), seed=idx + 1, output_type="latent").requests[
                    0
                ]
            )

        outputs = pipeline.forward(DiffusionRequestBatch(requests))
        assert len(outputs) == 128
        # Short/text-only peers stay together in one wave padded only to 150;
        # the 10,000-frame outlier runs isolated in its own singleton wave.
        assert recorded_shapes == [(127, 150), (1, 10000)]

        # When items share one Generator, wave splitting preserves request order.
        recorded_shapes.clear()
        shared_reqs = [
            _batch(_prompt(audio=ref_len, knobs={"gen_seconds": 2.0}), seed=None, output_type="latent").requests[0]
            for ref_len in (150, 20000, 150)
        ]
        for r in shared_reqs:
            r.sampling_params.seed = None
        shared_gen = torch.Generator().manual_seed(99)
        monkeypatch.setattr(pipeline, "_resolve_generator", lambda _sp: shared_gen)
        pipeline.forward(DiffusionRequestBatch(shared_reqs))
        assert recorded_shapes == [(1, 150), (1, 20000), (1, 150)]

    def test_ref_budget_uses_actual_graph_bucket_geometry(self, build_pipeline, monkeypatch):
        from vllm_omni.diffusion.models.auk import pipeline_auk

        def run_wave(
            ref_lengths: list[int],
            *,
            loop_graph: bool,
            enforce_eager: bool = False,
            budget: int = 32768,
        ) -> list[tuple[int, int]]:
            pipeline, _ = build_pipeline(
                enforce_eager=enforce_eager,
                model_config={
                    "auk_dit_loop_graph": loop_graph,
                    "auk_dit_max_batch_ref_frames": budget,
                },
            )

            def fake_encode(audio, *, sample=False, generator=None):
                del sample, generator
                frames = int(audio) if isinstance(audio, int) else 0
                return torch.zeros(1, frames, pipeline.latent_dim)

            recorded_shapes: list[tuple[int, int]] = []

            def fake_sample_latents(dit, *, ref, gen_frames, **kwargs):
                del dit, kwargs
                recorded_shapes.append((ref.shape[0], ref.shape[1]))
                return torch.zeros(ref.shape[0], gen_frames, pipeline.latent_dim)

            monkeypatch.setattr(pipeline, "_encode_source", fake_encode)
            monkeypatch.setattr(pipeline_auk, "sample_latents", fake_sample_latents)

            requests = [
                _batch(_prompt(audio=ref_len, knobs={"gen_seconds": 2.0}), seed=idx, output_type="latent").requests[0]
                for idx, ref_len in enumerate(ref_lengths)
            ]
            outputs = pipeline.forward(DiffusionRequestBatch(requests))
            assert len(outputs) == len(ref_lengths)
            return recorded_shapes

        # 65 x 500 = 32,500 <= 32,768 raw, but loop-graph rounds B=65 -> 128
        # (128 x 500 = 64,000 > 32,768), so the splitter must break at B=64.
        assert run_wave([500] * 65, loop_graph=True) == [(64, 500), (1, 500)]

        # 64 x 501 = 32,064 <= 32,768 raw, but _REF_ALIGNMENT=50 rounds 501 -> 550
        # (64 x 550 = 35,200 > 32,768), so the splitter breaks at B=32 (32 x 550 = 17,600).
        assert run_wave([501] * 64, loop_graph=True) == [(32, 501), (32, 501)]

        # 127 x 150 + 1 x 10,000 still keeps the 127 peers together because
        # batch_bucket(127)=128 and round_up(150, 50)=150 -> 128 x 150 = 19,200 <= 32,768.
        mixed_128 = [10000] + [0 if idx % 2 == 0 else 150 for idx in range(127)]
        assert run_wave(mixed_128, loop_graph=True) == [(127, 150), (1, 10000)]

        # Without loop-graph batch rounding (single-step graph), B=65 is not padded to 128
        # and round_up(500, 50) == 500, so 65 x 500 = 32,500 stays in one wave.
        assert run_wave([500] * 65, loop_graph=False) == [(65, 500)]
        # Under enforce_eager, neither batch nor ref alignment applies.
        assert run_wave([501] * 64, loop_graph=True, enforce_eager=True) == [(64, 501)]

    def test_unseeded_multi_schedule_preserves_request_order_rng(self, build_pipeline):
        pipeline, _ = build_pipeline()

        def make_requests():
            reqs = [
                _batch(
                    _prompt(audio=_silence(0.5), knobs={"gen_seconds": seconds, "vae_sample": vae_sample}),
                    seed=None,
                    output_type="latent",
                ).requests[0]
                for seconds, vae_sample in [(1.0, True), (2.0, False), (1.0, True)]
            ]
            # Clear the random seed auto-assigned by OmniDiffusionRequest so
            # pipeline._resolve_generator exercises the unseeded fallback.
            for req in reqs:
                req.sampling_params.seed = None
            return reqs

        torch.manual_seed(1234)
        serial_outputs = [pipeline.forward(DiffusionRequestBatch([req]))[0].output for req in make_requests()]

        torch.manual_seed(1234)
        batched_outputs = [out.output for out in pipeline.forward(DiffusionRequestBatch(make_requests()))]

        for batched, serial in zip(batched_outputs, serial_outputs, strict=True):
            torch.testing.assert_close(batched, serial, atol=0, rtol=0)

    def test_interleaved_shared_generator_preserves_request_order(self, build_pipeline):
        # Verify interleaved requests sharing one Generator flush to keep exact
        # RNG draw order, whereas distinct per-request generators still batch
        # across interleaved schedule keys.
        pipeline, calls = build_pipeline()

        def make_shared_requests(seed: int):
            shared_gen = torch.Generator(device="cpu").manual_seed(seed)
            reqs = [
                _batch(
                    _prompt(audio=_silence(0.5), knobs={"gen_seconds": seconds}),
                    seed=None,
                    output_type="latent",
                ).requests[0]
                for seconds in (2.9, 3.5, 3.1)
            ]
            for req in reqs:
                req.sampling_params.generator = shared_gen
            return reqs, shared_gen

        serial_reqs, serial_gen = make_shared_requests(42)
        serial_outputs = [pipeline.forward(DiffusionRequestBatch([req]))[0].output for req in serial_reqs]

        calls.clear()
        batched_reqs, batched_gen = make_shared_requests(42)
        batched_outputs = [out.output for out in pipeline.forward(DiffusionRequestBatch(batched_reqs))]

        assert len(calls) == 3
        for batched, serial in zip(batched_outputs, serial_outputs, strict=True):
            torch.testing.assert_close(batched, serial, atol=0, rtol=0)
        assert torch.equal(batched_gen.get_state(), serial_gen.get_state())

        calls.clear()
        distinct_reqs = [
            _batch(
                _prompt(audio=_silence(0.5), knobs={"gen_seconds": seconds}),
                seed=seed,
                output_type="latent",
            ).requests[0]
            for seconds, seed in zip((2.9, 3.5, 3.1), (7, 11, 13), strict=True)
        ]
        pipeline.forward(DiffusionRequestBatch(distinct_reqs))
        assert len(calls) == 2
        assert [call["text"].shape[0] for call in calls] == [2, 1]

    @pytest.mark.asyncio
    async def test_mid_forward_abort_completes_survivor_and_skips_preaborted_capture(
        self, build_pipeline, monkeypatch, mocker
    ):
        import asyncio
        import queue
        import threading
        from types import SimpleNamespace
        from unittest.mock import Mock

        from vllm_omni.diffusion.data import DiffusionRequestAbortedError
        from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
        from vllm_omni.diffusion.sched import RequestScheduler
        from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput

        pipeline, _calls = build_pipeline(model_config={"auk_dit_loop_graph": True})
        loop = asyncio.get_running_loop()
        od_config = OmniDiffusionConfig(
            model=pipeline.od_config.model,
            model_class_name="AuKPipeline",
            max_num_seqs=4,
            request_batch_max_wait_ms=0.0,
            diffusion_attention_schedule=None,
        )
        scheduler = RequestScheduler()
        scheduler.initialize(od_config)

        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine.od_config = od_config
        engine.scheduler = scheduler
        engine.step_execution = False
        engine.supports_request_batch = True
        engine.execution_mode = DiffusionExecutionMode.REQUEST_BATCH
        engine._request_cancellations = None
        engine._supports_pre_tokenized_prompt_ids = False
        engine._diffusion_kv_profile_limits = None
        engine.pre_process_func = None
        engine.post_process_func = None
        engine._post_process_accepts_sampling_params = False
        engine.prefix_cache_func = None
        engine._request_chunk_states = {}
        engine._streaming_playback = {}
        engine.executor = SimpleNamespace(drop_output=Mock(), shutdown=Mock())
        engine._rpc_lock = threading.RLock()
        engine._cv = threading.Condition(engine._rpc_lock)
        engine._out_streams = {}
        engine._unclaimed_async_outputs = {}
        engine._shutdown_output_futures = {}
        engine._closed = False
        engine._shutting_down = False
        engine._shutdown_complete = False
        engine.abort_queue = queue.Queue()
        engine._rpc_queue = queue.Queue()
        engine._scheduling_paused = True
        engine.main_loop = loop
        engine.stop_event = threading.Event()

        in_forward = threading.Event()
        release_forward = threading.Event()
        original_sample = pipeline_auk.sample_latents

        def blocking_sample(*args, **kwargs):
            in_forward.set()
            assert release_forward.wait(timeout=5.0)
            return original_sample(*args, **kwargs)

        monkeypatch.setattr(pipeline_auk, "sample_latents", blocking_sample)

        forward_waves: list[list[str]] = []

        def execute_batch(sched_output):
            reqs = [nr.req for nr in sched_output.scheduled_new_reqs]
            forward_waves.append([r.request_id for r in reqs])
            outs = pipeline.forward(DiffusionRequestBatch(reqs))
            return BatchRunnerOutput.from_list(
                [
                    RunnerOutput(request_id=req.request_id, step_index=None, finished=True, result=out)
                    for req, out in zip(reqs, outs, strict=True)
                ]
            )

        engine.execute_fn = execute_batch
        engine._loop_started = True
        engine.worker_thread = threading.Thread(target=engine._busy_loop, daemon=True)
        engine.worker_thread.start()
        try:
            req_keep = OmniDiffusionRequest(
                prompt=_prompt(knobs={"gen_seconds": 1.0}),
                sampling_params=OmniDiffusionSamplingParams(seed=7, output_type="latent"),
                request_id="req-keep",
            )
            req_abort = OmniDiffusionRequest(
                prompt=_prompt(knobs={"gen_seconds": 1.0}),
                sampling_params=OmniDiffusionSamplingParams(seed=11, output_type="latent"),
                request_id="req-abort",
            )
            stream_keep = engine.async_add_req_and_stream_response(req_keep)
            stream_abort = engine.async_add_req_and_stream_response(req_abort)

            with engine._cv:
                engine._scheduling_paused = False
                engine._cv.notify_all()

            assert await asyncio.to_thread(in_forward.wait, 5.0)
            engine.abort("req-abort")
            release_forward.set()

            out_keep = await anext(stream_keep)
            out_abort = await anext(stream_abort)
            with pytest.raises(StopAsyncIteration):
                await anext(stream_keep)
            with pytest.raises(StopAsyncIteration):
                await anext(stream_abort)

            assert forward_waves == [["req-keep", "req-abort"]]
            assert not out_keep.aborted
            expected_keep = torch.randn(1, 50, LATENT_DIM, generator=torch.Generator().manual_seed(7))
            torch.testing.assert_close(out_keep.output, expected_keep, atol=0, rtol=0)

            assert out_abort.aborted is True
            assert out_abort.output is None
            with pytest.raises(DiffusionRequestAbortedError):
                engine.postprocess_output(req_abort, out_abort)

            pipeline.cudagraph_wrapper.enabled = True
            capture_spy = mocker.patch.object(pipeline.cudagraph_wrapper, "_capture_loop")
            sample_spy = mocker.spy(pipeline.cudagraph_wrapper, "sample_loop")

            with engine._cv:
                engine._scheduling_paused = True

            req_preaborted = OmniDiffusionRequest(
                prompt=_prompt(knobs={"gen_seconds": 1.0}),
                sampling_params=OmniDiffusionSamplingParams(seed=13, output_type="latent"),
                request_id="req-preaborted",
            )
            stream_preaborted = engine.async_add_req_and_stream_response(req_preaborted)
            engine.abort("req-preaborted")

            with engine._cv:
                engine._scheduling_paused = False
                engine._cv.notify_all()

            out_pre = await anext(stream_preaborted)
            with pytest.raises(StopAsyncIteration):
                await anext(stream_preaborted)

            assert out_pre.aborted is True
            assert out_pre.output is None
            with pytest.raises(DiffusionRequestAbortedError):
                engine.postprocess_output(req_preaborted, out_pre)
            assert len(forward_waves) == 1
            sample_spy.assert_not_called()
            capture_spy.assert_not_called()
        finally:
            release_forward.set()
            engine.close()

    def test_unmasked_checkpoint_runs_exact_shape_serial_waves(self, build_pipeline):
        pipeline, calls = build_pipeline()
        pipeline.dit.attn_mask_enabled = False
        req1 = OmniDiffusionRequest(
            prompt=_prompt(tokens=4, knobs={"gen_seconds": 3.0}),
            sampling_params=OmniDiffusionSamplingParams(seed=7, output_type="latent"),
            request_id="unmasked-0",
        )
        req2 = OmniDiffusionRequest(
            prompt=_prompt(tokens=7, knobs={"gen_seconds": 3.0}),
            sampling_params=OmniDiffusionSamplingParams(seed=11, output_type="latent"),
            request_id="unmasked-1",
        )

        outputs = pipeline.forward(DiffusionRequestBatch([req1, req2]))

        assert len(outputs) == 2
        assert len(calls) == 2
        assert calls[0]["gen_frames"] == 150
        assert calls[1]["gen_frames"] == 150
        assert calls[0]["text"].shape == (1, 4, TEXT_HIDDEN_DIM)
        assert calls[1]["text"].shape == (1, 7, TEXT_HIDDEN_DIM)
        assert calls[0]["x_mask"] is None
        assert calls[1]["x_mask"] is None
        assert calls[0]["noise_frames"] is None
        assert calls[1]["noise_frames"] is None


def _reference_audio_path(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        for item in message.get("content") or ():
            if isinstance(item, dict) and item.get("type") == "audio":
                path = item.get("audio") or item.get("audio_url")
                if path:
                    return str(path)
    raise AssertionError("the saved reference case carries no source clip")


def _log_mel_distance(left: torch.Tensor, right: torch.Tensor, sample_rate: int) -> float:
    """Mean absolute log-mel difference between two mono waveforms."""

    mel = torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate, n_fft=1024, hop_length=256, n_mels=80)
    length = min(left.shape[-1], right.shape[-1])
    spectra = [torch.log(mel(wav[..., :length].float()) + 1e-5) for wav in (left, right)]
    return float((spectra[0] - spectra[1]).abs().mean())


@pytest.mark.local_model
@pytest.mark.diffusion
@pytest.mark.skipif(
    not (IS_ASSEMBLED and PARITY_REF),
    reason="needs AUK_PARITY_REF and AUK_OMNI_CKPT_DIR pointing at an assembled checkpoint directory",
)
def test_zero_shot_tts_tracks_the_upstream_reference():
    """Replay the saved zero-shot TTS case and report the distances."""

    assert PARITY_REF is not None
    parity_dir = Path(PARITY_REF)
    fusion_dir = Path(os.environ.get("AUK_FUSION_REF") or parity_dir.parent.parent / "fusion_ref")
    reference = torch.load(parity_dir / "zs_tts_en.pt", map_location="cpu", weights_only=False)
    fusion = torch.load(fusion_dir / "zs_tts_audio.pt", map_location="cpu", weights_only=False)

    # soundfile rather than torchaudio.load: the repo's test convention, and
    # torchaudio's decoder needs an ffmpeg the port environment does not have.
    samples, source_rate = sf.read(_reference_audio_path(reference["messages"]), dtype="float32", always_2d=True)
    source = torch.from_numpy(samples).transpose(0, 1)
    knobs = {"gen_seconds": reference["gen_seconds"], "sway": -1.0, "t_grid": None, "vae_sample": False}
    prompt = {
        "prompt": "",
        # The encoder stage emits bf16; the saved fusion is an fp32 forward.
        "prompt_embeds": fusion["fused"].to(torch.bfloat16),
        "multi_modal_data": {"audio": (source, int(source_rate))},
        "additional_information": {"auk": knobs},
    }
    od_config = OmniDiffusionConfig(model=CKPT_DIR, dtype=torch.bfloat16, model_class_name="AuKPipeline")
    pipeline = AuKPipeline(od_config=od_config)

    def run(output_type: str) -> torch.Tensor:
        batch = _batch(
            dict(prompt),
            seed=reference["seed"],
            num_inference_steps=32,
            guidance_scale=2.0,
            output_type=output_type,
        )
        return pipeline.forward(batch)[0].output

    # Two deterministic runs: the ODE is seeded, so the latents belong to the
    # waveform even though the decode happens in the second call.
    latents = run("latent")
    waveform = run("pt")

    ref_frames = int(reference["ref_latent_lens"][0])
    expected = reference["generated"][:, ref_frames:, :].float()
    assert latents.shape == expected.shape
    assert torch.isfinite(latents).all()
    assert torch.isfinite(waveform).all()
    assert waveform.shape[-1] == expected.shape[1] * HOP

    cosine = F.cosine_similarity(latents[0], expected[0], dim=-1)
    metrics = {
        "gen_frames": int(expected.shape[1]),
        "ref_frames": ref_frames,
        "latent_mse": float(torch.mean((latents - expected) ** 2)),
        "latent_relative_mse": float(torch.mean((latents - expected) ** 2) / expected.var()),
        "frame_cosine_mean": float(cosine.mean()),
        "frame_cosine_min": float(cosine.min()),
        "log_mel_distance": _log_mel_distance(waveform, reference["audio"].reshape(-1), int(reference["sr"])),
        "rms_port": float(waveform.pow(2).mean().sqrt()),
        "rms_reference": float(reference["audio"].reshape(-1).pow(2).mean().sqrt()),
    }
    print("\nAuK zero-shot TTS parity:", json.dumps(metrics, indent=1))

    assert metrics["frame_cosine_mean"] > PARITY_MIN_FRAME_COSINE
    assert metrics["latent_relative_mse"] < PARITY_MAX_RELATIVE_MSE
    assert metrics["log_mel_distance"] < PARITY_MAX_MEL_DISTANCE
