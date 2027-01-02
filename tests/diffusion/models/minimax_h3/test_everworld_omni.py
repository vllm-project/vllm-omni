# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for EverWorld-Omni 1.0 (Base and 6-step Turbo) MiniMax-H3 support."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.cache.cachedit import RequestScopedCacheDiTRuntime
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3_pipe_mod
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import minimax_h3_denoise_loop
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTArchConfig
from vllm_omni.diffusion.models.minimax_h3.pika import PikaNoise
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
    MiniMaxH3Pipeline,
    _is_diffusers_transformer_config,
    _resolve_minimax_h3_model_root,
    _resolve_modular_checkpoint_release,
)
from vllm_omni.diffusion.models.minimax_h3.quality_policy import MiniMaxH3QualityPolicy
from vllm_omni.diffusion.sampler import RENOISE_SAMPLER
from vllm_omni.diffusion.sched.sigma_schedule import DMD2SigmaSchedule
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.minimax_h3 import checkpoint as h3_ckpt
from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderConditioning

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _everworld_model_index(
    repo_id: str,
    *,
    extra_minimax_h3: dict[str, object] | None = None,
    transformer_subfolder: str = "transformer",
    transformer_repo: str | None = None,
    transformer_revision: str | None = None,
    transformer_ref_subfolder: str | None = None,
    transformer_ref_repo: str | None = None,
    transformer_ref_revision: str | None = None,
    text_encoder_repo: str = h3_ckpt.FASTH3_BASE_MODEL,
    text_encoder_revision: str | None = None,
    text_encoder_subfolder: str = "text_encoder",
    tokenizer_subfolder: str = "tokenizer",
    processor_subfolder: str = "processor",
    vae_repo: str = h3_ckpt.FASTH3_BASE_MODEL,
    vae_revision: str | None = None,
    vae_subfolder: str = "vae",
    audio_vae_subfolder: str = "audio_vae",
) -> dict[str, object]:
    def _spec(repo: str, subfolder: str, revision: str | None = None) -> dict[str, object]:
        spec: dict[str, object] = {"pretrained_model_name_or_path": repo, "subfolder": subfolder}
        if revision is not None:
            spec["revision"] = revision
        return spec

    tf_repo = transformer_repo or repo_id
    ref_repo = transformer_ref_repo or tf_repo
    ref_subfolder = transformer_ref_subfolder or transformer_subfolder
    index: dict[str, object] = {
        "_class_name": "MiniMaxH3ModularPipeline",
        "_blocks_class_name": "MiniMaxH3Blocks",
        "text_encoder": [
            "transformers",
            "Qwen3VLForConditionalGeneration",
            _spec(text_encoder_repo, text_encoder_subfolder, text_encoder_revision),
        ],
        "tokenizer": [
            "transformers",
            "Qwen2TokenizerFast",
            _spec(text_encoder_repo, tokenizer_subfolder, text_encoder_revision),
        ],
        "processor": [
            "transformers",
            "Qwen3VLProcessor",
            _spec(text_encoder_repo, processor_subfolder, text_encoder_revision),
        ],
        "vae": [
            "diffusers",
            "AutoencoderKL",
            _spec(vae_repo, vae_subfolder, vae_revision),
        ],
        "audio_vae": [
            "diffusers",
            "AutoencoderKL",
            _spec(vae_repo, audio_vae_subfolder, vae_revision),
        ],
        "transformer": [
            "diffusers",
            "MiniMaxH3Transformer3DModel",
            _spec(tf_repo, transformer_subfolder, transformer_revision),
        ],
        "transformer_ref": [
            "diffusers",
            "MiniMaxH3Transformer3DModel",
            _spec(ref_repo, ref_subfolder, transformer_ref_revision),
        ],
    }
    if extra_minimax_h3 is not None:
        index["_minimax_h3"] = extra_minimax_h3
    return index


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_everworld_snapshot(
    root: Path,
    *,
    repo_id: str,
    turbo: bool,
    extra_minimax_h3: dict[str, object] | None = None,
    with_local_vaes: bool = False,
    transformer_subfolder: str = "transformer",
    index_override: dict[str, object] | None = None,
) -> Path:
    index = index_override or _everworld_model_index(
        repo_id,
        extra_minimax_h3=extra_minimax_h3,
        transformer_subfolder=transformer_subfolder,
    )
    _write_json(root / "model_index.json", index)
    _write_json(root / "modular_model_index.json", index)
    _write_json(root / transformer_subfolder / "config.json", {"_class_name": "MiniMaxH3Transformer3DModel"})
    video_sched: dict[str, object] = {"shift": 12.0}
    audio_sched: dict[str, object] = {"shift": 3.0}
    if turbo:
        video_sched.update({"stochastic_sampling": True, "shift_provided_sigmas": True})
        audio_sched.update({"stochastic_sampling": True, "shift_provided_sigmas": True})
    _write_json(root / "scheduler" / "scheduler_config.json", video_sched)
    _write_json(root / "audio_scheduler" / "scheduler_config.json", audio_sched)
    if with_local_vaes:
        (root / "video_vae").mkdir(parents=True, exist_ok=True)
        (root / "audio_vae").mkdir(parents=True, exist_ok=True)
    return root


def _patch_pipeline_consumers(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    captured: dict[str, list[Any]] = {
        "dit": [],
        "text_encoder": [],
        "video_vae": [],
        "audio_vae": [],
        "tokenizer": [],
        "processor": [],
    }

    class _FakeDiT(nn.Module):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            self.arch = MiniMaxH3DiTArchConfig()
            captured["dit"].append({"args": args, "kwargs": dict(kwargs)})

    class _FakeEncoder(nn.Module):
        def __init__(self, model_path: str, **kwargs: Any) -> None:
            super().__init__()
            captured["text_encoder"].append(model_path)

    class _FakeVideoVAE(nn.Module):
        def __init__(self, model_path: str, **kwargs: Any) -> None:
            super().__init__()
            captured["video_vae"].append(model_path)

    class _FakeAudioVAE(nn.Module):
        def __init__(self, model_path: str, **kwargs: Any) -> None:
            super().__init__()
            captured["audio_vae"].append(model_path)

    monkeypatch.setattr(h3_pipe_mod, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(h3_pipe_mod, "MiniMaxH3DiTModel", _FakeDiT)
    monkeypatch.setattr(h3_pipe_mod, "MiniMaxH3Qwen3VLEncoder", _FakeEncoder)
    monkeypatch.setattr(h3_pipe_mod, "MiniMaxH3VideoVAE", _FakeVideoVAE)
    monkeypatch.setattr(h3_pipe_mod, "MiniMaxH3AudioVAE", _FakeAudioVAE)

    def _fake_tokenizer(path: str, **kwargs: Any) -> object:
        captured["tokenizer"].append((path, dict(kwargs)))
        return object()

    def _fake_processor(path: str, **kwargs: Any) -> object:
        captured["processor"].append((path, dict(kwargs)))
        return object()

    monkeypatch.setattr(h3_pipe_mod.Qwen2TokenizerFast, "from_pretrained", staticmethod(_fake_tokenizer))
    monkeypatch.setattr(h3_pipe_mod.Qwen3VLProcessor, "from_pretrained", staticmethod(_fake_processor))
    return captured


class _ZeroVelocityDiT(nn.Module):
    """Minimal CPU stand-in for MiniMaxH3DiTModel returning zero velocity on packed rows."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[int, int]] = []

    def forward(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        img_info = kwargs["img_pos_for_infer_output_info"]
        audio_info = kwargs["audio_pos_info"]
        img_pos = img_info["position_ids"] if isinstance(img_info, dict) else img_info.position_ids
        audio_pos = audio_info["position_ids"] if isinstance(audio_info, dict) else audio_info.position_ids
        n_video = int(img_pos.numel())
        n_audio = int(audio_pos.numel())
        device = kwargs["x"].device
        self.calls.append((n_video, n_audio))
        return (
            torch.zeros(n_video, 96, dtype=torch.float32, device=device),
            torch.zeros(n_audio, 32, dtype=torch.float32, device=device),
        )


def _make_stub_pipeline(
    *,
    partition: str = "fl2va",
    supported_tasks: frozenset[str] = frozenset({"t2va", "fl2va", "ref2va"}),
    base_schedule: DMD2SigmaSchedule | None = None,
    stochastic_sampling: bool = False,
    with_ref_transformer: bool = False,
) -> MiniMaxH3Pipeline:
    pipe = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.od_config = OmniDiffusionConfig(model=h3_ckpt.EVERWORLD_OMNI_TURBO_MODEL_ID)
    pipe.partition = partition
    pipe.supported_tasks = supported_tasks
    pipe.default_video_shift = 12.0
    pipe.default_audio_shift = 3.0
    pipe._pika_spec = None
    pipe._fasth3 = None
    pipe._fasth3_checkpoint = None
    pipe._vdn = None
    pipe._regenerate = None
    pipe._turbo_lora_specs = {}
    pipe._native_lora_specs = {}
    pipe._base_schedule_by_partition = {partition: base_schedule}
    pipe._stochastic_sampling_by_partition = {partition: stochastic_sampling}
    pipe._fixed_startup_lora = None
    pipe._lora_manager_ref = None
    pipe._dit_rank = 0
    pipe.controlnet = None
    pipe.latent_upscaler = None
    pipe.load_text_encoder = True
    pipe._quality_policy = MiniMaxH3QualityPolicy(pipe.od_config)
    pipe._cache_dit_runtime = RequestScopedCacheDiTRuntime(pipe)
    pipe.transformer = _ZeroVelocityDiT()  # type: ignore[assignment]
    if with_ref_transformer:
        pipe.transformers_ref = _ZeroVelocityDiT()  # type: ignore[assignment]
    return pipe


@pytest.mark.parametrize(
    "repo_id",
    [
        "EverWorld/EverWorld-Omni-1.0",
        h3_ckpt.EVERWORLD_OMNI_TURBO_MODEL_ID,
    ],
)
def test_everworld_hub_models_recognized_as_modular_not_fasth3(
    monkeypatch: pytest.MonkeyPatch,
    repo_id: str,
) -> None:
    monkeypatch.setattr(
        h3_ckpt,
        "get_diffusion_model_index",
        lambda model, revision=None: _everworld_model_index(model),
    )

    assert h3_ckpt.is_minimax_h3_modular(repo_id) is True
    assert h3_ckpt.is_fasth3_modular(repo_id) is False


def test_native_hub_and_mirror_remain_non_modular(monkeypatch: pytest.MonkeyPatch) -> None:
    mirror_index = _everworld_model_index(h3_ckpt.FASTH3_BASE_MODEL)
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: mirror_index)

    assert h3_ckpt.is_minimax_h3_modular(h3_ckpt.FASTH3_BASE_MODEL) is False
    assert h3_ckpt.is_minimax_h3_modular("some-org/MiniMax-H3-mirror") is False


@pytest.mark.parametrize("path_str", ["/unused/FL2VA", "./missing/model", "a/b/c"])
def test_nonexistent_local_paths_do_not_query_hub(monkeypatch: pytest.MonkeyPatch, path_str: str) -> None:
    def fail_hub(_model: str, revision: str | None = None) -> dict[str, object]:
        raise AssertionError(f"unexpected Hub lookup for local path {path_str!r}")

    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", fail_hub)

    assert h3_ckpt.is_minimax_h3_modular(path_str) is False
    assert h3_ckpt.read_minimax_h3_modular_index(path_str) == {}


def test_local_everworld_vs_partitioned_classification(tmp_path: Path) -> None:
    modular_dir = _write_everworld_snapshot(
        tmp_path / "everworld-modular",
        repo_id=h3_ckpt.EVERWORLD_OMNI_TURBO_MODEL_ID,
        turbo=True,
    )
    assert h3_ckpt.is_minimax_h3_modular(str(modular_dir)) is True
    assert h3_ckpt.is_fasth3_modular(str(modular_dir)) is False

    (modular_dir / "modular_model_index.json").unlink()
    assert h3_ckpt.is_minimax_h3_modular(str(modular_dir)) is True

    partitioned = tmp_path / "everworld-partitioned"
    _write_json(
        partitioned / "FL2VA" / "model_index.json",
        {"_class_name": "MiniMaxH3Pipeline", "_minimax_h3": {"partition": "fl2va"}},
    )
    _write_json(partitioned / "modular_model_index.json", _everworld_model_index(h3_ckpt.EVERWORLD_OMNI_TURBO_MODEL_ID))
    assert h3_ckpt.is_minimax_h3_modular(str(partitioned)) is False


def test_everworld_hub_diffusion_download_patterns_omit_external_text_encoder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = h3_ckpt.EVERWORLD_OMNI_TURBO_MODEL_ID
    monkeypatch.setattr(
        h3_ckpt,
        "get_diffusion_model_index",
        lambda model, revision=None: _everworld_model_index(model),
    )
    downloads: list[tuple[str, list[str]]] = []

    def fake_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, revision, require_all
        downloads.append((model_name_or_path, list(allow_patterns)))
        return str(tmp_path)

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fake_download)

    resolved = _resolve_minimax_h3_model_root(repo_id, None, "combined", load_text_encoder=True)

    assert resolved == tmp_path
    assert len(downloads) == 1
    model_name, patterns = downloads[0]
    assert model_name == repo_id
    assert patterns == [
        "model_index.json",
        "modular_model_index.json",
        "scheduler/**",
        "audio_scheduler/**",
        "transformer/**",
    ]
    assert "text_encoder/**" not in patterns


def test_modular_download_patterns_include_local_text_encoder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = "SomeOrg/SelfHosted-TE-Omni"
    index = _everworld_model_index(repo_id, text_encoder_repo=repo_id)
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: index)
    downloads: list[list[str]] = []

    def fake_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del model_name_or_path, cache_dir, revision, require_all
        downloads.append(list(allow_patterns))
        return str(tmp_path)

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fake_download)

    _resolve_minimax_h3_model_root(repo_id, None, "combined", load_text_encoder=True)

    assert len(downloads) == 1
    assert {"text_encoder/**", "tokenizer/**", "processor/**"}.issubset(downloads[0])


def test_everworld_encoder_root_resolves_from_shared_base_repo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = h3_ckpt.EVERWORLD_OMNI_TURBO_MODEL_ID
    monkeypatch.setattr(
        h3_ckpt,
        "get_diffusion_model_index",
        lambda model, revision=None: _everworld_model_index(model),
    )
    base_snapshot = tmp_path / "minimax-h3-base"
    downloads: list[tuple[str, list[str]]] = []

    def fake_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, revision, require_all
        downloads.append((model_name_or_path, list(allow_patterns)))
        return str(base_snapshot)

    monkeypatch.setattr(h3_ckpt, "download_weights_from_hf_specific", fake_download)

    encoder_root = h3_ckpt.resolve_minimax_h3_encoder_model_root(repo_id, None, "auto")

    assert encoder_root == str(base_snapshot / "FL2VA" / "text_encoder")
    assert downloads == [(h3_ckpt.FASTH3_BASE_MODEL, h3_ckpt.MINIMAX_H3_ENCODER_DOWNLOAD_PATTERNS["fl2va"])]


def test_is_diffusers_transformer_config_detection(tmp_path: Path) -> None:
    diffusers_dir = tmp_path / "diffusers"
    _write_json(diffusers_dir / "config.json", {"_class_name": "MiniMaxH3Transformer3DModel"})
    assert _is_diffusers_transformer_config(diffusers_dir) is True

    native_dir = tmp_path / "native"
    _write_json(native_dir / "config.json", {"hidden_size": 5376})
    assert _is_diffusers_transformer_config(native_dir) is False

    assert _is_diffusers_transformer_config(tmp_path / "missing") is False


def test_resolve_modular_release_everworld_turbo_downloads_shared_base(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot = _write_everworld_snapshot(
        tmp_path / "everworld-turbo",
        repo_id=h3_ckpt.EVERWORLD_OMNI_TURBO_MODEL_ID,
        turbo=True,
    )
    base_snapshot = tmp_path / "base-snapshot"
    downloads: list[tuple[str, list[str]]] = []

    def fake_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, revision, require_all
        downloads.append((model_name_or_path, list(allow_patterns)))
        return str(base_snapshot)

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fake_download)

    resolved = _resolve_modular_checkpoint_release(
        snapshot,
        requested_partition="combined",
        load_text_encoder=True,
    )

    assert resolved.partition == "fl2va"
    assert resolved.transformer_component == "transformer"
    assert resolved.release["partition"] == "fl2va"
    assert resolved.release["tasks"] == ["t2va", "fl2va", "ref2va"]
    assert resolved.release["sigma_shift_scales"] == {"video": 12.0, "audio": 3.0}
    assert resolved.release["stochastic_sampling"] is True
    assert resolved.release["base_schedule"] == list(h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE)
    assert resolved.vae_model_path == base_snapshot / "FL2VA"
    assert resolved.encoder_model_path == base_snapshot / "FL2VA"
    assert downloads == [
        (
            h3_ckpt.FASTH3_BASE_MODEL,
            [
                "FL2VA/video_vae/**",
                "FL2VA/audio_vae/**",
                "FL2VA/text_encoder/**",
                "FL2VA/tokenizer/**",
                "FL2VA/processor/**",
            ],
        )
    ]


def test_resolve_modular_release_everworld_base_keeps_uniform_euler(tmp_path: Path) -> None:
    snapshot = _write_everworld_snapshot(
        tmp_path / "everworld-base",
        repo_id="EverWorld/EverWorld-Omni-1.0",
        turbo=False,
        with_local_vaes=True,
    )

    resolved = _resolve_modular_checkpoint_release(
        snapshot,
        requested_partition="combined",
        load_text_encoder=False,
    )

    assert resolved.partition == "fl2va"
    assert resolved.transformer_component == "transformer"
    assert resolved.release["tasks"] == ["t2va", "fl2va", "ref2va"]
    assert resolved.release["sigma_shift_scales"] == {"video": 12.0, "audio": 3.0}
    assert resolved.release["stochastic_sampling"] is False
    assert "base_schedule" not in resolved.release
    assert resolved.vae_model_path == snapshot


def test_resolve_modular_release_honors_explicit_minimax_h3_override(tmp_path: Path) -> None:
    custom_schedule = [1.0, 0.6, 0.2, 0.0]
    snapshot = _write_everworld_snapshot(
        tmp_path / "everworld-custom",
        repo_id=h3_ckpt.EVERWORLD_OMNI_TURBO_MODEL_ID,
        turbo=True,
        extra_minimax_h3={
            "partition": "fl2va",
            "tasks": ["t2va", "fl2va", "ref2va"],
            "sigma_shift_scales": {"video": 10.0, "audio": 2.5},
            "base_schedule": custom_schedule,
            "stochastic_sampling": False,
        },
        with_local_vaes=True,
    )

    resolved = _resolve_modular_checkpoint_release(
        snapshot,
        requested_partition="combined",
        load_text_encoder=False,
    )

    assert resolved.release["base_schedule"] == custom_schedule
    assert resolved.release["stochastic_sampling"] is False
    assert resolved.release["sigma_shift_scales"] == {"video": 10.0, "audio": 2.5}


def test_resolve_modular_release_rejects_unknown_shift_provided_sigmas_without_schedule(tmp_path: Path) -> None:
    snapshot = _write_everworld_snapshot(
        tmp_path / "unknown-turbo",
        repo_id="SomeOrg/Unknown-H3-Turbo",
        turbo=True,
        with_local_vaes=True,
    )

    with pytest.raises(ValueError, match="shift_provided_sigmas=True without declaring a base_schedule"):
        _resolve_modular_checkpoint_release(
            snapshot,
            requested_partition="combined",
            load_text_encoder=False,
        )


def test_single_dit_routes_all_five_modes_and_inherits_schedule() -> None:
    schedule = DMD2SigmaSchedule.from_positions(h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE)
    pipe = _make_stub_pipeline(base_schedule=schedule, stochastic_sampling=True)

    assert pipe._resolve_task(None, {}) == "t2va"
    assert pipe._resolve_task(None, {"image": object()}) == "fl2va"
    assert pipe._resolve_task(None, {"video": object()}) == "ref2va"
    assert pipe._resolve_task(None, {"audio": object()}) == "ref2va"
    assert pipe._resolve_task("ref2va", {"image": object()}) == "ref2va"

    assert pipe._transformer_for_task("t2va") is pipe.transformer
    assert pipe._transformer_for_task("fl2va") is pipe.transformer
    assert pipe._transformer_for_task("ref2va") is pipe.transformer
    assert pipe._base_schedule_for_task("ref2va") == schedule
    assert pipe._stochastic_sampling_for_task("ref2va") is True


def test_two_dit_combined_does_not_leak_fl2va_schedule_to_ref2va() -> None:
    schedule = DMD2SigmaSchedule.from_positions(h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE)
    pipe = _make_stub_pipeline(
        base_schedule=schedule,
        stochastic_sampling=True,
        with_ref_transformer=True,
    )

    assert pipe._transformer_for_task("ref2va") is pipe.transformers_ref
    assert pipe._base_schedule_for_task("fl2va") == schedule
    assert pipe._stochastic_sampling_for_task("fl2va") is True
    assert pipe._base_schedule_for_task("ref2va") is None
    assert pipe._stochastic_sampling_for_task("ref2va") is False


def test_partially_constructed_pipeline_defaults_disable_stochastic_sampling() -> None:
    pipe = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    assert pipe._base_schedule_for_task("t2va") is None
    assert pipe._stochastic_sampling_for_task("t2va") is False
    assert pipe._stochastic_sampling_for_task("ref2va") is False


def test_turbo_sigma_positions_validation() -> None:
    schedule = DMD2SigmaSchedule.from_positions(h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE)
    pipe = _make_stub_pipeline(base_schedule=schedule, stochastic_sampling=True)

    positions, num_steps = pipe._resolve_sigma_positions("ref2va", OmniDiffusionSamplingParams())
    assert positions == h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE
    assert num_steps == 6

    positions_explicit, num_steps_explicit = pipe._resolve_sigma_positions(
        "t2va",
        OmniDiffusionSamplingParams(num_inference_steps=6),
    )
    assert positions_explicit == h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE
    assert num_steps_explicit == 6

    with pytest.raises(OmniClientError, match="num_inference_steps must be 6 or omitted"):
        pipe._resolve_sigma_positions("t2va", OmniDiffusionSamplingParams(num_inference_steps=50))


def test_turbo_build_denoise_inputs_uses_renoise_and_shifted_sigmas() -> None:
    schedule = DMD2SigmaSchedule.from_positions(h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE)
    pipe = _make_stub_pipeline(base_schedule=schedule, stochastic_sampling=True)

    kwargs: dict[str, Any] = {
        "task": "t2va",
        "text_embeddings": torch.zeros(4, 3584, dtype=torch.bfloat16),
        "text_tags": torch.zeros(4, dtype=torch.long),
        "seed": 123,
        "latent_t": 1,
        "latent_h": 2,
        "latent_w": 2,
        "audio_t": 2,
        "num_frames": 4,
        "num_steps": 6,
        "video_shift": 12.0,
        "audio_shift": 3.0,
        "base_schedule": schedule.base_schedule,
        "visual_condition": None,
        "visual_condition_shape": None,
        "audio_condition": None,
        "ref_audio_t": None,
    }
    inputs_a = pipe._build_denoise_inputs(**kwargs)
    inputs_b = pipe._build_denoise_inputs(**kwargs)
    inputs_c = pipe._build_denoise_inputs(**{**kwargs, "seed": 456})

    assert inputs_a["sampler"] == RENOISE_SAMPLER
    assert isinstance(inputs_a["noise_source"], PikaNoise)
    assert inputs_a["sigmas_video"] == pytest.approx(schedule.shifted_sigmas(12.0))
    assert inputs_a["sigmas_audio"] == pytest.approx(schedule.shifted_sigmas(3.0))
    assert len(inputs_a["sigmas_video"]) == 7
    assert torch.equal(inputs_a["video_rows"], inputs_b["video_rows"])
    assert torch.equal(inputs_a["audio_rows"], inputs_b["audio_rows"])
    assert not torch.equal(inputs_a["video_rows"], inputs_c["video_rows"])


def test_turbo_sampler_validation_accepts_renoise_and_rejects_euler(monkeypatch: pytest.MonkeyPatch) -> None:
    schedule = DMD2SigmaSchedule.from_positions(h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE)
    pipe = _make_stub_pipeline(base_schedule=schedule, stochastic_sampling=True)
    monkeypatch.setattr(pipe, "_prepare_adaln_adapter", lambda _sampling: None)
    conditioning = MiniMaxH3EncoderConditioning(
        hidden_states=torch.zeros(4, 5120, dtype=torch.bfloat16),
        token_tags=torch.zeros(4, dtype=torch.long),
        task="t2va",
        height=32,
        width=32,
        num_frames=4,
        latent_t=2,
        audio_t=7,
    )

    default_ctx = pipe._prepare_encoder_conditioning_inputs(conditioning, OmniDiffusionSamplingParams())
    assert default_ctx["sampler"] == RENOISE_SAMPLER
    assert default_ctx["num_steps"] == 6
    assert default_ctx["base_schedule"] == h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE

    explicit_ctx = pipe._prepare_encoder_conditioning_inputs(
        conditioning,
        OmniDiffusionSamplingParams(extra_args={"sampler": RENOISE_SAMPLER}),
    )
    assert explicit_ctx["sampler"] == RENOISE_SAMPLER

    with pytest.raises(OmniClientError, match="uses stochastic re-noising"):
        pipe._prepare_encoder_conditioning_inputs(
            conditioning,
            OmniDiffusionSamplingParams(extra_args={"sampler": "euler"}),
        )


def test_stochastic_sampling_skips_base_ref2va_noise_precomputation(monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    schedule = DMD2SigmaSchedule.from_positions(h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE)
    pipe = _make_stub_pipeline(base_schedule=schedule, stochastic_sampling=True)
    pipe.audio_vae = None

    def fail_noise_worker(**_kwargs: Any) -> Any:
        raise RuntimeError("base noise worker should not run for stochastic re-noising")

    def stop_at_media_encode(_media: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("reached media encoding")

    monkeypatch.setattr(h3_pipe_mod, "ThreadPoolExecutor", fail_noise_worker)
    monkeypatch.setattr(
        pipe,
        "encode_prompt",
        lambda _prepared: (torch.zeros(2, 5120, dtype=torch.bfloat16), torch.ones(2, dtype=torch.long)),
    )
    monkeypatch.setattr(pipe, "_encode_local_media", stop_at_media_encode)

    prompt = {"prompt": "reference", "multi_modal_data": {"image": Image.new("RGB", (256, 256))}}
    sampling = OmniDiffusionSamplingParams(height=256, width=256, seed=42, extra_args={"task": "ref2va"})
    with pytest.raises(RuntimeError, match="reached media encoding"):
        pipe._prepare_local_conditioning(prompt, sampling, request_context={})


def test_turbo_compose2va_guide_blocks_and_six_step_cpu_denoise_loop() -> None:
    schedule = DMD2SigmaSchedule.from_positions(h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE)
    pipe = _make_stub_pipeline(base_schedule=schedule, stochastic_sampling=True)

    visual_condition = torch.randn(2, 96, dtype=torch.float32)
    inputs = pipe._build_denoise_inputs(
        task="ref2va",
        text_embeddings=torch.zeros(4, 3584, dtype=torch.bfloat16),
        text_tags=torch.zeros(4, dtype=torch.long),
        seed=7,
        latent_t=1,
        latent_h=2,
        latent_w=2,
        audio_t=2,
        num_frames=4,
        num_steps=6,
        video_shift=12.0,
        audio_shift=3.0,
        base_schedule=schedule.base_schedule,
        visual_condition=visual_condition,
        visual_condition_shape=None,
        audio_condition=None,
        ref_audio_t=None,
        visual_condition_shapes=[(1, 2, 2), (1, 2, 2)],
        guide_blocks=[{"kind": "image", "latent_h": 2, "latent_w": 2, "frame_index": 0}],
        ref_blocks=[{"kind": "image", "latent_h": 2, "latent_w": 2}],
    )

    assert inputs["sampler"] == RENOISE_SAMPLER
    assert isinstance(inputs["noise_source"], PikaNoise)
    assert inputs["cond_anchor"] is not None
    assert inputs["cond_anchor"].dtype == torch.float32
    assert tuple(inputs["cond_anchor"].shape) == (2, 96)

    video_out, audio_out = minimax_h3_denoise_loop(
        model=pipe.transformer,
        positive=inputs["branch"],
        initial_video_rows=inputs["video_rows"],
        initial_audio_rows=inputs["audio_rows"],
        sigmas_video=inputs["sigmas_video"],
        sigmas_audio=inputs["sigmas_audio"],
        keyframe_cond_rows=inputs["cond_anchor"],
        audio_ref_rows=inputs["audio_anchor"],
        device=torch.device("cpu"),
        sampler=inputs["sampler"],
        noise_source=inputs["noise_source"],
    )

    assert len(pipe.transformer.calls) == 6
    assert torch.isfinite(video_out).all()
    assert torch.isfinite(audio_out).all()


def test_alternate_transformer_subfolder_download_and_pipeline_load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = "SomeOrg/AltSubfolder-Omni"
    index = _everworld_model_index(repo_id, transformer_subfolder="transformer_custom")
    snapshot = _write_everworld_snapshot(
        tmp_path / "alt-snapshot",
        repo_id=repo_id,
        turbo=False,
        transformer_subfolder="transformer_custom",
        index_override=index,
    )
    base_snapshot = tmp_path / "base-snapshot"
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: index)
    downloads: list[tuple[str, str | None, list[str]]] = []

    def fake_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, require_all
        downloads.append((model_name_or_path, revision, list(allow_patterns)))
        return str(snapshot if model_name_or_path == repo_id else base_snapshot)

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fake_download)
    captured = _patch_pipeline_consumers(monkeypatch)

    assert h3_ckpt.minimax_h3_transformer_subfolder(model=repo_id) == "transformer_custom"

    config = OmniDiffusionConfig(
        model=repo_id,
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
    )
    pipeline = MiniMaxH3Pipeline(od_config=config)

    assert downloads[0] == (
        repo_id,
        None,
        [
            "model_index.json",
            "modular_model_index.json",
            "scheduler/**",
            "audio_scheduler/**",
            "transformer_custom/**",
        ],
    )
    assert pipeline.weights_sources[0].model_or_path == str(snapshot)
    assert pipeline.weights_sources[0].subfolder == "transformer_custom"
    assert pipeline.weights_sources[0].prefix == "transformer."
    assert captured["dit"][0]["kwargs"]["diffusers_weights"] is True
    assert pipeline.supported_tasks == frozenset({"t2va", "fl2va", "ref2va"})


def test_missing_declared_transformer_subfolder_fails_instead_of_loading_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = "SomeOrg/MissingAltSubfolder-Omni"
    index = _everworld_model_index(repo_id, transformer_subfolder="transformer_custom")
    snapshot = tmp_path / "stale-default-dir"
    _write_json(snapshot / "model_index.json", index)
    _write_json(snapshot / "modular_model_index.json", index)
    _write_json(snapshot / "transformer" / "config.json", {"_class_name": "MiniMaxH3Transformer3DModel"})
    _write_json(snapshot / "scheduler" / "scheduler_config.json", {"shift": 12.0})
    _write_json(snapshot / "audio_scheduler" / "scheduler_config.json", {"shift": 3.0})
    (snapshot / "video_vae").mkdir(parents=True)
    (snapshot / "audio_vae").mkdir(parents=True)
    _patch_pipeline_consumers(monkeypatch)

    config = OmniDiffusionConfig(
        model=str(snapshot),
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
    )
    with pytest.raises(ValueError, match="missing declared transformer subfolder 'transformer_custom'"):
        MiniMaxH3Pipeline(od_config=config)


def test_distinct_transformer_and_ref_revisions_are_not_collapsed_into_single_dit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = "SomeOrg/DistinctRev-Omni"
    index = _everworld_model_index(
        repo_id,
        transformer_revision="rev-fl2va",
        transformer_ref_revision="rev-ref2va",
    )
    snapshot = _write_everworld_snapshot(
        tmp_path / "distinct-rev",
        repo_id=repo_id,
        turbo=False,
        with_local_vaes=True,
        index_override=index,
    )
    _write_json(snapshot / "text_encoder" / "config.json", {})
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: index)
    downloads: list[tuple[str, str | None, list[str]]] = []

    def fake_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, require_all
        downloads.append((model_name_or_path, revision, list(allow_patterns)))
        return str(snapshot)

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fake_download)
    _patch_pipeline_consumers(monkeypatch)

    with pytest.raises(ValueError, match="declares distinct transformer"):
        _resolve_minimax_h3_model_root(repo_id, "rev-fl2va", "combined", load_text_encoder=False)
    assert downloads == []

    with pytest.raises(ValueError, match="pins transformer_ref revision 'rev-ref2va'"):
        _resolve_minimax_h3_model_root(repo_id, "rev-fl2va", "ref2va", load_text_encoder=False)
    assert downloads == []

    fl2va_config = OmniDiffusionConfig(
        model=repo_id,
        revision="rev-fl2va",
        task_type="fl2va",
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
    )
    pipeline = MiniMaxH3Pipeline(od_config=fl2va_config)
    assert pipeline.partition == "fl2va"
    assert pipeline.supported_tasks == frozenset({"t2va", "fl2va"})
    assert "ref2va" not in pipeline.supported_tasks
    assert len(downloads) == 2
    assert downloads[0][0] == repo_id
    assert downloads[0][1] == "rev-fl2va"
    assert downloads[1][0] == h3_ckpt.FASTH3_BASE_MODEL


def test_external_transformer_repo_and_mismatched_revision_rejected_before_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloads: list[str] = []

    def fail_download(**kwargs: Any) -> str:
        downloads.append(str(kwargs["model_name_or_path"]))
        raise AssertionError("download must not run for rejected transformer identity")

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fail_download)

    external_index = _everworld_model_index(
        "SomeOrg/Wrapper-Omni",
        transformer_repo="OtherOrg/External-DiT",
        transformer_ref_repo="OtherOrg/External-DiT",
    )
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: external_index)
    with pytest.raises(ValueError, match="external repository 'OtherOrg/External-DiT'"):
        _resolve_minimax_h3_model_root("SomeOrg/Wrapper-Omni", None, "combined", load_text_encoder=False)
    with pytest.raises(ValueError, match="external repository 'OtherOrg/External-DiT'"):
        h3_ckpt.minimax_h3_transformer_subfolder(model="SomeOrg/Wrapper-Omni")

    pinned_index = _everworld_model_index(
        "SomeOrg/Pinned-Omni",
        transformer_revision="rev-pinned",
        transformer_ref_revision="rev-pinned",
    )
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: pinned_index)
    with pytest.raises(ValueError, match="pins transformer revision 'rev-pinned'"):
        _resolve_minimax_h3_model_root("SomeOrg/Pinned-Omni", None, "combined", load_text_encoder=False)
    assert downloads == []


def test_separate_text_encoder_and_vae_repos_consistent_across_ar_and_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = "SomeOrg/SplitShared-Omni"
    te_repo = "OrgA/TextEncoder-Base"
    vae_repo = "OrgB/VAE-Base"
    index = _everworld_model_index(
        repo_id,
        text_encoder_repo=te_repo,
        text_encoder_revision="rev-a",
        vae_repo=vae_repo,
        vae_revision="rev-b",
    )
    model_snap = _write_everworld_snapshot(
        tmp_path / "split-model",
        repo_id=repo_id,
        turbo=False,
        index_override=index,
    )
    te_snap = tmp_path / "snap-repo-a"
    vae_snap = tmp_path / "snap-repo-b"
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: index)

    ar_downloads: list[tuple[str, str | None, list[str]]] = []

    def fake_ar_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, require_all
        ar_downloads.append((model_name_or_path, revision, list(allow_patterns)))
        return str(te_snap)

    monkeypatch.setattr(h3_ckpt, "download_weights_from_hf_specific", fake_ar_download)
    ar_encoder_root = h3_ckpt.resolve_minimax_h3_encoder_model_root(repo_id, None, "auto")
    assert ar_encoder_root == str(te_snap / "FL2VA" / "text_encoder")
    assert ar_downloads == [(te_repo, "rev-a", h3_ckpt.MINIMAX_H3_ENCODER_DOWNLOAD_PATTERNS["fl2va"])]

    pipe_downloads: list[tuple[str, str | None, list[str]]] = []

    def fake_pipe_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, require_all
        pipe_downloads.append((model_name_or_path, revision, list(allow_patterns)))
        if model_name_or_path == repo_id:
            return str(model_snap)
        if model_name_or_path == te_repo:
            return str(te_snap)
        if model_name_or_path == vae_repo:
            return str(vae_snap)
        raise AssertionError(f"unexpected download target {model_name_or_path!r}")

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fake_pipe_download)
    captured = _patch_pipeline_consumers(monkeypatch)

    config = OmniDiffusionConfig(
        model=repo_id,
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
    )
    pipeline = MiniMaxH3Pipeline(od_config=config)

    assert pipe_downloads == [
        (
            repo_id,
            None,
            [
                "model_index.json",
                "modular_model_index.json",
                "scheduler/**",
                "audio_scheduler/**",
                "transformer/**",
            ],
        ),
        (vae_repo, "rev-b", ["FL2VA/video_vae/**", "FL2VA/audio_vae/**"]),
        (te_repo, "rev-a", ["FL2VA/text_encoder/**", "FL2VA/tokenizer/**", "FL2VA/processor/**"]),
    ]
    expected_te_parent = str(te_snap / "FL2VA")
    assert captured["text_encoder"] == [str(te_snap / "FL2VA" / "text_encoder")]
    assert captured["tokenizer"][0][0] == expected_te_parent
    assert captured["processor"][0][0] == expected_te_parent
    assert captured["video_vae"] == [str(vae_snap / "FL2VA" / "video_vae")]
    assert captured["audio_vae"] == [str(vae_snap / "FL2VA" / "audio_vae")]
    te_sources = [src for src in pipeline.weights_sources if src.prefix == "text_encoder."]
    assert len(te_sources) == 1
    assert te_sources[0].model_or_path == expected_te_parent
    assert te_sources[0].subfolder == "text_encoder"
    assert te_sources[0].revision is None


def test_local_vaes_with_external_text_encoder_consistent_across_ar_and_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = "SomeOrg/LocalVAE-ExternalTE-Omni"
    te_repo = "OrgA/TextEncoder-Base"
    index = _everworld_model_index(
        repo_id,
        text_encoder_repo=te_repo,
        text_encoder_revision="rev-a",
        vae_repo=repo_id,
        vae_subfolder="video_vae",
    )
    local_dir = _write_everworld_snapshot(
        tmp_path / "local-vaes-external-te",
        repo_id=repo_id,
        turbo=False,
        with_local_vaes=True,
        index_override=index,
    )
    te_snap = tmp_path / "snap-repo-a"

    ar_downloads: list[tuple[str, str | None]] = []

    def fake_ar_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, allow_patterns, require_all
        ar_downloads.append((model_name_or_path, revision))
        return str(te_snap)

    monkeypatch.setattr(h3_ckpt, "download_weights_from_hf_specific", fake_ar_download)
    ar_encoder_root = h3_ckpt.resolve_minimax_h3_encoder_model_root(str(local_dir), None, "auto")
    assert ar_encoder_root == str(te_snap / "FL2VA" / "text_encoder")
    assert ar_downloads == [(te_repo, "rev-a")]

    pipe_downloads: list[tuple[str, str | None, list[str]]] = []

    def fake_pipe_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, require_all
        pipe_downloads.append((model_name_or_path, revision, list(allow_patterns)))
        return str(te_snap)

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fake_pipe_download)
    captured = _patch_pipeline_consumers(monkeypatch)

    config = OmniDiffusionConfig(
        model=str(local_dir),
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
    )
    pipeline = MiniMaxH3Pipeline(od_config=config)

    assert pipe_downloads == [
        (te_repo, "rev-a", ["FL2VA/text_encoder/**", "FL2VA/tokenizer/**", "FL2VA/processor/**"]),
    ]
    assert captured["video_vae"] == [str(local_dir / "video_vae")]
    assert captured["audio_vae"] == [str(local_dir / "audio_vae")]
    assert captured["text_encoder"] == [str(te_snap / "FL2VA" / "text_encoder")]
    assert captured["tokenizer"][0][0] == str(te_snap / "FL2VA")
    assert captured["processor"][0][0] == str(te_snap / "FL2VA")
    te_sources = [src for src in pipeline.weights_sources if src.prefix == "text_encoder."]
    assert len(te_sources) == 1
    assert te_sources[0].model_or_path == str(te_snap / "FL2VA")


def test_shared_base_pipeline_init_coalesces_download_and_wires_all_consumers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = h3_ckpt.EVERWORLD_OMNI_TURBO_MODEL_ID
    index = _everworld_model_index(repo_id)
    turbo_snap = _write_everworld_snapshot(
        tmp_path / "everworld-turbo",
        repo_id=repo_id,
        turbo=True,
        index_override=index,
    )
    base_snap = tmp_path / "minimax-h3-base"
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: index)

    downloads: list[tuple[str, list[str]]] = []

    def fake_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, revision, require_all
        downloads.append((model_name_or_path, list(allow_patterns)))
        return str(turbo_snap if model_name_or_path == repo_id else base_snap)

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fake_download)
    captured = _patch_pipeline_consumers(monkeypatch)

    config = OmniDiffusionConfig(
        model=repo_id,
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
    )
    pipeline = MiniMaxH3Pipeline(od_config=config)

    assert len(downloads) == 2
    assert downloads[0][0] == repo_id
    assert downloads[1] == (
        h3_ckpt.FASTH3_BASE_MODEL,
        [
            "FL2VA/video_vae/**",
            "FL2VA/audio_vae/**",
            "FL2VA/text_encoder/**",
            "FL2VA/tokenizer/**",
            "FL2VA/processor/**",
        ],
    )
    assert pipeline.partition == "fl2va"
    assert pipeline.supported_tasks == frozenset({"t2va", "fl2va", "ref2va"})
    assert pipeline._stochastic_sampling_for_task("ref2va") is True
    assert pipeline._base_schedule_for_task("ref2va") == DMD2SigmaSchedule.from_positions(
        h3_ckpt.EVERWORLD_OMNI_TURBO_BASE_SCHEDULE
    )
    assert captured["video_vae"] == [str(base_snap / "FL2VA" / "video_vae")]
    assert captured["audio_vae"] == [str(base_snap / "FL2VA" / "audio_vae")]
    assert captured["text_encoder"] == [str(base_snap / "FL2VA" / "text_encoder")]


def test_mismatched_tokenizer_processor_or_vae_sources_rejected_before_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_download(**_kwargs: Any) -> str:
        raise AssertionError("download must not run for mismatched shared component sources")

    monkeypatch.setattr(h3_ckpt, "download_weights_from_hf_specific", fail_download)
    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fail_download)

    bad_tok_index = _everworld_model_index("SomeOrg/BadTok-Omni")
    bad_tok_index["tokenizer"] = [
        "transformers",
        "Qwen2TokenizerFast",
        {"pretrained_model_name_or_path": "OtherOrg/Different-Tokenizer", "subfolder": "tokenizer"},
    ]
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: bad_tok_index)
    with pytest.raises(ValueError, match="declares tokenizer from"):
        h3_ckpt.resolve_minimax_h3_encoder_model_root("SomeOrg/BadTok-Omni", None, "auto")
    with pytest.raises(ValueError, match="declares tokenizer from"):
        _resolve_minimax_h3_model_root("SomeOrg/BadTok-Omni", None, "combined", load_text_encoder=True)

    bad_vae_index = _everworld_model_index("SomeOrg/BadVAE-Omni")
    bad_vae_index["audio_vae"] = [
        "diffusers",
        "AutoencoderKL",
        {"pretrained_model_name_or_path": "OtherOrg/Different-AudioVAE", "subfolder": "audio_vae"},
    ]
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: bad_vae_index)
    with pytest.raises(ValueError, match="declares vae .* and audio_vae .* from different sources"):
        _resolve_minimax_h3_model_root("SomeOrg/BadVAE-Omni", None, "combined", load_text_encoder=False)


def test_remote_warm_cache_local_encoder_and_vaes_do_not_override_declared_external_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = "SomeOrg/WarmCache-Omni"
    te_repo = "OrgA/TextEncoder-External"
    vae_repo = "OrgB/VAE-External"
    index = _everworld_model_index(
        repo_id,
        text_encoder_repo=te_repo,
        text_encoder_revision="rev-a",
        vae_repo=vae_repo,
        vae_revision="rev-b",
    )
    # Simulate a warm/full Hub cache snapshot that already contains conflicting
    # local text_encoder and VAE directories alongside the wrapper's files.
    warm_snap = _write_everworld_snapshot(
        tmp_path / "warm-hub-snapshot",
        repo_id=repo_id,
        turbo=False,
        with_local_vaes=True,
        index_override=index,
    )
    _write_json(warm_snap / "text_encoder" / "config.json", {"_stale": True})
    te_snap = tmp_path / "external-te-snap"
    vae_snap = tmp_path / "external-vae-snap"
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: index)

    ar_downloads: list[tuple[str, str | None]] = []

    def fake_ar_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, allow_patterns, require_all
        ar_downloads.append((model_name_or_path, revision))
        return str(te_snap)

    monkeypatch.setattr(h3_ckpt, "download_weights_from_hf_specific", fake_ar_download)
    ar_encoder_root = h3_ckpt.resolve_minimax_h3_encoder_model_root(repo_id, None, "auto")
    assert ar_encoder_root == str(te_snap / "FL2VA" / "text_encoder")
    assert ar_downloads == [(te_repo, "rev-a")]

    pipe_downloads: list[tuple[str, str | None, list[str]]] = []

    def fake_pipe_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, require_all
        pipe_downloads.append((model_name_or_path, revision, list(allow_patterns)))
        if model_name_or_path == repo_id:
            return str(warm_snap)
        if model_name_or_path == te_repo:
            return str(te_snap)
        if model_name_or_path == vae_repo:
            return str(vae_snap)
        raise AssertionError(f"unexpected download target {model_name_or_path!r}")

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fake_pipe_download)
    captured = _patch_pipeline_consumers(monkeypatch)

    config = OmniDiffusionConfig(
        model=repo_id,
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
    )
    pipeline = MiniMaxH3Pipeline(od_config=config)

    assert pipe_downloads == [
        (
            repo_id,
            None,
            [
                "model_index.json",
                "modular_model_index.json",
                "scheduler/**",
                "audio_scheduler/**",
                "transformer/**",
            ],
        ),
        (vae_repo, "rev-b", ["FL2VA/video_vae/**", "FL2VA/audio_vae/**"]),
        (te_repo, "rev-a", ["FL2VA/text_encoder/**", "FL2VA/tokenizer/**", "FL2VA/processor/**"]),
    ]
    expected_te_parent = str(te_snap / "FL2VA")
    assert captured["text_encoder"] == [str(te_snap / "FL2VA" / "text_encoder")]
    assert captured["tokenizer"][0][0] == expected_te_parent
    assert captured["processor"][0][0] == expected_te_parent
    assert captured["video_vae"] == [str(vae_snap / "FL2VA" / "video_vae")]
    assert captured["audio_vae"] == [str(vae_snap / "FL2VA" / "audio_vae")]
    te_sources = [src for src in pipeline.weights_sources if src.prefix == "text_encoder."]
    assert len(te_sources) == 1
    assert te_sources[0].model_or_path == expected_te_parent


def test_same_repo_hub_fl2va_subfolders_honored_across_download_ar_and_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = "SomeOrg/SameRepoFL2VA-Omni"
    index = _everworld_model_index(
        repo_id,
        extra_minimax_h3={"partition": "fl2va", "tasks": ["t2va", "fl2va", "ref2va"]},
        text_encoder_repo=repo_id,
        text_encoder_subfolder="FL2VA/text_encoder",
        tokenizer_subfolder="FL2VA/tokenizer",
        processor_subfolder="FL2VA/processor",
        vae_repo=repo_id,
        vae_subfolder="FL2VA/video_vae",
        audio_vae_subfolder="FL2VA/audio_vae",
    )
    snap = _write_everworld_snapshot(
        tmp_path / "same-repo-fl2va",
        repo_id=repo_id,
        turbo=False,
        index_override=index,
    )
    # Place real components under FL2VA/ and a stale decoy at root to verify
    # the declared FL2VA/ layout is strictly honored.
    (snap / "FL2VA" / "video_vae").mkdir(parents=True)
    (snap / "FL2VA" / "audio_vae").mkdir(parents=True)
    _write_json(snap / "FL2VA" / "text_encoder" / "config.json", {"_real": True})
    _write_json(snap / "text_encoder" / "config.json", {"_decoy": True})
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: index)

    ar_downloads: list[tuple[str, list[str]]] = []

    def fake_ar_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, revision, require_all
        ar_downloads.append((model_name_or_path, list(allow_patterns)))
        return str(snap)

    monkeypatch.setattr(h3_ckpt, "download_weights_from_hf_specific", fake_ar_download)
    assert h3_ckpt.resolve_minimax_h3_encoder_model_root(repo_id, None, "auto") == str(snap / "FL2VA" / "text_encoder")
    assert ar_downloads == [(repo_id, ["FL2VA/text_encoder/**"])]

    pipe_downloads: list[tuple[str, list[str]]] = []

    def fake_pipe_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, revision, require_all
        pipe_downloads.append((model_name_or_path, list(allow_patterns)))
        return str(snap)

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fake_pipe_download)
    captured = _patch_pipeline_consumers(monkeypatch)

    config = OmniDiffusionConfig(
        model=repo_id,
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
    )
    pipeline = MiniMaxH3Pipeline(od_config=config)

    assert pipe_downloads == [
        (
            repo_id,
            [
                "model_index.json",
                "modular_model_index.json",
                "scheduler/**",
                "audio_scheduler/**",
                "transformer/**",
                "FL2VA/video_vae/**",
                "FL2VA/audio_vae/**",
                "FL2VA/text_encoder/**",
                "FL2VA/tokenizer/**",
                "FL2VA/processor/**",
            ],
        )
    ]
    expected_parent = str(snap / "FL2VA")
    assert captured["video_vae"] == [str(snap / "FL2VA" / "video_vae")]
    assert captured["audio_vae"] == [str(snap / "FL2VA" / "audio_vae")]
    assert captured["text_encoder"] == [str(snap / "FL2VA" / "text_encoder")]
    assert captured["tokenizer"][0][0] == expected_parent
    assert captured["processor"][0][0] == expected_parent
    te_sources = [src for src in pipeline.weights_sources if src.prefix == "text_encoder."]
    assert len(te_sources) == 1
    assert te_sources[0].model_or_path == expected_parent


def test_same_repo_hub_bare_subfolders_honored_and_missing_declared_layout_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repo_id = "SomeOrg/SameRepoBare-Omni"
    bare_index = _everworld_model_index(
        repo_id,
        extra_minimax_h3={"partition": "fl2va", "tasks": ["t2va", "fl2va", "ref2va"]},
        text_encoder_repo=repo_id,
        text_encoder_subfolder="text_encoder",
        tokenizer_subfolder="tokenizer",
        processor_subfolder="processor",
        vae_repo=repo_id,
        vae_subfolder="video_vae",
        audio_vae_subfolder="audio_vae",
    )
    bare_snap = _write_everworld_snapshot(
        tmp_path / "same-repo-bare",
        repo_id=repo_id,
        turbo=False,
        with_local_vaes=True,
        index_override=bare_index,
    )
    _write_json(bare_snap / "text_encoder" / "config.json", {})
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: bare_index)

    ar_downloads: list[tuple[str, list[str]]] = []

    def fake_ar_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, revision, require_all
        ar_downloads.append((model_name_or_path, list(allow_patterns)))
        return str(bare_snap)

    monkeypatch.setattr(h3_ckpt, "download_weights_from_hf_specific", fake_ar_download)
    assert h3_ckpt.resolve_minimax_h3_encoder_model_root(repo_id, None, "auto") == str(bare_snap / "text_encoder")
    assert ar_downloads == [(repo_id, ["text_encoder/**"])]

    pipe_downloads: list[tuple[str, list[str]]] = []

    def fake_pipe_download(
        *,
        model_name_or_path: str,
        cache_dir: str | None,
        allow_patterns: list[str],
        revision: str | None = None,
        require_all: bool = False,
    ) -> str:
        del cache_dir, revision, require_all
        pipe_downloads.append((model_name_or_path, list(allow_patterns)))
        return str(bare_snap)

    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fake_pipe_download)
    captured = _patch_pipeline_consumers(monkeypatch)

    config = OmniDiffusionConfig(
        model=repo_id,
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
    )
    MiniMaxH3Pipeline(od_config=config)

    assert pipe_downloads == [
        (
            repo_id,
            [
                "model_index.json",
                "modular_model_index.json",
                "scheduler/**",
                "audio_scheduler/**",
                "transformer/**",
                "video_vae/**",
                "audio_vae/**",
                "text_encoder/**",
                "tokenizer/**",
                "processor/**",
            ],
        )
    ]
    assert captured["video_vae"] == [str(bare_snap / "video_vae")]
    assert captured["audio_vae"] == [str(bare_snap / "audio_vae")]
    assert captured["text_encoder"] == [str(bare_snap / "text_encoder")]

    # If the index declares same-repo FL2VA/text_encoder but only a root
    # text_encoder exists, fail instead of silently falling back to root.
    missing_fl2va_index = _everworld_model_index(
        repo_id,
        extra_minimax_h3={"partition": "fl2va", "tasks": ["t2va", "fl2va", "ref2va"]},
        text_encoder_repo=repo_id,
        text_encoder_subfolder="FL2VA/text_encoder",
        tokenizer_subfolder="FL2VA/tokenizer",
        processor_subfolder="FL2VA/processor",
        vae_repo=repo_id,
        vae_subfolder="video_vae",
        audio_vae_subfolder="audio_vae",
    )
    missing_snap = _write_everworld_snapshot(
        tmp_path / "missing-fl2va-te",
        repo_id=repo_id,
        turbo=False,
        with_local_vaes=True,
        index_override=missing_fl2va_index,
    )
    _write_json(missing_snap / "text_encoder" / "config.json", {})
    with pytest.raises(ValueError, match="missing local text_encoder"):
        _resolve_modular_checkpoint_release(
            missing_snap,
            requested_partition="combined",
            load_text_encoder=True,
            model=repo_id,
        )


def test_same_repo_hub_bare_vae_alias_and_mixed_subfolder_layouts_rejected_before_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_download(**_kwargs: Any) -> str:
        raise AssertionError("download must not run for invalid same-repo subfolder layout")

    monkeypatch.setattr(h3_ckpt, "download_weights_from_hf_specific", fail_download)
    monkeypatch.setattr(h3_pipe_mod, "download_weights_from_hf_specific", fail_download)

    repo_id = "SomeOrg/BadSameRepo-Omni"
    bare_vae_index = _everworld_model_index(
        repo_id,
        extra_minimax_h3={"partition": "fl2va"},
        vae_repo=repo_id,
        vae_subfolder="vae",
    )
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: bare_vae_index)
    with pytest.raises(ValueError, match="bare 'vae' alias is only supported for external"):
        _resolve_minimax_h3_model_root(repo_id, None, "combined", load_text_encoder=False)

    mixed_te_index = _everworld_model_index(
        repo_id,
        extra_minimax_h3={"partition": "fl2va"},
        text_encoder_repo=repo_id,
        text_encoder_subfolder="FL2VA/text_encoder",
        tokenizer_subfolder="tokenizer",
        processor_subfolder="FL2VA/processor",
    )
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: mixed_te_index)
    with pytest.raises(ValueError, match="inconsistent subfolder layouts"):
        h3_ckpt.resolve_minimax_h3_encoder_model_root(repo_id, None, "auto")
    with pytest.raises(ValueError, match="inconsistent subfolder layouts"):
        _resolve_minimax_h3_model_root(repo_id, None, "combined", load_text_encoder=True)

    mixed_vae_index = _everworld_model_index(
        repo_id,
        extra_minimax_h3={"partition": "fl2va"},
        vae_repo=repo_id,
        vae_subfolder="FL2VA/video_vae",
        audio_vae_subfolder="audio_vae",
    )
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: mixed_vae_index)
    with pytest.raises(ValueError, match="inconsistent subfolder layouts"):
        _resolve_minimax_h3_model_root(repo_id, None, "combined", load_text_encoder=False)

    mismatched_vae_rev_index = _everworld_model_index(
        repo_id,
        extra_minimax_h3={"partition": "fl2va"},
        vae_repo=repo_id,
        vae_revision="rev-other",
        vae_subfolder="video_vae",
    )
    monkeypatch.setattr(h3_ckpt, "get_diffusion_model_index", lambda _model, revision=None: mismatched_vae_rev_index)
    with pytest.raises(ValueError, match="pins vae revision 'rev-other'"):
        _resolve_minimax_h3_model_root(repo_id, None, "combined", load_text_encoder=False)
