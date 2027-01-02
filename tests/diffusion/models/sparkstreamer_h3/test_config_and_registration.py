# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""CPU contract tests for SparkStreamer-H3 configuration and built-in registration."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.config import config_factory as factory_module
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    load_deploy_config,
    merge_pipeline_deploy,
)
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.diffusion.models.sparkstreamer_h3 import attention, checkpoint, quantization, rola, runtime
from vllm_omni.diffusion.models.sparkstreamer_h3 import pipeline as pipeline_mod
from vllm_omni.diffusion.models.sparkstreamer_h3.checkpoint import trained_rola_model_config
from vllm_omni.diffusion.models.sparkstreamer_h3.config import (
    SparkStreamerConfig,
    apply_runtime_config,
    reject_removed_switches,
)
from vllm_omni.diffusion.models.sparkstreamer_h3.ops import block_sparse
from vllm_omni.diffusion.registry import _DIFFUSION_MODELS, _NO_CACHE_ACCELERATION
from vllm_omni.model_extras.registry import get_transformer_config_subfolder
from vllm_omni.quantization.factory import SUPPORTED_QUANTIZATION_METHODS, build_quant_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEPLOY = _REPO_ROOT / "vllm_omni" / "deploy" / "sparkstreamer_h3.yaml"
_DEPLOY_AR = _REPO_ROOT / "vllm_omni" / "deploy" / "sparkstreamer_h3_ar.yaml"


@pytest.mark.parametrize(
    "model", ["SparkStreamer/SparkStreamer-H3", "/models/SparkStreamer-H3", "/models/sparkstreamer_h3"]
)
def test_name_discovery_selects_sparkstreamer_topology_without_hf_metadata(monkeypatch, model):
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", classmethod(lambda cls, **kwargs: None))
    monkeypatch.setattr(factory_module, "get_hf_file_to_dict", lambda *args, **kwargs: None)
    assert StageConfigFactory._try_infer_model_type(model, trust_remote_code=False) == "sparkstreamer_h3"


def test_builtin_registration_and_metadata_isolation():
    assert _DIFFUSION_MODELS["SparkStreamerH3Pipeline"] == (
        "sparkstreamer_h3",
        "pipeline",
        "SparkStreamerH3Pipeline",
    )
    metadata = get_diffusion_model_metadata("SparkStreamerH3Pipeline")
    assert metadata.supports_multimodal_inputs
    assert metadata.max_multimodal_image_inputs == 1
    assert metadata.final_output_type == "video"
    assert not metadata.supports_mixed_reference_inputs
    assert not metadata.supports_latent_mask_editing
    assert "SparkStreamerH3Pipeline" in _NO_CACHE_ACCELERATION
    assert get_transformer_config_subfolder("SparkStreamerH3Pipeline", model=None) == "transformer"


def test_deploy_yamls_merge_with_registered_pipeline():
    topology = OMNI_PIPELINES["sparkstreamer_h3"]
    assert isinstance(topology, PipelineConfig)
    assert topology.default_deploy_config_name is None

    deploy = load_deploy_config(str(_DEPLOY))
    stages = merge_pipeline_deploy(topology, deploy)
    assert len(stages) == 1
    assert topology.stages[0].execution_type is StageExecutionType.DIFFUSION
    assert topology.stages[0].final_output_type == "video"
    stage = stages[0]
    assert stage.yaml_engine_args["max_num_seqs"] == 1
    assert stage.yaml_engine_args["model_class_name"] == "SparkStreamerH3Pipeline"
    assert stage.yaml_engine_args.get("step_execution", False) is False

    deploy_ar = load_deploy_config(str(_DEPLOY_AR))
    stages_ar = merge_pipeline_deploy(topology, deploy_ar)
    assert len(stages_ar) == 1
    stage_ar = stages_ar[0]
    assert stage_ar.yaml_engine_args["model_class_name"] == "SparkStreamerH3Pipeline"
    assert stage_ar.yaml_engine_args["step_execution"] is True
    assert stage_ar.yaml_engine_args["engine_backend"].endswith("ar_diffusion.engine.ARDiffusionEngine")


def test_quantization_factory_registers_sparkstreamer_qat_methods():
    assert "sparkstreamer_qat" in SUPPORTED_QUANTIZATION_METHODS
    assert "sparkstreamer_qat_noop" in SUPPORTED_QUANTIZATION_METHODS
    qat = build_quant_config("sparkstreamer_qat")
    noop = build_quant_config("sparkstreamer_qat_noop")
    assert qat is not None
    assert noop is not None
    assert qat.get_name() == "sparkstreamer_qat"
    assert noop.get_name() == "sparkstreamer_qat_noop"


def test_sparkstreamer_qat_resolves_in_fresh_subprocess_without_importing_model():
    code = (
        "import sys; "
        "from vllm_omni.diffusion.data import OmniDiffusionConfig; "
        "assert 'vllm_omni.diffusion.models.sparkstreamer_h3' not in sys.modules; "
        "cfg = OmniDiffusionConfig("
        "model_class_name='SparkStreamerH3Pipeline', "
        "quantization_config='sparkstreamer_qat'); "
        "assert cfg.quantization_config is not None; "
        "assert cfg.quantization_config.get_name() == 'sparkstreamer_qat'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_model_config_defaults_and_immutability():
    env_before = dict(os.environ)
    default_cfg = SparkStreamerConfig.from_model_config({})
    assert default_cfg.rola_lowrank is True
    assert default_cfg.history_chunks == 5
    assert default_cfg.adaln_offload is False
    assert default_cfg.vae_tiling is False
    assert default_cfg.qat_gemm == "auto"

    false_str_cfg = SparkStreamerConfig.from_model_config({"sparkstreamer_rola_enabled": "false"})
    assert false_str_cfg.rola_enabled is False
    assert false_str_cfg.to_model_config_overrides()["sparkstreamer_rola_enabled"] is False
    assert dict(os.environ) == env_before


def test_removed_switches_fail_fast():
    reject_removed_switches({})
    reject_removed_switches({"sparkstreamer_ptq": False})
    with pytest.raises(ValueError, match="sparkstreamer_ptq"):
        reject_removed_switches({"sparkstreamer_ptq": "kernels"})


def test_apply_runtime_config_propagates_to_submodules_and_resets_cleanly():
    custom = SparkStreamerConfig.from_model_config(
        {
            "sparkstreamer_history_chunks": 3,
            "sparkstreamer_bsa_stages": 3,
            "sparkstreamer_bsa_warps": 8,
            "sparkstreamer_qat_gemm": "emulate",
            "sparkstreamer_rola_lowrank": False,
        }
    )
    try:
        apply_runtime_config(custom)
        assert runtime.HISTORY_CHUNKS == 3
        assert attention._cache_mod.HISTORY_CHUNKS == 3
        assert runtime.kv_window_bytes(1, 10) == runtime.kv_window_bytes(1, 10, chunks=3)
        assert block_sparse._STAGES == 3
        assert block_sparse._WARPS_OVERRIDE == 8
        assert quantization._QAT_GEMM_BACKEND == "emulate"
        assert rola._LOWRANK_ENABLED is False
    finally:
        apply_runtime_config(SparkStreamerConfig())
    assert runtime.HISTORY_CHUNKS == 5
    assert attention._cache_mod.HISTORY_CHUNKS == 5
    assert block_sparse._STAGES == 2
    assert block_sparse._WARPS_OVERRIDE is None
    assert quantization._QAT_GEMM_BACKEND == "auto"
    assert rola._LOWRANK_ENABLED is True


def test_to_model_config_overrides_does_not_clobber_trained_rola_contract():
    raw = {"sparkstreamer_rola_provider": "triton"}
    cfg = SparkStreamerConfig.from_model_config(raw)
    merged = {**raw, **cfg.to_model_config_overrides()}
    assert "sparkstreamer_rola_enabled" not in merged
    assert "sparkstreamer_rola_dense_chunks" not in merged

    adapter = SimpleNamespace(
        rola_contract={
            "version": "h3-rola.v2",
            "config": {"topk_ratio": 0.1, "rank": 128, "block_size": 64, "dense_chunks": 2},
        }
    )
    resolved = trained_rola_model_config(merged, adapter)  # type: ignore[arg-type]
    assert resolved["sparkstreamer_rola_enabled"] is True
    assert resolved["sparkstreamer_rola_dense_chunks"] == 2
    assert resolved["sparkstreamer_rola_provider"] == "triton"


def test_pipeline_cache_reset_stage_resolution_and_relay_scheduler():
    assert checkpoint.resolve(stage="6", adapter=None, has_writer=True).stage == "6"
    assert checkpoint.resolve(stage="auto", adapter=None, has_writer=True).stage == "6"
    assert (
        checkpoint.trained_rola_model_config({}, SimpleNamespace(rola_contract={"config": {}}))[  # type: ignore[arg-type]
            "sparkstreamer_rola_provider"
        ]
        == "triton"
    )

    cleared: list[str] = []
    pipe: Any = object.__new__(pipeline_mod.SparkStreamerH3Pipeline)
    pipe._adaln_offload = True
    pipe.transformer = SimpleNamespace(
        blocks=[],
        adaln_cache=SimpleNamespace(clear=lambda: cleared.append("adaln")),
    )
    attention._WINDOW_ROTARY_CACHE[("dummy",)] = (torch.zeros(1), torch.zeros(1))
    pipe._reset_request_caches()
    assert cleared == ["adaln"]
    assert len(attention._WINDOW_ROTARY_CACHE) == 0

    pipe._relay_steps = 1
    pipe._sessions = {"s": SimpleNamespace()}
    pipe._noise = lambda s: torch.full((1, 2), 99.0)

    class _FakeState:
        def __init__(self) -> None:
            self.extra = {"sparkstreamer_session_id": "s"}
            self.latents = torch.tensor([[2.0, 4.0]])
            self.timesteps = torch.tensor([0.5, 0.25, 0.1, 0.0])
            self.step_index = 0
            self.step_in_chunk = 0

        @property
        def current_timestep(self) -> torch.Tensor:
            return self.timesteps[self.step_index]

    state: Any = _FakeState()
    pipe.step_scheduler(state, torch.zeros_like(state.latents))
    torch.testing.assert_close(state.latents, torch.tensor([[2.0, 4.0]]))
    pipe.step_scheduler(state, torch.zeros_like(state.latents))
    assert float(state.latents[0, 0]) > 50.0


def test_merged_transformer_source_resolution_and_qat_adapter_rejection(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    assert pipeline_mod._resolve_transformer_source(base, None) == (str(base), "transformer")

    flat_merged = tmp_path / "merged_flat"
    flat_merged.mkdir()
    assert pipeline_mod._resolve_transformer_source(base, str(flat_merged)) == (str(flat_merged), "")

    nested_merged = tmp_path / "merged_nested"
    (nested_merged / "transformer").mkdir(parents=True)
    assert pipeline_mod._resolve_transformer_source(base, str(nested_merged)) == (str(nested_merged), "transformer")

    from vllm_omni.diffusion.data import OmniDiffusionConfig

    od_config = OmniDiffusionConfig(
        model=str(base),
        model_class_name="SparkStreamerH3Pipeline",
        dtype=torch.bfloat16,
        enforce_eager=True,
        max_num_seqs=1,
        quantization_config="sparkstreamer_qat",
        model_config={"sparkstreamer_checkpoint_path": str(tmp_path / "ckpt")},
    )
    with pytest.raises(ValueError, match="sparkstreamer_merged_transformer"):
        pipeline_mod.SparkStreamerH3Pipeline(od_config=od_config)


def test_generate_av_honors_relay_steps_and_forward_trims_audio_to_num_frames(monkeypatch):
    from vllm_omni.diffusion.models.sparkstreamer_h3 import transformer as av

    pipe: Any = object.__new__(pipeline_mod.SparkStreamerH3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe._relay_steps = 1
    pipe._ar_state = None
    pipe._rank = 0
    pipe._av = True
    pipe._stage_spec = SimpleNamespace(steps=4)
    pipe.height = 32
    pipe.width = 32
    pipe.decoder = None
    pipe._sessions = {}

    plan = av.SparkARAVPlan.build(2, lag_latents=0)
    video_noise = torch.full((1, 24, 10, 2, 2), 2.0)
    audio_noise = torch.full((1, 2, 32, plan.num_latents), 3.0)
    session: Any = SimpleNamespace(
        next_chunk=0,
        av_plan=plan,
        initial_noise=video_noise,
        audio_noise=audio_noise,
        audio_out=[],
        generator=torch.Generator().manual_seed(0),
        cache=runtime.SparkARServingKVCache(1),
        decode=SimpleNamespace(close=lambda: None),
    )

    seen_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def fake_predict_av(_sess, video, audio, _vt, _at, *, cache, commit=False):
        if commit:
            cache.stage(0, _sess.next_chunk, torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1))
            cache.stage_audio(0, _sess.next_chunk, torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1))
        else:
            seen_inputs.append((video.clone(), audio.clone()))
        return torch.zeros_like(video), torch.zeros_like(audio)

    monkeypatch.setattr(pipe, "_predict_av", fake_predict_av)
    monkeypatch.setattr(torch, "randn", lambda shape, **kw: torch.full(shape, 99.0, dtype=kw.get("dtype")))
    pipe._generate_av(session)
    # Step 0 is a relay step (v=0 => x0 == video, deterministic noise == video => step 1 input stays 2.0 / 3.0).
    torch.testing.assert_close(seen_inputs[1][0], torch.full_like(seen_inputs[1][0], 2.0))
    torch.testing.assert_close(seen_inputs[1][1], torch.full_like(seen_inputs[1][1], 3.0))
    # Step 1 is non-relay (injects fresh 99.0 noise => step 2 input shifts well above 2.0 / 3.0).
    assert float(seen_inputs[2][0].mean()) > 10.0
    assert float(seen_inputs[2][1].mean()) > 10.0

    # Verify forward() trims audio latents to 5 * inputs.num_frames // 3 rather than decoded_frames.
    geometry = av.full_length_geometry(100)
    assert geometry.decoded_frames == 107
    req_inputs = SimpleNamespace(
        camera=SimpleNamespace(geometry=geometry),
        num_frames=100,
        fps=24.0,
        output_type="np",
    )
    av_plan_100 = av.SparkARAVPlan.build(geometry.rollout_latents // 5, lag_latents=0)
    fwd_session: Any = SimpleNamespace(
        inputs=req_inputs,
        next_chunk=0,
        av_plan=av_plan_100,
        audio_out=[],
        cache=None,
        decode=SimpleNamespace(close=lambda: None),
    )
    decoded_audio_len: list[int] = []

    def fake_generate(sess):
        count = int(sess.av_plan.latents(sess.next_chunk).numel())
        sess.audio_out.append(torch.zeros(1, 2, 32, count))
        return torch.zeros(1, 24, 5, 2, 2)

    def fake_decode_audio(latents):
        decoded_audio_len.append(int(latents.shape[-1]))
        return torch.zeros(2, 16), 32000

    monkeypatch.setattr(pipeline_mod, "parse_request", lambda *a, **kw: req_inputs)
    monkeypatch.setattr(pipe, "_reset_request_caches", lambda: None)
    monkeypatch.setattr(pipe, "_session", lambda _sid, _inp: fwd_session)
    monkeypatch.setattr(pipe, "_generate", fake_generate)
    monkeypatch.setattr(pipe, "_decode", lambda *_a, **_kw: None)
    monkeypatch.setattr(pipe, "_decode_audio", fake_decode_audio)
    monkeypatch.setattr(pipe, "close_ar_diffusion_session", lambda _sid: None)

    req = SimpleNamespace(num_reqs=1, prompts=[{"prompt": "hi"}], sampling_params=SimpleNamespace(), request_id="r1")
    pipe.forward(req)
    assert decoded_audio_len == [5 * 100 // 3]
