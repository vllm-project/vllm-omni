# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""CPU contract tests for SparkStreamer-H3 configuration and built-in registration."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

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
from vllm_omni.diffusion.models.sparkstreamer_h3 import attention, quantization, rola, runtime
from vllm_omni.diffusion.models.sparkstreamer_h3.config import (
    SparkStreamerConfig,
    apply_runtime_config,
    configure_single_card,
    reject_removed_switches,
    resolve_vae_two_phase,
)
from vllm_omni.diffusion.models.sparkstreamer_h3.ops import block_sparse as rola_sparse_exact
from vllm_omni.diffusion.registry import _DIFFUSION_MODELS, _NO_CACHE_ACCELERATION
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


def test_model_config_defaults_and_single_card_preset_do_not_mutate_environ():
    env_before = dict(os.environ)
    default_cfg = SparkStreamerConfig.from_model_config({})
    assert default_cfg.fast is False
    assert default_cfg.rola_lowrank is True
    assert default_cfg.history_chunks == 5
    assert default_cfg.offload_blocks == 0
    assert default_cfg.kv_offload == "0"

    single_cfg = SparkStreamerConfig.from_model_config(
        {
            "sparkstreamer_single_card": True,
            "sparkstreamer_fast": True,
        }
    )
    assert single_cfg.single_card is True
    assert single_cfg.fast is False
    assert single_cfg.offload_blocks == 50
    assert single_cfg.offload_mode == "streaming"
    assert single_cfg.adaln_offload is True
    assert single_cfg.vae_layerwise is True
    assert single_cfg.encoder_layerwise is True
    assert single_cfg.kv_offload == "auto"

    plan = configure_single_card({"sparkstreamer_single_card": True, "sparkstreamer_fast": True})
    assert plan["enabled"] is True
    assert plan["fast_forced_off"] is True
    assert plan["blocks"] == 50
    assert dict(os.environ) == env_before


def test_removed_ptq_and_invalid_two_phase_combinations_fail_fast():
    reject_removed_switches({})
    reject_removed_switches({"sparkstreamer_ptq": False})
    with pytest.raises(ValueError, match="sparkstreamer_ptq"):
        reject_removed_switches({"sparkstreamer_ptq": "kernels"})

    assert resolve_vae_two_phase({}) is False
    assert resolve_vae_two_phase({"sparkstreamer_vae_two_phase": True}, step_execution=False) is True
    with pytest.raises(ValueError, match="step execution"):
        resolve_vae_two_phase({"sparkstreamer_vae_two_phase": True}, step_execution=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_vae_two_phase({"sparkstreamer_vae_two_phase": True, "sparkstreamer_vae_layerwise": True})
    single_two_phase = SparkStreamerConfig.from_model_config(
        {"sparkstreamer_single_card": True, "sparkstreamer_vae_two_phase": True}
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_vae_two_phase(
            {"sparkstreamer_vae_two_phase": True},
            vae_layerwise=single_two_phase.vae_layerwise,
        )

    false_str_cfg = SparkStreamerConfig.from_model_config({"sparkstreamer_rola_enabled": "false"})
    assert false_str_cfg.rola_enabled is False
    assert false_str_cfg.to_model_config_overrides()["sparkstreamer_rola_enabled"] is False


def test_apply_runtime_config_propagates_to_submodules_and_resets_cleanly():
    custom = SparkStreamerConfig.from_model_config(
        {
            "sparkstreamer_fast": True,
            "sparkstreamer_fuse_rope_prope": True,
            "sparkstreamer_history_chunks": 3,
            "sparkstreamer_bsa_tma": True,
            "sparkstreamer_qat_gemm": "emulate",
            "sparkstreamer_rola_lowrank": False,
        }
    )
    try:
        apply_runtime_config(custom)
        assert attention.ENABLED is True
        assert attention._FUSE_ROPE_PROPE is True
        assert runtime.HISTORY_CHUNKS == 3
        assert attention._cache_mod.HISTORY_CHUNKS == 3
        assert runtime.kv_window_bytes(1, 10) == runtime.kv_window_bytes(1, 10, chunks=3)
        assert rola_sparse_exact._TMA is True
        assert quantization._QAT_GEMM_BACKEND == "emulate"
        assert rola._LOWRANK_ENABLED is False
    finally:
        apply_runtime_config(SparkStreamerConfig())
    assert attention.ENABLED is False
    assert attention._FUSE_ROPE_PROPE is False
    assert runtime.HISTORY_CHUNKS == 5
    assert attention._cache_mod.HISTORY_CHUNKS == 5
    assert rola_sparse_exact._TMA is False
    assert quantization._QAT_GEMM_BACKEND == "auto"
    assert rola._LOWRANK_ENABLED is True


def test_capture_with_resident_blocks_skips_graph_when_vae_layerwise_hooks_installed():
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.sparkstreamer_h3 import vae as vae_mod

    decoder = SimpleNamespace(
        vae=SimpleNamespace(model=SimpleNamespace(decoder=SimpleNamespace(_sparkar_layerwise_hooks=[object()]))),
    )
    assert vae_mod.capture_with_resident_blocks(decoder, 48, 84) is None


def test_to_model_config_overrides_does_not_clobber_trained_rola_contract():
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.sparkstreamer_h3.checkpoint import trained_rola_model_config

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
    resolved = trained_rola_model_config(merged, adapter)
    assert resolved["sparkstreamer_rola_enabled"] is True
    assert resolved["sparkstreamer_rola_dense_chunks"] == 2
    assert resolved["sparkstreamer_rola_provider"] == "triton"


def test_default_transformer_subfolder_and_prime_adaln_uses_parent_prefill(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm_omni.diffusion.models.sparkstreamer_h3 import pipeline as pipeline_mod
    from vllm_omni.model_extras.registry import get_transformer_config_subfolder

    assert get_transformer_config_subfolder("SparkStreamerH3Pipeline", model=None) == "transformer"
    assert not hasattr(pipeline_mod, "_BASE")
    assert not hasattr(pipeline_mod, "configure")

    called: list[int] = []

    def prefill(groups: list[torch.Tensor]) -> tuple[SimpleNamespace, ...]:
        called.append(len(groups))
        return tuple(SimpleNamespace(embedding=g, digest=f"d{i}") for i, g in enumerate(groups))

    pipe: Any = object.__new__(pipeline_mod.SparkStreamerH3Pipeline)
    pipe._cfg = SparkStreamerConfig(adaln_precompute=True)
    pipe.transformer = SimpleNamespace(
        adaln_cache=SimpleNamespace(max_bytes=1024, offload_weights=True),
        prefill_adaln_projections=prefill,
    )
    monkeypatch.setattr(
        pipeline_mod.fastpath,
        "build_plan",
        lambda tf, fast, layout, t, audio_t: SimpleNamespace(times=t, t_emb=t, digest="orig"),
    )
    fast = SimpleNamespace(times=[torch.tensor(0.2), torch.tensor(0.8)], one=torch.tensor(1.0), plans={})
    session = SimpleNamespace(layout=object(), audio_t=torch.tensor(1.0))
    pipe._prime_adaln(fast, session)
    assert called == [4]
    assert fast.plans[("nfe", 0)].digest == "d0"
    assert fast.plans[("commit",)].digest == "d2"

    pipe._cfg = SparkStreamerConfig(adaln_precompute=False)
    pipe._prime_adaln(fast, session)
    assert called == [4]


def test_serving_pipeline_fixes_fast_writer_cache_reset_relay_and_vae_device(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm_omni.diffusion.models.sparkstreamer_h3 import checkpoint
    from vllm_omni.diffusion.models.sparkstreamer_h3 import pipeline as pipeline_mod
    from vllm_omni.diffusion.models.sparkstreamer_h3.attention import FastState

    assert checkpoint.resolve(stage="6", adapter=None, has_writer=True).stage == "6"
    assert checkpoint.resolve(stage="auto", adapter=None, has_writer=True).stage == "6"
    assert (
        checkpoint.trained_rola_model_config({}, SimpleNamespace(rola_contract={"config": {}}))[
            "sparkstreamer_rola_provider"
        ]
        == "triton"
    )

    # 1) _reset_request_caches clears offloaded adaln_cache and _WINDOW_ROTARY_CACHE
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

    # 2) _decode_pool / _on_decode_stream target _vae_device instead of self.device
    seen_devices: list[Any] = []
    pipe.device = torch.device("cuda:0")
    pipe._vae_device = torch.device("cuda:1")
    pipe._decode_executor = None

    def make_stream(device: Any = None) -> SimpleNamespace:
        seen_devices.append(device)
        return SimpleNamespace()

    monkeypatch.setattr(torch.cuda, "Stream", make_stream)
    monkeypatch.setattr(
        pipeline_mod.current_omni_platform,
        "set_device",
        lambda device: seen_devices.append(device),
    )
    monkeypatch.setattr(torch.cuda, "stream", lambda s: __import__("contextlib").nullcontext())
    pool = pipe._decode_pool()
    try:
        assert pipe._on_decode_stream(lambda x: x + 1, 2) == 3
    finally:
        pool.shutdown(wait=True)
    assert seen_devices == [torch.device("cuda:1"), torch.device("cuda:1")]

    # 3) step_scheduler uses deterministic relay noise for step < _relay_steps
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
    # prev_time=0.5, clean=2.0 -> relay noise = (2 - 0.5*2)/0.5 = 2.0, next t=0.25 -> 0.25*2 + 0.75*2 = 2.0
    torch.testing.assert_close(state.latents, torch.tensor([[2.0, 4.0]]))
    # step 1 >= _relay_steps -> draws random _noise (99.0)
    pipe.step_scheduler(state, torch.zeros_like(state.latents))
    assert float(state.latents[0, 0]) > 50.0

    # 4) _generate_fast captures writer role when fast.sgf_plus is True (even when _sgf_plus is False)
    pipe._sgf_plus = False
    pipe._cfg = SparkStreamerConfig(sgf_plus_warmup=False)
    pipe.transformer = SimpleNamespace(blocks=[object()])
    pipe._ar_state = None
    predict_calls: list[tuple[bool, bool]] = []
    commit_fast_calls: list[bool] = []
    fast = FastState(
        viewmats=torch.zeros(1),
        intrinsics=torch.zeros(1),
        noise=torch.zeros(1, 24, 5, 2, 2),
        times=torch.tensor([0.5]),
        one=torch.tensor(1.0),
        group=None,
        rank=0,
        world=1,
        layers=1,
        sgf_plus=True,
        ready=True,
        warmed=False,
    )
    fast.prefix_kv[(False, 0)] = (torch.zeros(1), torch.zeros(1))
    session: Any = SimpleNamespace(
        fast=fast,
        next_chunk=0,
        layout=None,
        audio_t=torch.tensor(1.0),
        generator=torch.Generator().manual_seed(0),
        cache=SimpleNamespace(commit_chunk=lambda idx: None, abort=lambda: None),
    )

    def fake_predict(sess, lat, t, *, cache, commit=False, writes=None):
        predict_calls.append((commit, bool(writes)))
        fast.prefix_kv[(bool(writes), 0)] = (torch.zeros(1), torch.zeros(1))
        return torch.zeros_like(lat)

    def fake_predict_fast(sess, lat, t, *, cache, key, commit=False):
        commit_fast_calls.append(commit)
        return torch.zeros_like(lat)

    pipe._predict = fake_predict
    pipe._predict_fast = fake_predict_fast
    monkeypatch.setattr(pipeline_mod.fastpath, "CAPTURE", "warmup")
    out = pipe._generate_fast(session)
    assert out.shape == (1, 24, 5, 2, 2)
    # Warmup ran denoiser role (sgf_plus_warmup=False skipped writer warmup), so commit fell back to capture_prefix
    assert (True, True) in predict_calls
    assert True not in commit_fast_calls
