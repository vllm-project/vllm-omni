# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Tests for code predictor dtype alignment (fix for #2385).

Verifies that the code predictor handles dtype mismatches between input
tensors and model parameters without raising RuntimeError. This can happen
when model weights are loaded in float16/bfloat16 but upstream modules
produce float32 hidden states.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types

import pytest
import torch
import torch.nn.functional as F
from pytest_mock import MockerFixture
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeTalkerCodePredictorConfig,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# Direct file import to avoid vllm_omni.__init__ patch dependencies.
_MODELS = os.path.join(
    os.path.dirname(__file__),
    os.pardir,
    os.pardir,
    os.pardir,
    os.pardir,
    "vllm_omni",
    "model_executor",
    "models",
)
_BASE = os.path.join(_MODELS, "qwen3_tts")
_COMMON = os.path.join(_MODELS, "common")


def _load_module(name: str, filename: str):
    path = os.path.abspath(os.path.join(_BASE, filename))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # register before exec (needed for dataclasses etc.)
    spec.loader.exec_module(mod)
    return mod


def _build_mock_modules(mocker: MockerFixture) -> dict[str, object]:
    """Build the dict of modules to inject into sys.modules."""

    class NativeCustomOp(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return self.forward_native(*args, **kwargs)

    platforms_mock = mocker.MagicMock()
    platforms_mock.current_omni_platform.supports_torch_inductor.return_value = False
    platforms_mock.current_omni_platform.is_npu.return_value = False
    platforms_mock.current_omni_platform.is_xpu.return_value = False

    logger_mock = mocker.MagicMock()
    logger_mock.init_logger = lambda name: mocker.MagicMock()

    vllm_config_mod = mocker.MagicMock()
    vllm_config_mod.set_current_vllm_config = lambda cfg: mocker.MagicMock(
        __enter__=mocker.MagicMock(),
        __exit__=mocker.MagicMock(),
    )

    weight_utils_mock = mocker.MagicMock()
    weight_utils_mock.default_weight_loader = lambda p, w: None

    tts_pkg = types.ModuleType("vllm_omni.model_executor.models.qwen3_tts")
    tts_pkg.__path__ = [os.path.abspath(_BASE)]

    common_pkg = types.ModuleType("vllm_omni.model_executor.models.common")
    common_pkg.__path__ = [os.path.abspath(_COMMON)]

    models_pkg = types.ModuleType("vllm_omni.model_executor.models")
    models_pkg.__path__ = [os.path.abspath(_MODELS)]

    vllm_parallel_mock = mocker.MagicMock()
    vllm_parallel_mock.VocabParallelEmbedding = torch.nn.Embedding
    custom_op_mock = types.ModuleType("vllm_omni.diffusion.layers.custom_op")
    setattr(custom_op_mock, "CustomOp", NativeCustomOp)

    return {
        "vllm_omni": mocker.MagicMock(),
        "vllm_omni.platforms": platforms_mock,
        "vllm_omni.utils.torch_compile": mocker.MagicMock(),
        "vllm.logger": logger_mock,
        "vllm.config": mocker.MagicMock(),
        "vllm.config.vllm": vllm_config_mod,
        "vllm.model_executor.model_loader.weight_utils": weight_utils_mock,
        "vllm.model_executor.layers.vocab_parallel_embedding": vllm_parallel_mock,
        "vllm_omni.diffusion.layers.custom_op": custom_op_mock,
        "vllm_omni.model_executor": types.ModuleType("vllm_omni.model_executor"),
        "vllm_omni.model_executor.models": models_pkg,
        "vllm_omni.model_executor.models.common": common_pkg,
        "vllm_omni.model_executor.models.qwen3_tts": tts_pkg,
    }


def _load_target_classes(mocker: MockerFixture):
    """Load config and code predictor modules with mocked dependencies.

    Uses mocker.patch.dict to ensure sys.modules is always restored, even on failure.
    """
    mocks = _build_mock_modules(mocker)
    mocker.patch.dict(sys.modules, mocks)
    config_mod = _load_module(
        "vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts",
        "configuration_qwen3_tts.py",
    )
    sys.modules["vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts"] = config_mod

    # Load the shared common module (thin wrappers import from it)
    common_cp_path = os.path.abspath(os.path.join(_COMMON, "qwen3_code_predictor.py"))
    common_spec = importlib.util.spec_from_file_location(
        "vllm_omni.model_executor.models.common.qwen3_code_predictor", common_cp_path
    )
    assert common_spec is not None and common_spec.loader is not None
    common_cp_mod = importlib.util.module_from_spec(common_spec)
    sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"] = common_cp_mod
    common_spec.loader.exec_module(common_cp_mod)

    cp_mod = _load_module(
        "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code_predictor_vllm",
        "qwen3_tts_code_predictor_vllm.py",
    )

    return config_mod, cp_mod


@pytest.fixture
def loaded_target_classes(mocker: MockerFixture):
    config_mod, cp_mod = _load_target_classes(mocker)
    return (
        config_mod.Qwen3TTSTalkerCodePredictorConfig,
        config_mod.Qwen3TTSTalkerConfig,
        cp_mod.Qwen3TTSTalkerCodePredictorForConditionalGenerationVLLM,
        cp_mod.Qwen3TTSTalkerCodePredictorModelVLLM,
        cp_mod.CodePredictorWrapperConfig,
    )


def _make_tiny_config(loaded_target_classes) -> tuple:
    """Create minimal configs for a tiny code predictor model."""
    (
        qwen3_tts_talker_code_predictor_config,
        qwen3_tts_talker_config,
        _,
        _,
        _,
    ) = loaded_target_classes
    cp_config = qwen3_tts_talker_code_predictor_config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_code_groups=4,
        rms_norm_eps=1e-6,
    )
    talker_config = qwen3_tts_talker_config(
        hidden_size=32,
        num_code_groups=4,
    )
    return cp_config, talker_config


def _make_vllm_config(mocker: MockerFixture, max_num_seqs: int = 4):
    """Create a mock VllmConfig with scheduler_config."""
    vllm_config = mocker.MagicMock()
    vllm_config.scheduler_config.max_num_seqs = max_num_seqs
    return vllm_config


def test_npu_custom_ops_use_fused_norm_and_cached_rope(mocker: MockerFixture, loaded_target_classes) -> None:
    common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
    cp_config, _ = _make_tiny_config(loaded_target_classes)
    rms_calls = []

    def npu_rms_norm(hidden_states, weight, epsilon):
        rms_calls.append((hidden_states, weight, epsilon))
        return hidden_states + 1, None

    mocker.patch.object(common_mod.current_omni_platform, "is_npu", return_value=True)
    mocker.patch.object(
        common_mod,
        "torch_npu",
        types.SimpleNamespace(npu_rms_norm=npu_rms_norm),
        create=True,
    )

    hidden_states = torch.zeros(1, 2, cp_config.hidden_size, dtype=torch.float16)
    norm = common_mod._RMSNorm(cp_config.hidden_size, eps=cp_config.rms_norm_eps)
    torch.testing.assert_close(norm.forward_npu(hidden_states), hidden_states + 1)
    assert len(rms_calls) == 1
    assert rms_calls[0][2] == cp_config.rms_norm_eps

    rotary = common_mod._RotaryEmbedding(cp_config)
    assert rotary.cos_cached.shape == (cp_config.num_code_groups + 1, cp_config.head_dim)
    assert rotary.sin_cached.shape == rotary.cos_cached.shape
    position_ids = torch.tensor([[0, 2, 4]])
    cos, sin = rotary.forward_npu(hidden_states, position_ids)
    torch.testing.assert_close(cos, rotary.cos_cached[position_ids].to(torch.float16))
    torch.testing.assert_close(sin, rotary.sin_cached[position_ids].to(torch.float16))


@pytest.mark.parametrize(
    ("rope_kwargs", "expected_theta"),
    [
        pytest.param(
            {"rope_theta": 1_000_000.0},
            1_000_000.0,
            id="serialized_checkpoint",
        ),
        pytest.param(
            {
                "rope_theta": 10_000.0,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000.0},
            },
            1_000_000.0,
            id="nested_precedence",
        ),
        pytest.param({}, 10_000.0, id="default"),
    ],
)
def test_code_predictor_rotary_uses_qwen3_omni_rope_parameters(
    loaded_target_classes,
    rope_kwargs,
    expected_theta,
) -> None:
    """Follow Transformers 5 deserialization and precedence for Qwen3-Omni."""
    _ = loaded_target_classes
    config = Qwen3OmniMoeTalkerCodePredictorConfig(
        hidden_size=16,
        num_attention_heads=1,
        head_dim=16,
        num_code_groups=16,
        **rope_kwargs,
    )
    assert not hasattr(config, "rope_theta")
    assert config.rope_parameters["rope_theta"] == expected_theta
    common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]

    rotary = common_mod._RotaryEmbedding(config)

    expected = 1.0 / (expected_theta ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))
    torch.testing.assert_close(rotary.inv_freq, expected, rtol=0, atol=0)


@pytest.mark.parametrize("theta", [10_000.0, 1_000_000.0])
@pytest.mark.parametrize(
    "legacy_top_level_only",
    [False, True],
    ids=["normalized", "legacy_top_level"],
)
def test_code_predictor_rotary_preserves_qwen3_tts_rope_theta(
    loaded_target_classes,
    theta,
    legacy_top_level_only,
) -> None:
    """Keep the shared predictor compatible with current and legacy Qwen3-TTS."""
    config_class = loaded_target_classes[0]
    config = config_class(
        hidden_size=16,
        num_attention_heads=1,
        head_dim=16,
        num_code_groups=16,
        rope_theta=theta,
    )
    assert config.rope_parameters["rope_theta"] == theta
    if legacy_top_level_only:
        delattr(config, "rope_parameters")
    common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]

    rotary = common_mod._RotaryEmbedding(config)

    expected = 1.0 / (theta ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))
    torch.testing.assert_close(rotary.inv_freq, expected, rtol=0, atol=0)


class TestCodePredictorDtypeAlignment:
    """Test that code predictor buffers match model parameter dtype."""

    def test_ensure_buffers_uses_given_dtype(self, mocker: MockerFixture, loaded_target_classes) -> None:
        """_ensure_buffers should create proj_buf with the given dtype."""
        _, _, code_predictor_wrapper, _, _ = loaded_target_classes
        cp_config, talker_config = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker)

        predictor = code_predictor_wrapper(
            vllm_config=vllm_config,
            config=cp_config,
            talker_config=talker_config,
        )

        # Create buffer in float16
        predictor._ensure_buffers(torch.device("cpu"), torch.float16, 4)
        assert predictor._proj_buf is not None
        assert predictor._proj_buf.dtype == torch.float16

        # Re-create buffer in float32 (different dtype triggers re-allocation)
        predictor._ensure_buffers(torch.device("cpu"), torch.float32, 4)
        assert predictor._proj_buf.dtype == torch.float32

    def test_warmup_aligns_buffer_to_model_params(self, mocker: MockerFixture, loaded_target_classes) -> None:
        """_warmup_buckets should align proj_buf dtype to model parameters."""
        _, _, code_predictor_wrapper, _, _ = loaded_target_classes
        cp_config, talker_config = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker, max_num_seqs=2)

        predictor = code_predictor_wrapper(
            vllm_config=vllm_config,
            config=cp_config,
            talker_config=talker_config,
        )

        # Cast model to float16 (simulating vLLM loading weights in half precision)
        predictor = predictor.to(torch.float16)

        # Pre-create proj_buf with WRONG dtype (float32) — simulating the bug
        predictor._ensure_buffers(torch.device("cpu"), torch.float32, 2)
        assert predictor._proj_buf.dtype == torch.float32

        # Simulate _setup_compile having cached model dtype and compiled forward
        predictor._model_dtype = torch.float16
        predictor._compiled_model_fwd = predictor.model.forward

        # Ensure NPU path is not taken on non-NPU hardware
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(common_mod.current_omni_platform, "is_npu", return_value=False)

        # _warmup_buckets should fix the dtype mismatch
        predictor._warmup_buckets()

        assert predictor._proj_buf.dtype == torch.float16

    def test_setup_compile_caches_model_dtype(self, mocker: MockerFixture, loaded_target_classes) -> None:
        """_setup_compile should cache model parameter dtype."""
        _, _, code_predictor_wrapper, _, _ = loaded_target_classes
        cp_config, talker_config = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker, max_num_seqs=2)
        vllm_config.additional_config = {"code_predictor_kv_cache": True}

        predictor = code_predictor_wrapper(
            vllm_config=vllm_config,
            config=cp_config,
            talker_config=talker_config,
        )
        predictor = predictor.to(torch.float16)

        assert predictor._model_dtype is None
        # Ensure NPU path is not taken on non-NPU hardware
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(common_mod.current_omni_platform, "is_npu", return_value=False)
        mocker.patch.object(common_mod.current_omni_platform, "is_cuda", return_value=False)
        predictor._setup_compile()
        assert predictor._model_dtype == torch.float16
        assert not predictor._kv_cache_enabled

    def test_setup_compile_uses_eager_on_xpu(self, mocker: MockerFixture, loaded_target_classes) -> None:
        """XPU should avoid the torch.compile path used by CUDA."""
        _, _, code_predictor_wrapper, _, _ = loaded_target_classes
        cp_config, talker_config = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker, max_num_seqs=2)

        predictor = code_predictor_wrapper(
            vllm_config=vllm_config,
            config=cp_config,
            talker_config=talker_config,
        )

        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(common_mod.current_omni_platform, "is_cuda", return_value=False)
        mocker.patch.object(common_mod.current_omni_platform, "supports_torch_inductor", return_value=True)
        mocker.patch.object(common_mod.current_omni_platform, "is_xpu", return_value=True)
        compile_mock = mocker.patch.object(common_mod.torch, "compile")

        predictor._setup_compile()

        compile_mock.assert_not_called()
        assert predictor._compiled_model_fwd == predictor.model.forward
        assert not predictor._kv_cache_enabled

    def test_forward_with_mismatched_input_dtype(self, mocker: MockerFixture, loaded_target_classes) -> None:
        """forward() should not crash when inputs are float32 but model is float16."""
        _, _, code_predictor_wrapper, _, _ = loaded_target_classes
        cp_config, talker_config = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker, max_num_seqs=2)

        predictor = code_predictor_wrapper(
            vllm_config=vllm_config,
            config=cp_config,
            talker_config=talker_config,
        )

        # Model in float16
        predictor = predictor.to(torch.float16)

        bsz = 1
        num_groups = cp_config.num_code_groups
        hidden = talker_config.hidden_size

        # Inputs in float32 (simulating the dtype mismatch from #2385)
        layer0_code = torch.zeros(bsz, dtype=torch.long)
        layer0_embed = torch.randn(bsz, hidden, dtype=torch.float32)
        last_talker_hidden = torch.randn(bsz, hidden, dtype=torch.float32)

        # This should NOT raise RuntimeError about dtype mismatch
        result = predictor(
            layer0_code=layer0_code,
            layer0_embed=layer0_embed,
            last_talker_hidden=last_talker_hidden,
            do_sample=False,
        )

        assert result.shape == (bsz, num_groups)
        assert result.dtype == torch.long

    def test_forward_generator_controls_sampling(self, mocker: MockerFixture, loaded_target_classes) -> None:
        _, _, code_predictor_wrapper, _, _ = loaded_target_classes
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(common_mod.current_omni_platform, "is_npu", return_value=False)
        cp_config, talker_config = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker, max_num_seqs=2)

        predictor = code_predictor_wrapper(
            vllm_config=vllm_config,
            config=cp_config,
            talker_config=talker_config,
        )
        predictor._wrapper_config.use_cuda_graphs = False

        bsz = 1
        hidden = talker_config.hidden_size
        torch.manual_seed(123)
        layer0_code = torch.zeros(bsz, dtype=torch.long)
        layer0_embed = torch.randn(bsz, hidden)
        last_talker_hidden = torch.randn(bsz, hidden)

        first_generator = torch.Generator(device=layer0_code.device)
        first_generator.manual_seed(1234)
        second_generator = torch.Generator(device=layer0_code.device)
        second_generator.manual_seed(1234)
        different_generator = torch.Generator(device=layer0_code.device)
        different_generator.manual_seed(4321)

        first = predictor(
            layer0_code=layer0_code,
            layer0_embed=layer0_embed,
            last_talker_hidden=last_talker_hidden,
            do_sample=True,
            temperature=0.9,
            top_k=50,
            top_p=1.0,
            generator=first_generator,
        )
        second = predictor(
            layer0_code=layer0_code,
            layer0_embed=layer0_embed,
            last_talker_hidden=last_talker_hidden,
            do_sample=True,
            temperature=0.9,
            top_k=50,
            top_p=1.0,
            generator=second_generator,
        )
        different = predictor(
            layer0_code=layer0_code,
            layer0_embed=layer0_embed,
            last_talker_hidden=last_talker_hidden,
            do_sample=True,
            temperature=0.9,
            top_k=50,
            top_p=1.0,
            generator=different_generator,
        )

        assert torch.equal(first, second)
        assert not torch.equal(first[:, 1:], different[:, 1:])


class TestCodePredictorPerRowGenerators:
    """Seeded requests must stay deterministic inside a multi-row batch (#4883)."""

    def _make_predictor(self, mocker: MockerFixture, loaded_target_classes):
        _, _, code_predictor_wrapper, _, _ = loaded_target_classes
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(common_mod.current_omni_platform, "is_npu", return_value=False)
        cp_config, talker_config = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker, max_num_seqs=4)
        predictor = code_predictor_wrapper(
            vllm_config=vllm_config,
            config=cp_config,
            talker_config=talker_config,
        )
        predictor._wrapper_config.use_cuda_graphs = False
        return predictor, talker_config

    def test_multinomial_per_row_matches_single_row_draws(self, mocker: MockerFixture, loaded_target_classes) -> None:
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        multinomial = common_mod.CodePredictorWrapper._multinomial
        torch.manual_seed(7)
        probs = torch.softmax(torch.randn(3, 64), dim=-1)

        def seeded(seed: int) -> torch.Generator:
            generator = torch.Generator(device=probs.device)
            generator.manual_seed(seed)
            return generator

        batched = multinomial(probs, None, [seeded(11), None, seeded(22)])
        assert batched.shape == (3, 1)
        # Each seeded row must reproduce a standalone draw from the same seed,
        # independent of what the other rows in the batch consume.
        assert torch.equal(batched[0:1], torch.multinomial(probs[0:1], num_samples=1, generator=seeded(11)))
        assert torch.equal(batched[2:3], torch.multinomial(probs[2:3], num_samples=1, generator=seeded(22)))

    def test_forward_per_row_generators_are_row_independent(self, mocker: MockerFixture, loaded_target_classes) -> None:
        predictor, talker_config = self._make_predictor(mocker, loaded_target_classes)
        hidden = talker_config.hidden_size
        torch.manual_seed(123)
        row_embed = torch.randn(1, hidden)
        row_hidden = torch.randn(1, hidden)
        # Three identical rows: two share a seed, one differs.
        layer0_code = torch.zeros(3, dtype=torch.long)
        layer0_embed = row_embed.expand(3, hidden).contiguous()
        last_talker_hidden = row_hidden.expand(3, hidden).contiguous()

        def seeded(seed: int) -> torch.Generator:
            generator = torch.Generator(device=layer0_code.device)
            generator.manual_seed(seed)
            return generator

        def run(generators):
            return predictor(
                layer0_code=layer0_code,
                layer0_embed=layer0_embed,
                last_talker_hidden=last_talker_hidden,
                do_sample=True,
                temperature=0.9,
                top_k=50,
                top_p=1.0,
                generators=generators,
            )

        first = run([seeded(1234), seeded(1234), seeded(4321)])
        second = run([seeded(1234), seeded(1234), seeded(4321)])

        # Same per-row seeds -> the whole batch reproduces across calls.
        assert torch.equal(first, second)
        # Identical inputs + identical seeds -> identical rows within a call.
        assert torch.equal(first[0], first[1])
        # A different seed on the same inputs must diverge in the residual layers.
        assert not torch.equal(first[0, 1:], first[2, 1:])

    def test_forward_rejects_mismatched_generators_length(self, mocker: MockerFixture, loaded_target_classes) -> None:
        predictor, talker_config = self._make_predictor(mocker, loaded_target_classes)
        hidden = talker_config.hidden_size
        with pytest.raises(ValueError, match="one entry per row"):
            predictor(
                layer0_code=torch.zeros(2, dtype=torch.long),
                layer0_embed=torch.randn(2, hidden),
                last_talker_hidden=torch.randn(2, hidden),
                generators=[torch.Generator()],
            )


@pytest.mark.parametrize("fused_requested", [False, True])
@pytest.mark.parametrize("invalid_input", ["uniforms", "generators"])
def test_sampling_contract_rejected_before_dispatch(mocker, loaded_target_classes, fused_requested, invalid_input):
    predictor, talker_config = TestCodePredictorPerRowGenerators()._make_predictor(mocker, loaded_target_classes)
    predictor._fused_requested = fused_requested
    predictor._fused = mocker.Mock()
    setup = mocker.patch.object(predictor, "_setup_compile")
    uniforms = torch.full((2, 3, 1 if invalid_input == "uniforms" else 64), 0.5)
    generators = [torch.Generator()] if invalid_input == "generators" else None
    with pytest.raises(ValueError, match="sample_uniforms must have shape|one entry per row"):
        predictor(
            torch.zeros(2, dtype=torch.long),
            torch.randn(2, talker_config.hidden_size),
            torch.randn(2, talker_config.hidden_size),
            sample_uniforms=uniforms,
            generators=generators,
        )
    setup.assert_not_called()
    predictor._fused.assert_not_called()


class TestCodePredictorModelDtype:
    """Test the inner model forward with different dtypes."""

    @pytest.mark.parametrize(
        ("device_type", "expect_fp32"),
        [("cpu", False), ("npu", False), ("xpu", True), ("musa", True), ("cuda", True)],
    )
    def test_fp32_fallback_excludes_cpu_and_npu(
        self,
        mocker: MockerFixture,
        loaded_target_classes,
        device_type: str,
        expect_fp32: bool,
    ) -> None:
        """The stability fallback preserves accelerator behavior except on NPU."""
        _, _, _, code_predictor_model, _ = loaded_target_classes
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]

        inputs = mocker.MagicMock()
        inputs.dtype = torch.float16
        inputs.device.type = device_type
        fp32_inputs = mocker.MagicMock()
        fp32_inputs.device.type = device_type
        inputs.float.return_value = fp32_inputs
        model = object.__new__(code_predictor_model)
        torch.nn.Module.__init__(model)
        model.rotary_emb = mocker.Mock(return_value=None)
        model.layers = []
        model.norm = mocker.Mock(side_effect=lambda hidden_states: hidden_states)
        autocast = mocker.patch.object(
            common_mod.torch.amp,
            "autocast",
            return_value=mocker.MagicMock(
                __enter__=mocker.Mock(),
                __exit__=mocker.Mock(return_value=False),
            ),
        )

        code_predictor_model.forward(model, inputs, mocker.MagicMock())

        if expect_fp32:
            inputs.float.assert_called_once_with()
        else:
            inputs.float.assert_not_called()
        autocast.assert_called_once_with(
            device_type,
            enabled=expect_fp32,
            dtype=torch.float32,
        )

    def test_model_forward_float16(self, loaded_target_classes) -> None:
        """Inner model forward should work in float16."""
        _, _, _, code_predictor_model, _ = loaded_target_classes
        cp_config, _ = _make_tiny_config(loaded_target_classes)
        model = code_predictor_model(cp_config, embedding_dim=32).to(torch.float16)

        bsz, seq_len = 1, 4
        inputs = torch.randn(bsz, seq_len, 32, dtype=torch.float16)
        pos_ids = torch.arange(seq_len).unsqueeze(0).expand(bsz, -1)

        output = model(inputs, pos_ids)
        assert output.dtype == torch.float16
        assert output.shape == (bsz, seq_len, 32)

    def test_model_forward_float32(self, loaded_target_classes) -> None:
        """Inner model forward should work in float32."""
        _, _, _, code_predictor_model, _ = loaded_target_classes
        cp_config, _ = _make_tiny_config(loaded_target_classes)
        model = code_predictor_model(cp_config, embedding_dim=32).to(torch.float32)

        bsz, seq_len = 1, 4
        inputs = torch.randn(bsz, seq_len, 32, dtype=torch.float32)
        pos_ids = torch.arange(seq_len).unsqueeze(0).expand(bsz, -1)

        output = model(inputs, pos_ids)
        assert output.dtype == torch.float32
        assert output.shape == (bsz, seq_len, 32)


class TestCodePredictorGraphReplay:
    """Test nested device graph handling for the shared code predictor."""

    @pytest.mark.parametrize("is_capturing", [False, True])
    def test_npu_outer_capture_skips_inner_graph_replay(
        self,
        mocker: MockerFixture,
        loaded_target_classes,
        is_capturing: bool,
    ) -> None:
        _, _, code_predictor_wrapper, _, code_predictor_wrapper_config = loaded_target_classes
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]

        predictor = object.__new__(code_predictor_wrapper)
        torch.nn.Module.__init__(predictor)
        predictor._fused_requested = False
        predictor._frame_graph_requested = False
        predictor._fused = None
        predictor._num_groups = 3
        predictor._model_dtype = torch.float32
        predictor._setup_compile = mocker.Mock()
        predictor._padded_bsz = mocker.Mock(side_effect=lambda bsz: bsz)
        predictor._ensure_buffers = mocker.Mock()
        predictor._proj_buf = torch.zeros(1, 4, 4)
        predictor.small_to_mtp_projection = torch.nn.Identity()
        regular_output = torch.zeros(1, 4, 4)
        predictor._compiled_model_fwd = mocker.Mock(return_value=regular_output)
        predictor._lm_heads_list = [
            torch.nn.Linear(4, 8, bias=False),
            torch.nn.Linear(4, 8, bias=False),
        ]
        predictor._codec_embeds_list = [torch.nn.Embedding(8, 4)]
        predictor._wrapper_config = code_predictor_wrapper_config(
            sampling_mode="per_call",
            return_proj_buf=False,
        )
        predictor._frame_cache = None
        predictor._prefix_graphs_enabled = False
        predictor._prefix_reprefill_enabled = False
        predictor._bucket_pos_ids = {1: torch.arange(4).unsqueeze(0)}
        graph = mocker.Mock()
        graph_output = torch.zeros(1, 4, 4)
        predictor._device_graphs = {1: (graph, graph_output)}

        mocker.patch.object(common_mod.current_omni_platform, "is_npu", return_value=True)
        npu_mock = mocker.MagicMock()
        npu_mock.is_current_stream_capturing.return_value = is_capturing
        mocker.patch.object(common_mod.torch, "npu", npu_mock, create=True)

        result = predictor(
            layer0_code=torch.zeros(1, dtype=torch.long),
            layer0_embed=torch.zeros(1, 4),
            last_talker_hidden=torch.zeros(1, 4),
            do_sample=False,
        )

        assert result.shape == (1, 3)
        npu_mock.is_current_stream_capturing.assert_called_once_with()
        if is_capturing:
            graph.replay.assert_not_called()
            assert predictor._compiled_model_fwd.call_count == 2
        else:
            assert graph.replay.call_count == 2
            predictor._compiled_model_fwd.assert_not_called()


def test_npu_setup_captures_frame_graph_after_warmup(mocker, loaded_target_classes):
    _, _, wrapper_class, _, _ = loaded_target_classes
    common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
    predictor = object.__new__(wrapper_class)
    torch.nn.Module.__init__(predictor)
    predictor._compiled_model_fwd = None
    predictor._kv_requested = False
    calls = []

    def prepare(self):
        calls.append("warmup")
        self._compiled_model_fwd = lambda: None

    mocker.patch.object(common_mod.current_omni_platform, "is_cuda", return_value=False)
    mocker.patch.object(common_mod.CodePredictorWrapper, "_setup_compile", prepare)
    predictor._capture_frame_graphs = mocker.Mock(side_effect=lambda: calls.append("capture"))
    predictor._setup_compile()
    predictor._setup_compile()
    assert calls == ["warmup", "capture"]


class TestCodePredictorWrapperConfig:
    """Test wrapper configuration for different models."""

    def test_omni_config(self, loaded_target_classes) -> None:
        """Qwen3-Omni uses correct wrapper config."""
        _, _, _, _, code_predictor_wrapper_config = loaded_target_classes
        config = code_predictor_wrapper_config(
            use_cuda_graphs=False,
            use_parallel_embedding=True,
            use_projection=False,
            return_proj_buf=True,
            sampling_mode="stored",
        )
        assert config.use_cuda_graphs is False
        assert config.use_parallel_embedding is True
        assert config.return_proj_buf is True
        assert config.sampling_mode == "stored"

    def test_tts_config(self, loaded_target_classes) -> None:
        """Qwen3-TTS uses correct wrapper config."""
        _, _, _, _, code_predictor_wrapper_config = loaded_target_classes
        config = code_predictor_wrapper_config(
            use_cuda_graphs=True,
            use_parallel_embedding=False,
            use_projection=True,
            return_proj_buf=False,
            sampling_mode="per_call",
        )
        assert config.use_cuda_graphs is True
        assert config.use_parallel_embedding is False
        assert config.return_proj_buf is False
        assert config.sampling_mode == "per_call"

    def test_prefix_graph_config_helpers(self, loaded_target_classes) -> None:
        """Prefix graph helpers parse deploy config values and keep valid seq lens only."""
        _ = loaded_target_classes
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        wrapper_cls = common_mod.CodePredictorWrapper

        assert wrapper_cls._parse_positive_int_set("64; 128,0,-1") == {
            64,
            128,
        }
        assert wrapper_cls._parse_positive_int_set([2, "4", 0]) == {2, 4}
        with pytest.raises(ValueError, match="Invalid positive int config value 'bad'"):
            wrapper_cls._parse_positive_int_set("2,bad")

        wrapper = object.__new__(wrapper_cls)
        wrapper._prefix_graph_seq_lens = {1, 2, 4, 8, 99}
        assert wrapper._prefix_seq_lens(6) == [2, 4]

    def test_prefix_graph_env_requires_cuda_graphs(
        self,
        mocker: MockerFixture,
        loaded_target_classes,
    ) -> None:
        """Avoid prefix warmup on shared code-predictor users that disable CUDA graphs."""
        _ = loaded_target_classes
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(common_mod.current_omni_platform, "is_npu", return_value=False)

        cp_config, _ = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker, max_num_seqs=2)
        vllm_config.model_config.stage_connector_config = {
            "extra": {
                "code_predictor_prefix_graphs": True,
                "code_predictor_prefix_graph_buckets": [2],
                "code_predictor_prefix_graph_seq_lens": "2,3",
            }
        }

        no_graph_wrapper = common_mod.CodePredictorWrapper(
            vllm_config=vllm_config,
            cp_config=cp_config,
            wrapper_config=common_mod.CodePredictorWrapperConfig(use_cuda_graphs=False),
        )
        assert no_graph_wrapper._prefix_graphs_enabled is False
        assert no_graph_wrapper._prefix_graph_buckets == {2}
        assert no_graph_wrapper._prefix_graph_seq_lens == {2, 3}

        graph_wrapper = common_mod.CodePredictorWrapper(
            vllm_config=vllm_config,
            cp_config=cp_config,
            wrapper_config=common_mod.CodePredictorWrapperConfig(use_cuda_graphs=True),
        )
        assert graph_wrapper._prefix_graphs_enabled is True


class TestGumbelMaxSampling:
    """Sanity tests for the shared Gumbel-max sampling helper."""

    @staticmethod
    def _sample(logits: torch.Tensor, generator=None) -> torch.Tensor:
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        return common_mod.CodePredictorWrapper._sample_codes_gumbel(logits, generator=generator)

    def test_gumbel_max_picks_unique_high_logit(self, loaded_target_classes) -> None:
        """If one logit is dominant, Gumbel-max must always pick it."""
        torch.manual_seed(0)
        bsz, vocab = 4, 64
        logits = torch.full((bsz, vocab), -1e4)
        logits[:, 7] = 0.0  # only finite entry
        out = self._sample(logits)
        assert out.shape == (bsz, 1)
        assert torch.equal(out.squeeze(-1), torch.full((bsz,), 7, dtype=torch.long))

    def test_gumbel_max_handles_single_finite_entry_rows(self, loaded_target_classes) -> None:
        """Degenerate rows with one surviving finite entry should still return
        a valid index instead of tripping multinomial-style asserts."""
        bsz, vocab = 2, 8
        logits = torch.full((bsz, vocab), float("-inf"))
        logits[0, 3] = 0.0
        logits[1, 5] = 0.0
        out = self._sample(logits)
        assert out[0].item() == 3
        assert out[1].item() == 5

    def test_gumbel_max_generator_makes_results_reproducible(self, loaded_target_classes) -> None:
        """Same ``Generator.manual_seed`` should produce identical samples."""
        torch.manual_seed(0)
        logits = torch.randn(8, 32)
        g1 = torch.Generator()
        g1.manual_seed(123)
        g2 = torch.Generator()
        g2.manual_seed(123)
        g3 = torch.Generator()
        g3.manual_seed(456)
        s1 = self._sample(logits, generator=g1)
        s2 = self._sample(logits, generator=g2)
        s3 = self._sample(logits, generator=g3)
        assert torch.equal(s1, s2)
        # Different seeds must (almost surely) yield a different sequence.
        assert not torch.equal(s1, s3)

    def test_gumbel_max_per_row_generators_match_individual_rows(self, loaded_target_classes) -> None:
        """A per-row generator list should preserve row independence."""
        torch.manual_seed(11)
        logits = torch.randn(3, 16)
        seeds = [101, 202, 303]
        batched_generators = []
        expected_rows = []
        for row, seed in enumerate(seeds):
            row_generator = torch.Generator()
            row_generator.manual_seed(seed)
            batched_generators.append(row_generator)

            solo_generator = torch.Generator()
            solo_generator.manual_seed(seed)
            expected_rows.append(self._sample(logits[row : row + 1], generator=solo_generator))

        batched = self._sample(logits, generator=batched_generators)
        expected = torch.cat(expected_rows, dim=0)
        assert torch.equal(batched, expected)

    def test_gumbel_max_rejects_generator_length_mismatch(self, loaded_target_classes) -> None:
        logits = torch.randn(2, 8)
        generators = [torch.Generator()]
        with pytest.raises(ValueError, match="Expected 2 per-row generators"):
            self._sample(logits, generator=generators)

    def test_gumbel_max_distribution_matches_softmax(self, loaded_target_classes) -> None:
        """Empirical frequency under Gumbel-max should be close to the
        softmax probability mass.  Loose tolerance because we draw a
        finite number of samples."""
        torch.manual_seed(7)
        vocab = 16
        logits = torch.randn(vocab) * 2.0
        target = F.softmax(logits, dim=-1, dtype=torch.float32)

        n_draws = 20000
        batched_logits = logits.unsqueeze(0).expand(n_draws, vocab).contiguous()
        samples = self._sample(batched_logits).squeeze(-1)
        empirical = torch.bincount(samples, minlength=vocab).float() / n_draws
        # L1 distance under 0.03 with 20k draws is comfortable for vocab=16.
        assert (empirical - target).abs().sum().item() < 0.05


class TestCodePredictorFusedProjections:
    """Reference tests for the fused qkv_proj / gate_up_proj paths.

    These CPU tests confirm that the packed projections implement the same
    linear algebra as the unfused reference under this setup. GPU executions
    may still diverge at the bit level when kernel choices change.
    """

    def test_fused_qkv_matches_separate(self, loaded_target_classes) -> None:
        torch.manual_seed(0)
        hidden = 32
        num_heads, num_kv_heads, head_dim = 4, 2, 8
        q_size = num_heads * head_dim
        kv_size = num_kv_heads * head_dim
        x = torch.randn(2, 5, hidden)

        q = torch.nn.Linear(hidden, q_size, bias=False)
        k = torch.nn.Linear(hidden, kv_size, bias=False)
        v = torch.nn.Linear(hidden, kv_size, bias=False)
        fused = torch.nn.Linear(hidden, q_size + 2 * kv_size, bias=False)
        with torch.no_grad():
            fused.weight.copy_(torch.cat([q.weight, k.weight, v.weight], dim=0))

        ref_q, ref_k, ref_v = q(x), k(x), v(x)
        out_q, out_k, out_v = fused(x).split([q_size, kv_size, kv_size], dim=-1)
        assert torch.equal(ref_q, out_q)
        assert torch.equal(ref_k, out_k)
        assert torch.equal(ref_v, out_v)

    def test_attention_split_redensifies_kv_slices(self, loaded_target_classes) -> None:
        cp_config, _ = _make_tiny_config(loaded_target_classes)
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        attn = common_mod.CodePredictorAttention(cp_config)

        qkv = torch.randn(2, 5, attn._q_size + 2 * attn._kv_size)
        q_ref, k_ref, v_ref = qkv.split([attn._q_size, attn._kv_size, attn._kv_size], dim=-1)
        q_raw, k_raw, v_raw = attn._split_qkv(qkv)

        assert torch.equal(q_raw, q_ref)
        assert torch.equal(k_raw, k_ref)
        assert torch.equal(v_raw, v_ref)
        assert k_raw.is_contiguous()
        assert v_raw.is_contiguous()

    def test_fused_gate_up_matches_separate(self, loaded_target_classes) -> None:
        torch.manual_seed(1)
        hidden, intermediate = 32, 64
        x = torch.randn(2, 5, hidden)

        g = torch.nn.Linear(hidden, intermediate, bias=False)
        u = torch.nn.Linear(hidden, intermediate, bias=False)
        fused = torch.nn.Linear(hidden, 2 * intermediate, bias=False)
        with torch.no_grad():
            fused.weight.copy_(torch.cat([g.weight, u.weight], dim=0))

        ref_g, ref_u = g(x), u(x)
        out_g, out_u = fused(x).split([intermediate, intermediate], dim=-1)
        torch.testing.assert_close(ref_g, out_g)
        torch.testing.assert_close(ref_u, out_u)

    def test_load_weights_repacks_hf_shards(self, mocker: MockerFixture, loaded_target_classes) -> None:
        """``load_weights`` must transparently re-pack HF q/k/v and gate/up
        shards into the fused ``qkv_proj`` and ``gate_up_proj`` weights."""
        _, _, _, code_predictor_model, _ = loaded_target_classes
        cp_config, _ = _make_tiny_config(loaded_target_classes)
        model = code_predictor_model(cp_config, embedding_dim=cp_config.hidden_size)

        # The test harness mocks ``default_weight_loader`` as a no-op; install a
        # real copier so this test verifies both the returned names and the
        # packed parameter values/order.
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(
            common_mod,
            "default_weight_loader",
            lambda param, weight: param.data.copy_(weight),
        )

        # Build a synthetic "HF checkpoint" that exposes separate q/k/v
        # and gate/up shards, mirroring what HuggingFace ships.
        param_dict = dict(model.named_parameters(remove_duplicate=False))
        weights: list[tuple[str, torch.Tensor]] = []
        expected_fused: dict[str, torch.Tensor] = {}
        torch.manual_seed(42)
        for name, param in param_dict.items():
            if name.endswith(".self_attn.qkv_proj.weight"):
                prefix = name[: -len(".qkv_proj.weight")]
                num_heads = cp_config.num_attention_heads
                num_kv_heads = cp_config.num_key_value_heads
                head_dim = cp_config.head_dim
                q_size = num_heads * head_dim
                kv_size = num_kv_heads * head_dim
                hidden = cp_config.hidden_size
                q_w = torch.randn(q_size, hidden)
                k_w = torch.randn(kv_size, hidden)
                v_w = torch.randn(kv_size, hidden)
                weights.append((f"{prefix}.q_proj.weight", q_w))
                weights.append((f"{prefix}.k_proj.weight", k_w))
                weights.append((f"{prefix}.v_proj.weight", v_w))
                expected_fused[name] = torch.cat([q_w, k_w, v_w], dim=0)
            elif name.endswith(".mlp.gate_up_proj.weight"):
                prefix = name[: -len(".gate_up_proj.weight")]
                inter = cp_config.intermediate_size
                hidden = cp_config.hidden_size
                gate_w = torch.randn(inter, hidden)
                up_w = torch.randn(inter, hidden)
                weights.append((f"{prefix}.gate_proj.weight", gate_w))
                weights.append((f"{prefix}.up_proj.weight", up_w))
                expected_fused[name] = torch.cat([gate_w, up_w], dim=0)
            else:
                # Pass-through parameters (norms, embeddings, o_proj, down_proj).
                weights.append((name, torch.randn_like(param)))

        loaded = model.load_weights(weights)
        after = dict(model.named_parameters(remove_duplicate=False))
        assert expected_fused, "test config must contain at least one fused projection layer"
        for fname, expected in expected_fused.items():
            assert fname in loaded, f"{fname} was not assembled by load_weights"
            assert torch.equal(after[fname], expected), f"{fname} does not match the packed shard order"

    def test_load_weights_repacks_bias_shards(self, mocker: MockerFixture, loaded_target_classes) -> None:
        """When ``attention_bias=True``, the q/k/v ``.bias`` shards must be
        concatenated into ``qkv_proj.bias`` instead of being dropped (which
        would leave the fused bias randomly initialized)."""
        _, _, _, code_predictor_model, _ = loaded_target_classes
        cp_config, _ = _make_tiny_config(loaded_target_classes)
        cp_config.attention_bias = True
        model = code_predictor_model(cp_config, embedding_dim=cp_config.hidden_size)

        # The test harness mocks ``default_weight_loader`` as a no-op; install a
        # real copier so we can assert the packed values land on the parameter.
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(
            common_mod,
            "default_weight_loader",
            lambda param, weight: param.data.copy_(weight),
        )

        param_dict = dict(model.named_parameters(remove_duplicate=False))
        weights: list[tuple[str, torch.Tensor]] = []
        expected_bias: dict[str, torch.Tensor] = {}
        torch.manual_seed(11)
        for name, param in param_dict.items():
            if name.endswith(".self_attn.qkv_proj.weight"):
                prefix = name[: -len(".qkv_proj.weight")]
                q_size = cp_config.num_attention_heads * cp_config.head_dim
                kv_size = cp_config.num_key_value_heads * cp_config.head_dim
                hidden = cp_config.hidden_size
                q_w, k_w, v_w = (torch.randn(s, hidden) for s in (q_size, kv_size, kv_size))
                q_b, k_b, v_b = (torch.randn(s) for s in (q_size, kv_size, kv_size))
                weights.append((f"{prefix}.q_proj.weight", q_w))
                weights.append((f"{prefix}.k_proj.weight", k_w))
                weights.append((f"{prefix}.v_proj.weight", v_w))
                weights.append((f"{prefix}.q_proj.bias", q_b))
                weights.append((f"{prefix}.k_proj.bias", k_b))
                weights.append((f"{prefix}.v_proj.bias", v_b))
                expected_bias[f"{prefix}.qkv_proj.bias"] = torch.cat([q_b, k_b, v_b], dim=0)
            elif name.endswith(".mlp.gate_up_proj.weight"):
                prefix = name[: -len(".gate_up_proj.weight")]
                inter, hidden = cp_config.intermediate_size, cp_config.hidden_size
                weights.append((f"{prefix}.gate_proj.weight", torch.randn(inter, hidden)))
                weights.append((f"{prefix}.up_proj.weight", torch.randn(inter, hidden)))
            elif name.endswith(".qkv_proj.bias"):
                # Fused target is assembled from the q/k/v bias shards above; a
                # real HF checkpoint never ships a qkv_proj.bias tensor directly.
                continue
            else:
                weights.append((name, torch.randn_like(param)))

        loaded = model.load_weights(weights)
        after = dict(model.named_parameters())
        assert expected_bias, "test config must contain at least one qkv layer"
        for bname, exp in expected_bias.items():
            assert bname in loaded, f"{bname} bias was not assembled by load_weights"
            assert torch.equal(after[bname], exp), f"{bname} does not match the packed q/k/v bias"

    def test_wrapper_load_weights_handles_model_prefixed_shards(
        self,
        mocker: MockerFixture,
        loaded_target_classes,
    ) -> None:
        _, _, code_predictor_wrapper, _, _ = loaded_target_classes
        cp_config, talker_config = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker)
        predictor = code_predictor_wrapper(
            vllm_config=vllm_config,
            config=cp_config,
            talker_config=talker_config,
        )

        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(
            common_mod,
            "default_weight_loader",
            lambda param, weight: param.data.copy_(weight),
        )

        param_dict = dict(predictor.named_parameters(remove_duplicate=False))
        weights: list[tuple[str, torch.Tensor]] = []
        expected_fused: dict[str, torch.Tensor] = {}
        torch.manual_seed(7)
        for name, param in param_dict.items():
            if name.endswith(".self_attn.qkv_proj.weight"):
                prefix = name[: -len(".qkv_proj.weight")]
                q_size = cp_config.num_attention_heads * cp_config.head_dim
                kv_size = cp_config.num_key_value_heads * cp_config.head_dim
                hidden = cp_config.hidden_size
                q_w = torch.randn(q_size, hidden)
                k_w = torch.randn(kv_size, hidden)
                v_w = torch.randn(kv_size, hidden)
                weights.append((f"{prefix}.q_proj.weight", q_w))
                weights.append((f"{prefix}.k_proj.weight", k_w))
                weights.append((f"{prefix}.v_proj.weight", v_w))
                expected_fused[name] = torch.cat([q_w, k_w, v_w], dim=0)
            elif name.endswith(".mlp.gate_up_proj.weight"):
                prefix = name[: -len(".gate_up_proj.weight")]
                inter = cp_config.intermediate_size
                hidden = cp_config.hidden_size
                gate_w = torch.randn(inter, hidden)
                up_w = torch.randn(inter, hidden)
                weights.append((f"{prefix}.gate_proj.weight", gate_w))
                weights.append((f"{prefix}.up_proj.weight", up_w))
                expected_fused[name] = torch.cat([gate_w, up_w], dim=0)
            else:
                weights.append((name, torch.randn_like(param)))

        loaded = predictor.load_weights(weights)
        after = dict(predictor.named_parameters(remove_duplicate=False))
        assert expected_fused, "test config must contain at least one fused projection layer"
        for fname, expected in expected_fused.items():
            assert fname in loaded, f"{fname} was not loaded through the outer wrapper"
            assert torch.equal(after[fname], expected), f"{fname} does not match the packed shard order"

    def test_wrapper_load_weights_handles_legacy_unprefixed_model_shards(
        self,
        mocker: MockerFixture,
        loaded_target_classes,
    ) -> None:
        """Qwen3-Omni checkpoints may expose code_predictor body tensors as
        ``layers.*`` / ``codec_embedding.*`` instead of ``model.*``.  The
        wrapper must still route those shards through the fused inner loader."""
        _, _, code_predictor_wrapper, _, _ = loaded_target_classes
        cp_config, talker_config = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker)
        predictor = code_predictor_wrapper(
            vllm_config=vllm_config,
            config=cp_config,
            talker_config=talker_config,
        )

        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(
            common_mod,
            "default_weight_loader",
            lambda param, weight: param.data.copy_(weight),
        )

        param_dict = dict(predictor.named_parameters(remove_duplicate=False))
        weights: list[tuple[str, torch.Tensor]] = []
        expected_fused: dict[str, torch.Tensor] = {}
        torch.manual_seed(17)
        for name, param in param_dict.items():
            if name.endswith(".self_attn.qkv_proj.weight"):
                prefix = name[: -len(".qkv_proj.weight")]
                legacy_prefix = prefix.removeprefix("model.")
                q_size = cp_config.num_attention_heads * cp_config.head_dim
                kv_size = cp_config.num_key_value_heads * cp_config.head_dim
                hidden = cp_config.hidden_size
                q_w = torch.randn(q_size, hidden)
                k_w = torch.randn(kv_size, hidden)
                v_w = torch.randn(kv_size, hidden)
                weights.append((f"{legacy_prefix}.q_proj.weight", q_w))
                weights.append((f"{legacy_prefix}.k_proj.weight", k_w))
                weights.append((f"{legacy_prefix}.v_proj.weight", v_w))
                expected_fused[name] = torch.cat([q_w, k_w, v_w], dim=0)
            elif name.endswith(".mlp.gate_up_proj.weight"):
                prefix = name[: -len(".gate_up_proj.weight")]
                legacy_prefix = prefix.removeprefix("model.")
                inter = cp_config.intermediate_size
                hidden = cp_config.hidden_size
                gate_w = torch.randn(inter, hidden)
                up_w = torch.randn(inter, hidden)
                weights.append((f"{legacy_prefix}.gate_proj.weight", gate_w))
                weights.append((f"{legacy_prefix}.up_proj.weight", up_w))
                expected_fused[name] = torch.cat([gate_w, up_w], dim=0)
            elif name.startswith("model."):
                weights.append((name.removeprefix("model."), torch.randn_like(param)))
            else:
                weights.append((name, torch.randn_like(param)))

        loaded = predictor.load_weights(weights)
        after = dict(predictor.named_parameters(remove_duplicate=False))
        assert expected_fused, "test config must contain at least one fused projection layer"
        for fname, expected in expected_fused.items():
            assert fname in loaded, f"{fname} was not loaded from legacy unprefixed shards"
            assert torch.equal(after[fname], expected), f"{fname} does not match the packed shard order"

    def test_wrapper_load_weights_handles_nested_code_predictor_prefixed_shards(
        self,
        mocker: MockerFixture,
        loaded_target_classes,
    ) -> None:
        """Realtime Qwen3-Omni loaders may still prepend ``talker.code_predictor.``
        before the inner ``model.*`` body; the wrapper must normalize that layer
        too before delegating to the fused inner loader."""
        _, _, code_predictor_wrapper, _, _ = loaded_target_classes
        cp_config, talker_config = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker)
        predictor = code_predictor_wrapper(
            vllm_config=vllm_config,
            config=cp_config,
            talker_config=talker_config,
            prefix="talker.code_predictor",
        )

        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(
            common_mod,
            "default_weight_loader",
            lambda param, weight: param.data.copy_(weight),
        )

        param_dict = dict(predictor.named_parameters(remove_duplicate=False))
        weights: list[tuple[str, torch.Tensor]] = []
        expected_fused: dict[str, torch.Tensor] = {}
        torch.manual_seed(23)
        wrapper_prefix = "talker.code_predictor."
        for name, param in param_dict.items():
            wrapped_name = f"{wrapper_prefix}{name}"
            if name.endswith(".self_attn.qkv_proj.weight"):
                prefix = wrapped_name[: -len(".qkv_proj.weight")]
                q_size = cp_config.num_attention_heads * cp_config.head_dim
                kv_size = cp_config.num_key_value_heads * cp_config.head_dim
                hidden = cp_config.hidden_size
                q_w = torch.randn(q_size, hidden)
                k_w = torch.randn(kv_size, hidden)
                v_w = torch.randn(kv_size, hidden)
                weights.append((f"{prefix}.q_proj.weight", q_w))
                weights.append((f"{prefix}.k_proj.weight", k_w))
                weights.append((f"{prefix}.v_proj.weight", v_w))
                expected_fused[name] = torch.cat([q_w, k_w, v_w], dim=0)
            elif name.endswith(".mlp.gate_up_proj.weight"):
                prefix = wrapped_name[: -len(".gate_up_proj.weight")]
                inter = cp_config.intermediate_size
                hidden = cp_config.hidden_size
                gate_w = torch.randn(inter, hidden)
                up_w = torch.randn(inter, hidden)
                weights.append((f"{prefix}.gate_proj.weight", gate_w))
                weights.append((f"{prefix}.up_proj.weight", up_w))
                expected_fused[name] = torch.cat([gate_w, up_w], dim=0)
            else:
                weights.append((wrapped_name, torch.randn_like(param)))

        loaded = predictor.load_weights(weights)
        after = dict(predictor.named_parameters(remove_duplicate=False))
        assert expected_fused, "test config must contain at least one fused projection layer"
        for fname, expected in expected_fused.items():
            assert fname in loaded, f"{fname} was not loaded from nested code_predictor shards"
            assert torch.equal(after[fname], expected), f"{fname} does not match the packed shard order"

    def test_wrapper_load_weights_accepts_incremental_non_layer_shard(
        self,
        mocker: MockerFixture,
        loaded_target_classes,
    ) -> None:
        """Qwen3-Omni splits code-predictor weights across checkpoint shards.

        Its first shard contains the transformer layers, while the next shard
        re-enters the wrapper with only codec embeddings and LM heads. Loading
        that second shard must not require every fused layer to appear again.
        """
        _, _, code_predictor_wrapper, _, _ = loaded_target_classes
        cp_config, talker_config = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker)
        predictor = code_predictor_wrapper(
            vllm_config=vllm_config,
            config=cp_config,
            talker_config=talker_config,
        )

        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(
            common_mod,
            "default_weight_loader",
            lambda param, weight: param.data.copy_(weight),
        )

        first_shard: list[tuple[str, torch.Tensor]] = []
        second_shard: list[tuple[str, torch.Tensor]] = []
        for name, param in predictor.named_parameters(remove_duplicate=False):
            if name.startswith("model.codec_embedding.") or name.startswith("lm_head."):
                second_shard.append((name, torch.randn_like(param)))
            elif name.endswith(".self_attn.qkv_proj.weight"):
                prefix = name[: -len(".qkv_proj.weight")]
                q_size = cp_config.num_attention_heads * cp_config.head_dim
                kv_size = cp_config.num_key_value_heads * cp_config.head_dim
                hidden = cp_config.hidden_size
                first_shard.extend(
                    [
                        (f"{prefix}.q_proj.weight", torch.randn(q_size, hidden)),
                        (f"{prefix}.k_proj.weight", torch.randn(kv_size, hidden)),
                        (f"{prefix}.v_proj.weight", torch.randn(kv_size, hidden)),
                    ]
                )
            elif name.endswith(".mlp.gate_up_proj.weight"):
                prefix = name[: -len(".gate_up_proj.weight")]
                inter = cp_config.intermediate_size
                hidden = cp_config.hidden_size
                first_shard.extend(
                    [
                        (f"{prefix}.gate_proj.weight", torch.randn(inter, hidden)),
                        (f"{prefix}.up_proj.weight", torch.randn(inter, hidden)),
                    ]
                )
            else:
                first_shard.append((name, torch.randn_like(param)))

        assert first_shard and second_shard
        common_mod.CodePredictorWrapper.load_weights(predictor, first_shard)
        loaded_second = common_mod.CodePredictorWrapper.load_weights(predictor, second_shard)

        assert {name for name, _ in second_shard} <= loaded_second

    def test_load_weights_raises_on_incomplete_shards(self, loaded_target_classes) -> None:
        """Missing one of q/k/v (or gate/up) must surface a clear error.

        ``CodePredictorBaseModel`` is the inner transformer (its parameter
        paths look like ``layers.<i>.self_attn.qkv_proj.weight`` -- without
        the ``model.`` prefix that the outer ``CodePredictorWrapper`` strips
        before forwarding).  The test mimics that contract.
        """
        _, _, _, code_predictor_model, _ = loaded_target_classes
        cp_config, _ = _make_tiny_config(loaded_target_classes)
        model = code_predictor_model(cp_config, embedding_dim=cp_config.hidden_size)

        # Find any actual self_attn layer prefix, to make the test robust
        # to renaming of the inner model's parameter scheme.
        attn_prefix = next(
            (
                name[: -len(".qkv_proj.weight")]
                for name in dict(model.named_parameters()).keys()
                if name.endswith(".self_attn.qkv_proj.weight")
            ),
            None,
        )
        assert attn_prefix is not None, "test config must contain at least one self_attn layer"

        num_heads = cp_config.num_attention_heads
        num_kv_heads = cp_config.num_key_value_heads
        head_dim = cp_config.head_dim
        hidden = cp_config.hidden_size

        # Provide only q + k (no v).  The fused param exists in the model,
        # so load_weights must refuse to silently leave it uninitialized.
        bad_weights: list[tuple[str, torch.Tensor]] = [
            (f"{attn_prefix}.q_proj.weight", torch.randn(num_heads * head_dim, hidden)),
            (f"{attn_prefix}.k_proj.weight", torch.randn(num_kv_heads * head_dim, hidden)),
            # v_proj missing on purpose.
        ]
        with pytest.raises(RuntimeError, match="incomplete fused shards"):
            model.load_weights(bad_weights)

    def test_load_weights_raises_when_fused_shards_absent(self, loaded_target_classes) -> None:
        """Entirely absent q/k/v or gate/up groups must not leave fused params
        randomly initialized."""
        _, _, _, code_predictor_model, _ = loaded_target_classes
        cp_config, _ = _make_tiny_config(loaded_target_classes)
        model = code_predictor_model(cp_config, embedding_dim=cp_config.hidden_size)

        weights = [
            (name, torch.randn_like(param))
            for name, param in model.named_parameters(remove_duplicate=False)
            if not (name.endswith(".qkv_proj.weight") or name.endswith(".gate_up_proj.weight"))
        ]

        with pytest.raises(RuntimeError, match="missing fused parameters"):
            model.load_weights(weights)


class TestMTPExecutionBuckets:
    """Outer MRv2 MTP graph buckets must align with the predictor bucket set."""

    def test_configure_mtp_execution_buckets(self, mocker: MockerFixture, loaded_target_classes) -> None:
        _ = loaded_target_classes
        common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
        mocker.patch.object(common_mod.current_omni_platform, "is_npu", return_value=False)

        cp_config, _ = _make_tiny_config(loaded_target_classes)
        vllm_config = _make_vllm_config(mocker, max_num_seqs=4)
        wrapper = common_mod.CodePredictorWrapper(
            vllm_config=vllm_config,
            cp_config=cp_config,
            wrapper_config=common_mod.CodePredictorWrapperConfig(use_cuda_graphs=False),
            talker_hidden_size=cp_config.hidden_size,
        )

        # Default keeps the legacy power-of-two derivation.
        assert wrapper._execution_batch_buckets is None
        assert wrapper._batch_bucket_sizes() == [1, 2, 4]

        wrapper.configure_mtp_execution_buckets([3, 1, 3, 0, 9])
        assert wrapper._batch_bucket_sizes() == [1, 3, 4]  # deduplicate/filter declaration and retain max

        with pytest.raises(RuntimeError, match="before the first warmup"):
            wrapper2 = common_mod.CodePredictorWrapper(
                vllm_config=vllm_config,
                cp_config=cp_config,
                wrapper_config=common_mod.CodePredictorWrapperConfig(use_cuda_graphs=False),
                talker_hidden_size=cp_config.hidden_size,
            )
            wrapper2._bucket_sizes = [1, 2, 4]  # stand-in for warmed-up state
            wrapper2.configure_mtp_execution_buckets([3])


@pytest.mark.parametrize("enabled", [False, True])
def test_tts_cache_falls_back_on_cpu(mocker, loaded_target_classes, enabled):
    cp_config, talker_config = _make_tiny_config(loaded_target_classes)
    cfg = _make_vllm_config(mocker)
    cfg.model_config.stage_connector_config = {"extra": {"code_predictor_kv_cache": enabled}}
    predictor = loaded_target_classes[2](vllm_config=cfg, config=cp_config, talker_config=talker_config)
    common = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
    setup = mocker.patch.object(common.CodePredictorWrapper, "_setup_compile")
    predictor._setup_compile()
    setup.assert_called_once_with()
    assert predictor._frame_cache is None


def test_shared_predictor_ignores_tts_fast_path_options(mocker, loaded_target_classes):
    cp_config, _ = _make_tiny_config(loaded_target_classes)
    cfg = _make_vllm_config(mocker)
    cfg.model_config.stage_connector_config = {
        "extra": {"code_predictor_kv_cache": True, "code_predictor_fused_sampling": True}
    }
    common = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
    predictor = common.CodePredictorWrapper(
        vllm_config=cfg,
        cp_config=cp_config,
        wrapper_config=common.CodePredictorWrapperConfig(),
    )
    assert not hasattr(predictor, "_frame_cache")
    logits = torch.randn(3, cp_config.vocab_size)
    uniforms = torch.rand_like(logits)
    expected = (logits.float() - torch.log(-torch.log(uniforms))).argmax(-1, keepdim=True)
    actual = predictor._sample_per_call(logits, 1.0, 0, None, uniforms)
    torch.testing.assert_close(actual, expected)


def test_tts_cached_predictor_keeps_its_own_step_dispatch(mocker: MockerFixture, loaded_target_classes) -> None:
    """The TTS cache must not enter Omni's uninitialized incremental loop."""
    _, _, wrapper, _, _ = loaded_target_classes
    common_mod = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
    mocker.patch.object(common_mod.current_omni_platform, "is_cuda", return_value=True)
    mocker.patch.object(common_mod.current_omni_platform, "is_npu", return_value=False)
    mocker.patch.object(wrapper, "_stage_connector_extra_config", return_value={"code_predictor_kv_cache": True})
    cp_config, talker_config = _make_tiny_config(loaded_target_classes)
    predictor = wrapper(vllm_config=_make_vllm_config(mocker), config=cp_config, talker_config=talker_config)
    assert predictor._kv_requested
    predictor._model_dtype = torch.float32
    predictor._codec_embeds_list = list(predictor.model.codec_embedding)
    predictor._bucket_sizes = [1]
    mocker.patch.object(predictor, "_setup_compile")
    step = mocker.patch.object(predictor, "_predict_step_logits", return_value=torch.ones(1, cp_config.vocab_size))
    codes = predictor(torch.zeros(1, dtype=torch.long), torch.zeros(1, 32), torch.zeros(1, 32), do_sample=False)
    assert step.call_count == cp_config.num_code_groups - 1
    assert codes.shape == (1, cp_config.num_code_groups)
    assert predictor._kv_buf is None


@torch.inference_mode()
def test_eager_cache_reuses_positions_and_resets_frames(mocker, loaded_target_classes):
    """The portable cache must survive batch changes without retaining prior frames."""
    common = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
    mocker.patch.object(common.current_omni_platform, "is_cuda", return_value=False)
    cp_config, talker_config = _make_tiny_config(loaded_target_classes)
    predictor_class = loaded_target_classes[2]
    cached_config = _make_vllm_config(mocker)
    cached_config.additional_config = {"code_predictor_kv_cache": True}
    reference_config = _make_vllm_config(mocker)
    reference_config.additional_config = {"code_predictor_kv_cache": False}
    torch.manual_seed(171)
    cached = predictor_class(vllm_config=cached_config, config=cp_config, talker_config=talker_config).eval()
    reference = predictor_class(vllm_config=reference_config, config=cp_config, talker_config=talker_config).eval()
    reference.load_state_dict(cached.state_dict())
    lengths = []
    handle = cached.model.layers[0].self_attn.qkv_proj.register_forward_pre_hook(
        lambda _, args: lengths.append(args[0].shape[1])
    )
    for batch in (1, 4, 8, 1):
        inputs = (
            torch.randint(cp_config.vocab_size, (batch, 1)),
            torch.randn(batch, 1, cp_config.hidden_size),
            torch.randn(batch, 1, cp_config.hidden_size),
        )
        if cached._kv_buf is not None:
            cached._kv_buf.fill_(torch.nan)
        lengths.clear()
        actual = cached(*inputs, do_sample=False)
        expected = reference(*inputs, do_sample=False)
        assert not reference._kv_cache_enabled
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert lengths == [2, 1, 1]
    handle.remove()


@pytest.mark.parametrize(
    ("platform", "option", "graphs", "cached", "capture"),
    [
        ("cuda", None, True, False, "cuda"),
        ("cuda", True, True, True, None),
        ("npu", True, True, False, "npu"),
        ("npu", None, False, False, None),
        ("mps", None, False, True, None),
        ("mps", False, False, False, None),
    ],
)
def test_eager_kv_preserves_graph_paths(mocker, loaded_target_classes, platform, option, graphs, cached, capture):
    common = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
    mocker.patch.object(common.current_omni_platform, "is_cuda", return_value=platform == "cuda")
    mocker.patch.object(common.current_omni_platform, "is_npu", return_value=platform == "npu")
    mocker.patch.object(common.current_omni_platform, "supports_torch_inductor", return_value=platform == "cuda")
    cp_config, _ = _make_tiny_config(loaded_target_classes)
    config = _make_vllm_config(mocker)
    config.additional_config = {} if option is None else {"code_predictor_kv_cache": option}
    predictor = common.CodePredictorWrapper(
        vllm_config=config,
        cp_config=cp_config,
        wrapper_config=common.CodePredictorWrapperConfig(use_cuda_graphs=graphs),
    ).to(torch.bfloat16)
    if platform == "mps":
        weight = mocker.Mock(dtype=torch.bfloat16, device=torch.device("mps"))
        mocker.patch.object(predictor.model, "parameters", side_effect=lambda: iter([weight]))
        mocker.patch.object(predictor, "_ensure_kv_steps")
    mocker.patch.object(predictor, "_warmup_buckets")
    cuda = mocker.patch.object(predictor, "_capture_cuda_graphs")
    npu = mocker.patch.object(predictor, "_capture_npu_graphs")
    compile_model = mocker.patch.object(common.torch, "compile", side_effect=lambda fn, **kwargs: fn)

    predictor._setup_compile()

    assert predictor._kv_cache_enabled is cached
    assert cuda.called is (capture == "cuda")
    assert npu.called is (capture == "npu")
    assert compile_model.called is (platform == "cuda")


@pytest.mark.parametrize("captured,shared_kv,warns", [(False, False, True), (True, False, False), (False, True, False)])
def test_npu_kv_warning_uses_completed_capture(mocker, loaded_target_classes, captured, shared_kv, warns):
    _, _, wrapper_class, _, _ = loaded_target_classes
    common = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
    module = sys.modules[wrapper_class.__module__]
    predictor = object.__new__(wrapper_class)
    torch.nn.Module.__init__(predictor)
    predictor._compiled_model_fwd = None
    predictor._kv_requested = True
    predictor._kv_cache_enabled = shared_kv
    predictor._frame_graph_requested = True
    predictor._frame_graphs = {}
    mocker.patch.object(common.current_omni_platform, "is_cuda", return_value=False)
    mocker.patch.object(common.current_omni_platform, "is_npu", return_value=True)

    def prepare(self):
        self._compiled_model_fwd = lambda: None

    def capture():
        if captured:
            predictor._frame_graphs = {1: object()}

    mocker.patch.object(common.CodePredictorWrapper, "_setup_compile", prepare)
    mocker.patch.object(predictor, "_capture_frame_graphs", side_effect=capture)
    warn = mocker.patch.object(module.logger, "warning_once")
    predictor._setup_compile()
    predictor._setup_compile()
    assert warn.call_count == int(warns)


@pytest.mark.parametrize("return_proj_buf", [True, False], ids=["return_proj_buf", "no_proj_buf"])
def test_eager_ar_loop_writes_final_projection_slot_only_with_return_proj_buf(
    mocker: MockerFixture, loaded_target_classes, return_proj_buf: bool
) -> None:
    """The eager AR loop writes the final projection slot proj_buf[:, num_groups]
    only when return_proj_buf is set, since its consumer sums proj_buf[:, 1:, :]."""
    common = sys.modules["vllm_omni.model_executor.models.common.qwen3_code_predictor"]
    mocker.patch.object(common.current_omni_platform, "is_npu", return_value=False)
    mocker.patch.object(common.current_omni_platform, "is_cuda", return_value=False)
    mocker.patch.object(common.CodePredictorWrapper, "_stage_connector_extra_config", return_value={})

    cp_config, _ = _make_tiny_config(loaded_target_classes)
    num_groups = int(cp_config.num_code_groups)
    torch.manual_seed(0)
    predictor = common.CodePredictorWrapper(
        vllm_config=_make_vllm_config(mocker),
        cp_config=cp_config,
        wrapper_config=common.CodePredictorWrapperConfig(return_proj_buf=return_proj_buf),
    )
    predictor.set_sampling_params(do_sample=False)
    predictor._model_dtype = torch.float32
    predictor._codec_embeds_list = list(predictor.model.codec_embedding)
    predictor._bucket_sizes = [1]
    mocker.patch.object(predictor, "_setup_compile")
    logits_mock = mocker.patch.object(
        predictor, "_predict_step_logits", return_value=torch.ones(1, cp_config.vocab_size)
    )

    layer0_code = torch.zeros(1, dtype=torch.long)
    layer0_embed = torch.ones(1, cp_config.hidden_size)
    last_talker_hidden = torch.ones(1, cp_config.hidden_size)
    result = predictor(layer0_code, layer0_embed, last_talker_hidden, do_sample=False)

    assert logits_mock.call_count == num_groups - 1
    if return_proj_buf:
        all_codes, proj_buf = result
        assert tuple(all_codes.shape) == (1, num_groups, 1)
        assert tuple(proj_buf.shape) == (1, num_groups + 1, cp_config.hidden_size)
        buf = proj_buf
    else:
        all_codes = result
        assert tuple(all_codes.shape) == (1, num_groups)
        buf = predictor._proj_buf

    for step in range(1, num_groups - 1):
        assert buf[0, step + 1, :].abs().sum() > 0, f"step {step} projection missing"
    last_slot = buf[0, num_groups, :]
    if return_proj_buf:
        assert last_slot.abs().sum() > 0, "final projection slot must be written"
    else:
        assert last_slot.abs().sum() == 0, "final projection slot must stay zero"
