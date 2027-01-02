# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Unit tests for TeaCache extractor functions.

This module provides a generic testing framework for model-specific extractor functions
used by TeaCache. Each model's extractor can be tested by:
1. Creating a fixture that returns model module
2. Creating a fixture that returns sample inputs for that model
3. Creating a test class that inherits from BaseExtractorTest
4. Implementing any model-specific test methods

Currently implemented:
- TestFlux2KleinExtractor: Flux2Klein model extractor
- TestFlux2Extractor: Flux2 model extractor
- TestFluxExtractor: Flux model extractor
- TestMiniMaxH3Extractor: MiniMaxH3DiTModel extractor
"""

import math
from abc import ABC, abstractmethod
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
import torch.nn as nn
from vllm.model_executor.layers.linear import LinearBase

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.cache.teacache.backend import TeaCacheBackend
from vllm_omni.diffusion.cache.teacache.config import TeaCacheConfig
from vllm_omni.diffusion.cache.teacache.extractors import (
    extract_flux2_context,
    extract_flux2_klein_context,
    extract_flux_context,
    extract_mammoth_moda2_context,
    extract_ming_image_context,
    extract_minimax_h3_context,
    extract_zimage_context,
)
from vllm_omni.diffusion.cache.teacache.hook import apply_teacache_hook
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, DiffusionCacheConfig
from vllm_omni.diffusion.models.flux.flux_transformer import FluxTransformer2DModel
from vllm_omni.diffusion.models.flux2_klein.flux2_klein_transformer import (
    Flux2Transformer2DModel,
)
from vllm_omni.diffusion.models.mammoth_moda2.mammothmoda2_dit_model import (
    Transformer2DModel as MammothModa2Transformer2DModel,
)
from vllm_omni.diffusion.models.mammoth_moda2.pipeline_mammothmoda2_dit import MammothModa2DiTPipeline
from vllm_omni.diffusion.models.mammoth_moda2.rope_real import RotaryPosEmbedReal

pytestmark = [pytest.mark.core_model]


@pytest.fixture(scope="function", autouse=True)
def setup_tp_group():
    """Set up TP group for each test function"""
    with patch("vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size", return_value=1):
        with patch("vllm.distributed.parallel_state.get_tp_group") as mock_get_tp_group:
            mock_tp_group = MagicMock()
            mock_tp_group.world_size = 1
            mock_tp_group.rank_in_group = 0
            mock_get_tp_group.return_value = mock_tp_group
            yield


@pytest.mark.cpu
def test_zimage_extractor_accepts_extended_patchify_output():
    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention_norm1 = nn.Identity()

        def adaLN_modulation(self, value):
            return value.new_zeros((value.shape[0], 16))

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_Block()])
            self.noise_refiner = nn.ModuleList()
            self.context_refiner = nn.ModuleList()
            self.all_x_embedder = nn.ModuleDict({"2-1": nn.Linear(2, 4)})
            self.cap_embedder = nn.Linear(3, 4)
            self.x_pad_token = nn.Parameter(torch.zeros(1, 4))
            self.cap_pad_token = nn.Parameter(torch.zeros(1, 4))
            self.t_scale = 1.0

        @staticmethod
        def t_embedder(timestep):
            return timestep.new_ones((timestep.shape[0], 4))

        @staticmethod
        def rope_embedder(position_ids):
            rope = torch.zeros((position_ids.shape[0], 2))
            return rope, rope

        @staticmethod
        def patchify_and_embed(*_args):
            positions = [torch.zeros((32, 3), dtype=torch.int32)]
            masks = [torch.zeros(32, dtype=torch.bool)]
            return (
                [torch.zeros((32, 2))],
                [torch.zeros((32, 3))],
                [(1, 1, 1)],
                positions,
                positions,
                masks,
                masks,
                [],
            )

    context = extract_zimage_context(
        _Model(),
        x=[torch.zeros((1, 1, 1, 1))],
        t=torch.zeros(1),
        cap_feats=[torch.zeros((1, 3))],
    )

    assert context.modulated_input.shape == (1, 64, 4)


@pytest.mark.cpu
@pytest.mark.parametrize("alignment_mode, has_reference", [("zero_masked", False), ("learned", True)])
def test_ming_extractor_preserves_conditioning_and_generated_frames(alignment_mode, has_reference):
    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention_norm1 = nn.Identity()

        def adaLN_modulation(self, value):
            return value.new_zeros((value.shape[0], 16))

        def forward(self, hidden, *_args):
            return hidden + 1

    class _FinalLayer(nn.Module):
        def forward(self, hidden, _timestep):
            return hidden

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.alignment_padding_mode = alignment_mode
            self.layers = nn.ModuleList([_Block()])
            self.noise_refiner = nn.ModuleList()
            self.context_refiner = nn.ModuleList()
            self.all_x_embedder = nn.ModuleDict({"2-1": nn.Identity()})
            self.all_final_layer = nn.ModuleDict({"2-1": _FinalLayer()})
            self.cap_embedder = nn.Identity()
            self.x_pad_token = nn.Parameter(torch.zeros((1, 4)))
            self.cap_pad_token = nn.Parameter(torch.zeros((1, 4)))
            self.t_scale = 1.0
            self.received_ref = None
            self.received_direct = None

        @staticmethod
        def t_embedder(timestep):
            return timestep.new_ones((timestep.shape[0], 4))

        @staticmethod
        def rope_embedder(position_ids):
            rope = torch.zeros((position_ids.shape[0], 2))
            return rope, rope

        def patchify_and_embed(self, _x, _cap, _patch, _f_patch, ref_x, cap_feats_2):
            self.received_ref = ref_x
            self.received_direct = cap_feats_2
            positions = [torch.zeros((32, 3), dtype=torch.int32)]
            return (
                [torch.ones((32, 4))],
                [torch.zeros((32, 4))],
                [(2, 1, 1)],
                positions,
                [torch.zeros((64, 3), dtype=torch.int32)],
                [torch.zeros(32, dtype=torch.bool)],
                [torch.zeros(64, dtype=torch.bool)],
                [torch.full((32, 4), 2.0)],
            )

        @staticmethod
        def unified_prepare(x, x_cos, x_sin, cap, cap_cos, cap_sin, *_args):
            hidden = torch.cat([x, cap], dim=1)
            cos = torch.cat([x_cos, cap_cos], dim=1)
            sin = torch.cat([x_sin, cap_sin], dim=1)
            mask = torch.ones(hidden.shape[:2], dtype=torch.bool)
            return hidden, cos, sin, mask

        @staticmethod
        def unpatchify(hidden, _sizes, _patch, _f_patch):
            return [torch.stack([hidden[0][0, 0], hidden[0][-1, 0]]).reshape(1, 2, 1, 1)]

    model = _Model()
    reference = torch.ones((1, 1, 1, 1, 1)) if has_reference else None
    forward_context = SimpleNamespace(ref_latent=reference, direct_condition=torch.ones((1, 1, 4)))
    with (
        patch("vllm_omni.diffusion.cache.teacache.extractors.is_forward_context_available", return_value=True),
        patch("vllm_omni.diffusion.cache.teacache.extractors.get_forward_context", return_value=forward_context),
    ):
        context = extract_ming_image_context(
            model,
            x=[torch.zeros((1, 1, 1, 1))],
            t=torch.zeros(1),
            cap_feats=[torch.zeros((1, 4))],
        )

    received_ref = model.received_ref
    assert (received_ref is not None) == has_reference
    if has_reference:
        assert received_ref is not None
        assert reference is not None
        assert torch.equal(received_ref[0], reference[0])
    received_direct = model.received_direct
    assert received_direct is not None
    assert torch.equal(received_direct[0], forward_context.direct_condition[0])
    assert context.hidden_states.shape == (1, 96, 4)
    output, metadata = context.postprocess(context.run_transformer_blocks()[0])
    assert output[0].shape == (1, 1, 1, 1)
    assert output[0].item() == 2.0
    assert metadata == {}


class BaseExtractorTest(ABC):
    """Base class for testing TeaCache extractors.

    Subclasses should implement:
    - get_extractor(): Return extractor function
    - get_module(): Return model module
    - get_sample_inputs(): Return sample inputs for model
    """

    @abstractmethod
    def get_extractor(self):
        """Return extractor function to test."""
        pass

    @abstractmethod
    def get_module(self, module, /):
        """Return model module instance."""
        pass

    @abstractmethod
    def get_sample_inputs(self, sample_inputs, /):
        """Return sample inputs for model."""
        pass


@pytest.mark.cpu
class TestMammothModa2Extractor(BaseExtractorTest):
    """Test extract_mammoth_moda2_context function."""

    def get_extractor(self):
        return extract_mammoth_moda2_context

    @pytest.fixture
    def mammoth_module(self):
        # These tests run on CPU even when the host has CUDA available.
        od_config = SimpleNamespace(
            diffusion_attention_config=AttentionConfig(default="TORCH_SDPA"),
            parallel_config=SimpleNamespace(ring_degree=1),
        )
        with set_current_diffusion_config(od_config):
            model = MammothModa2Transformer2DModel(
                patch_size=2,
                in_channels=4,
                hidden_size=16,
                num_layers=2,
                num_refiner_layers=1,
                num_attention_heads=2,
                num_kv_heads=1,
                axes_dim_rope=(2, 2, 4),
                axes_lens=(16, 16, 16),
                text_feat_dim=8,
            )
            # Unlike nn.Linear, vLLM linear layers leave their weights
            # uninitialized for the checkpoint loader to populate. This tiny
            # test model is constructed directly, so initialize those weights
            # before exercising numerical cache behavior.
            for submodule in model.modules():
                if isinstance(submodule, LinearBase):
                    nn.init.normal_(submodule.weight, std=0.02)
            yield model

    def get_module(self, mammoth_module):
        return mammoth_module

    @pytest.fixture
    def sample_inputs(self):
        return {
            "hidden_states": torch.randn(1, 4, 4, 4),
            "timestep": torch.tensor([500.0]),
            "text_hidden_states": torch.randn(1, 3, 8),
            "text_attention_mask": torch.ones(1, 3, dtype=torch.bool),
            "freqs_cis": RotaryPosEmbedReal.get_freqs_real((2, 2, 4), (16, 16, 16), theta=10000),
        }

    def get_sample_inputs(self, sample_inputs):
        return sample_inputs

    def test_context_shapes_and_postprocess(self, mammoth_module, sample_inputs):
        context = extract_mammoth_moda2_context(mammoth_module, **sample_inputs)

        assert context.modulated_input.shape == context.hidden_states.shape
        assert context.encoder_hidden_states is None
        assert context.temb.shape[0] == 1

        outputs = context.run_transformer_blocks()
        assert len(outputs) == 1
        assert outputs[0].shape == context.hidden_states.shape

        output = context.postprocess(context.hidden_states)
        assert output.shape == sample_inputs["hidden_states"].shape

    def test_branch_hint_is_preserved(self, mammoth_module, sample_inputs):
        context = extract_mammoth_moda2_context(
            mammoth_module,
            **sample_inputs,
            teacache_branch="positive",
        )

        assert context.extra_states is not None
        assert context.extra_states["teacache_branch"] == "positive"

    def test_hook_keeps_positive_and_negative_branch_state_separate(self, mammoth_module, sample_inputs, monkeypatch):
        config = TeaCacheConfig(
            transformer_type="MammothModa2Transformer2DModel",
            coefficients=[0, 0, 0, 0, 0],
            rel_l1_thresh=999.0,
        )
        apply_teacache_hook(mammoth_module, config)

        original_apply_layers = mammoth_module._apply_transformer_layers
        apply_layers_mock = Mock(wraps=original_apply_layers)
        monkeypatch.setattr(mammoth_module, "_apply_transformer_layers", apply_layers_mock)

        mammoth_module(**sample_inputs, teacache_branch="positive")
        assert apply_layers_mock.call_count == 1

        mammoth_module(**sample_inputs, teacache_branch="positive")
        assert apply_layers_mock.call_count == 1

        mammoth_module(**sample_inputs, teacache_branch="negative")
        assert apply_layers_mock.call_count == 2

    def test_hook_rejects_invalid_branch_hint(self, mammoth_module, sample_inputs):
        config = TeaCacheConfig(
            transformer_type="MammothModa2Transformer2DModel",
            coefficients=[0, 0, 0, 0, 0],
            rel_l1_thresh=999.0,
        )
        apply_teacache_hook(mammoth_module, config)

        with pytest.raises(ValueError, match="teacache_branch"):
            mammoth_module(**sample_inputs, teacache_branch="bad")

    @pytest.mark.parametrize("change_shape", [False, True], ids=["same_shape", "different_shape"])
    @torch.no_grad()
    def test_backend_refresh_clears_both_branches(self, mammoth_module, sample_inputs, monkeypatch, change_shape):
        pipeline = MammothModa2DiTPipeline.__new__(MammothModa2DiTPipeline)
        nn.Module.__init__(pipeline)
        pipeline.gen_transformer = mammoth_module
        # Zero coefficients guarantee cache hits after each branch's first call.
        backend = TeaCacheBackend(DiffusionCacheConfig(coefficients=[0, 0, 0, 0, 0]))
        backend.enable(pipeline)
        apply_layers = Mock(wraps=mammoth_module._apply_transformer_layers)
        monkeypatch.setattr(mammoth_module, "_apply_transformer_layers", apply_layers)

        for branch in ("positive", "negative"):
            mammoth_module(**sample_inputs, teacache_branch=branch)
            mammoth_module(**sample_inputs, teacache_branch=branch)
        assert apply_layers.call_count == 2

        next_inputs = dict(sample_inputs)
        next_inputs["hidden_states"] = torch.randn(1, 4, 4, 6 if change_shape else 4)
        text_length = 5 if change_shape else 3
        next_inputs["text_hidden_states"] = torch.randn(1, text_length, 8)
        next_inputs["text_attention_mask"] = torch.ones(1, text_length, dtype=torch.bool)
        # Compute an uncached reference through the original model forward.
        expected = MammothModa2Transformer2DModel.forward(mammoth_module, **next_inputs)
        apply_layers.reset_mock()

        backend.refresh(pipeline, num_inference_steps=4)

        for count, branch in enumerate(("positive", "negative"), start=1):
            actual = mammoth_module(**next_inputs, teacache_branch=branch)
            assert apply_layers.call_count == count
            torch.testing.assert_close(actual, expected)
            # Refresh must preserve caching for subsequent steps of request B.
            cached = mammoth_module(**next_inputs, teacache_branch=branch)
            assert apply_layers.call_count == count
            torch.testing.assert_close(cached, expected)

    def test_forced_full_compute_matches_original_forward(self, mammoth_module, sample_inputs, monkeypatch):
        with torch.no_grad():
            expected = mammoth_module(**sample_inputs, teacache_branch="positive")

        config = TeaCacheConfig(
            transformer_type="MammothModa2Transformer2DModel",
            coefficients=[0, 0, 0, 0, 0],
            rel_l1_thresh=0.1,
        )
        apply_teacache_hook(mammoth_module, config)
        hook = mammoth_module._hook_registry.get_hook("teacache")
        should_compute_full = Mock(return_value=True)
        monkeypatch.setattr(hook, "_should_compute_full_transformer", should_compute_full)

        with torch.no_grad():
            actual = mammoth_module(**sample_inputs, teacache_branch="positive")

        should_compute_full.assert_called_once()
        torch.testing.assert_close(actual, expected)


class TestFlux2KleinExtractor(BaseExtractorTest):
    """Test extract_flux2_klein_context function."""

    def get_extractor(self):
        return extract_flux2_klein_context

    @pytest.fixture
    def flux2_klein_module(self):
        """Create a minimal Flux2Transformer2DModel for testing."""
        model = Flux2Transformer2DModel(
            num_layers=2,
            num_single_layers=2,
            num_attention_heads=48,
            attention_head_dim=128,
            joint_attention_dim=15360,
        )
        return model

    def get_module(self, flux2_klein_module):
        return flux2_klein_module

    @pytest.fixture
    def sample_inputs(self):
        """Create sample input tensors for Flux2Klein.

        Note: hidden_states uses in_channels=128 (default for Flux2Klein),
        not inner_dim=6144. The x_embedder projects from 128 -> 6144.
        encoder_hidden_states uses joint_attention_dim=15360 (model default),
        which then gets projected to inner_dim=6144 by context_embedder.
        """
        batch_size = 1
        img_seq_len = 1024
        txt_seq_len = 512
        in_channels = 128  # Model default in_channels
        txt_dim = 15360  # Model default joint_attention_dim

        return {
            "hidden_states": torch.randn(batch_size, img_seq_len, in_channels),
            "encoder_hidden_states": torch.randn(batch_size, txt_seq_len, txt_dim),
            "timestep": torch.tensor([500]),
            "img_ids": torch.randint(0, 64, (batch_size, img_seq_len, 4)),
            "txt_ids": torch.randint(0, 64, (batch_size, txt_seq_len, 4)),
            "guidance": torch.tensor([3.5]),
        }

    def get_sample_inputs(self, sample_inputs):
        return sample_inputs

    @hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"}, num_cards=1)
    def test_modulated_input_shape(self, flux2_klein_module, sample_inputs):
        """Test that modulated_input has correct shape matching the model's inner_dim.

        Note: After x_embedder projection, hidden_states are projected from
        in_channels (128) to inner_dim (6144), so modulated_input should match
        the projected shape, not the input shape.
        """
        context = extract_flux2_klein_context(flux2_klein_module, **sample_inputs)

        batch_size, img_seq_len, _ = sample_inputs["hidden_states"].shape
        inner_dim = flux2_klein_module.inner_dim
        assert context.modulated_input.shape == (batch_size, img_seq_len, inner_dim)

    @hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"}, num_cards=1)
    def test_run_transformer_blocks_callable(self, flux2_klein_module, sample_inputs):
        """Test that run_transformer_blocks is callable."""
        context = extract_flux2_klein_context(flux2_klein_module, **sample_inputs)
        assert callable(context.run_transformer_blocks)

    @hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"}, num_cards=1)
    def test_postprocess_callable(self, flux2_klein_module, sample_inputs):
        """Test that postprocess is callable."""
        context = extract_flux2_klein_context(flux2_klein_module, **sample_inputs)
        assert callable(context.postprocess)

    @hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"}, num_cards=1)
    def test_extra_states_contains_full_transformer(self, flux2_klein_module, sample_inputs):
        """Test that extra_states contains run_flux2_full_transformer_with_single."""
        context = extract_flux2_klein_context(flux2_klein_module, **sample_inputs)

        assert context.extra_states is not None
        assert "run_flux2_full_transformer_with_single" in context.extra_states
        assert callable(context.extra_states["run_flux2_full_transformer_with_single"])

    def test_without_guidance(self, flux2_klein_module, sample_inputs):
        """Test context extraction works without guidance (no CFG)."""
        inputs = sample_inputs.copy()
        inputs["guidance"] = None

        context = extract_flux2_klein_context(flux2_klein_module, **inputs)

        assert context is not None
        assert context.temb is not None

    @pytest.mark.cpu
    def test_invalid_module_raises_error(self):
        """Test that invalid module without transformer_blocks raises ValueError."""
        invalid_module = Mock()
        invalid_module.transformer_blocks = []

        with pytest.raises(ValueError, match="Module must have transformer_blocks"):
            extract_flux2_klein_context(
                invalid_module,
                hidden_states=torch.randn(1, 1024, 6144),
                encoder_hidden_states=torch.randn(1, 512, 15360),
                timestep=torch.tensor([500]),
                img_ids=torch.randint(0, 64, (1, 1024, 4)),
                txt_ids=torch.randint(0, 64, (1, 512, 4)),
            )


class TestFlux2Extractor(BaseExtractorTest):
    """Test extract_flux2_context function."""

    def get_extractor(self):
        return extract_flux2_context

    @pytest.fixture
    def flux2_module(self):
        """Create a minimal Flux2Transformer2DModel for testing."""
        from vllm_omni.diffusion.models.flux2.flux2_transformer import Flux2Transformer2DModel

        model = Flux2Transformer2DModel(
            num_layers=2,
            num_single_layers=2,
            num_attention_heads=48,
            attention_head_dim=128,
            joint_attention_dim=15360,
        )
        return model

    def get_module(self, flux2_module):
        return flux2_module

    @pytest.fixture
    def sample_inputs(self):
        """Create sample input tensors for Flux2.

        Note: hidden_states uses in_channels=128 (default for Flux2),
        not inner_dim=6144. The x_embedder projects from 128 -> 6144.
        encoder_hidden_states uses joint_attention_dim=15360 (model default),
        which then gets projected to inner_dim=6144 by context_embedder.
        """
        batch_size = 1
        img_seq_len = 1024
        txt_seq_len = 512
        in_channels = 128  # Model default in_channels
        txt_dim = 15360  # Model default joint_attention_dim

        return {
            "hidden_states": torch.randn(batch_size, img_seq_len, in_channels),
            "encoder_hidden_states": torch.randn(batch_size, txt_seq_len, txt_dim),
            "timestep": torch.tensor([500]),
            "img_ids": torch.randint(0, 64, (batch_size, img_seq_len, 4)),
            "txt_ids": torch.randint(0, 64, (batch_size, txt_seq_len, 4)),
            "guidance": torch.tensor([3.5]),
        }

    def get_sample_inputs(self, sample_inputs):
        return sample_inputs

    @hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"}, num_cards=1)
    def test_modulated_input_shape(self, flux2_module, sample_inputs):
        """Test that modulated_input has correct shape matching the model's inner_dim.

        Note: After x_embedder projection, hidden_states are projected from
        in_channels (128) to inner_dim (6144), so modulated_input should match
        the projected shape, not the input shape.
        """
        context = extract_flux2_context(flux2_module, **sample_inputs)

        batch_size, img_seq_len, _ = sample_inputs["hidden_states"].shape
        inner_dim = flux2_module.inner_dim
        assert context.modulated_input.shape == (batch_size, img_seq_len, inner_dim)

    @hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"}, num_cards=1)
    def test_run_transformer_blocks_callable(self, flux2_module, sample_inputs):
        """Test that run_transformer_blocks is callable."""
        context = extract_flux2_context(flux2_module, **sample_inputs)
        assert callable(context.run_transformer_blocks)

    @hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"}, num_cards=1)
    def test_postprocess_callable(self, flux2_module, sample_inputs):
        """Test that postprocess is callable."""
        context = extract_flux2_context(flux2_module, **sample_inputs)
        assert callable(context.postprocess)

    def test_without_guidance(self, flux2_module, sample_inputs):
        """Test context extraction works without guidance (no CFG)."""
        inputs = sample_inputs.copy()
        inputs["guidance"] = None

        context = extract_flux2_context(flux2_module, **inputs)

        assert context is not None
        assert context.temb is not None

    @pytest.mark.cpu
    def test_invalid_module_raises_error(self):
        """Test that invalid module without transformer_blocks raises ValueError."""
        invalid_module = Mock()
        invalid_module.transformer_blocks = []

        with pytest.raises(ValueError, match="Module must have transformer_blocks"):
            extract_flux2_context(
                invalid_module,
                hidden_states=torch.randn(1, 1024, 6144),
                encoder_hidden_states=torch.randn(1, 512, 15360),
                timestep=torch.tensor([500]),
                img_ids=torch.randint(0, 64, (1, 1024, 4)),
                txt_ids=torch.randint(0, 64, (1, 512, 4)),
            )


@pytest.fixture
def enable_cpu_dlo(monkeypatch):
    from tests.diffusion.offloader.helpers import patch_offload_runtime
    from vllm_omni.diffusion.offloader import DistributedLayerwiseOffloadBackend, OffloadConfig, OffloadStrategy
    from vllm_omni.platforms import current_omni_platform

    patch_offload_runtime(monkeypatch, current_omni_platform, synchronize=True)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    backend = DistributedLayerwiseOffloadBackend(
        OffloadConfig(strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE, pin_cpu_memory=False),
        torch.device("cpu"),
    )

    def enable(transformer: nn.Module) -> DistributedLayerwiseOffloadBackend:
        pipeline = nn.Module()
        pipeline.transformer = transformer
        backend.enable(pipeline)
        return backend

    yield enable
    backend.disable()


@pytest.mark.cpu
class TestFluxExtractor(BaseExtractorTest):
    """Test extract_flux_context function."""

    @pytest.fixture(autouse=True)
    def cpu_vllm_config(self):
        """Force CPU custom-op dispatch for this test class."""
        from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

        with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
            yield

    @pytest.fixture(autouse=True)
    def mock_flux_attention_backend(self):
        """Use the SDPA backend so FLUX can be instantiated in CPU tests."""
        from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend

        with patch(
            "vllm_omni.diffusion.attention.layer.get_attn_backend_for_role",
            return_value=(SDPABackend, None),
        ):
            yield

    def get_extractor(self):
        return extract_flux_context

    @pytest.fixture
    def flux_module(self):
        """Create a minimal FluxTransformer2DModel for testing."""
        return FluxTransformer2DModel(
            num_layers=2,
            num_single_layers=2,
            num_attention_heads=2,
            attention_head_dim=16,
            joint_attention_dim=32,
            pooled_projection_dim=16,
            axes_dims_rope=(4, 4, 8),
        )

    @pytest.fixture
    def flux_module_without_guidance(self):
        """Create a minimal non-guidance-distilled FLUX transformer."""
        return FluxTransformer2DModel(
            num_layers=2,
            num_single_layers=2,
            num_attention_heads=2,
            attention_head_dim=16,
            joint_attention_dim=32,
            pooled_projection_dim=16,
            guidance_embeds=False,
            axes_dims_rope=(4, 4, 8),
        )

    def get_module(self, flux_module):
        return flux_module

    @pytest.fixture
    def sample_inputs(self):
        """Create sample input tensors for Flux."""
        batch_size = 1
        img_seq_len = 16
        txt_seq_len = 8
        in_channels = 64  # Flux default in_channels
        txt_dim = 32
        pooled_dim = 16

        return {
            "hidden_states": torch.randn(batch_size, img_seq_len, in_channels),
            "encoder_hidden_states": torch.randn(batch_size, txt_seq_len, txt_dim),
            "pooled_projections": torch.randn(batch_size, pooled_dim),
            "timestep": torch.tensor([500]),
            "img_ids": torch.randint(0, 64, (batch_size, img_seq_len, 3)),
            "txt_ids": torch.randint(0, 64, (batch_size, txt_seq_len, 3)),
            "guidance": torch.tensor([3.5]),
        }

    def get_sample_inputs(self, sample_inputs):
        return sample_inputs

    def test_modulated_input_shape(self, flux_module, sample_inputs):
        """Test that modulated_input has the projected FLUX inner dimension."""
        context = extract_flux_context(flux_module, **sample_inputs)

        batch_size, img_seq_len, _ = sample_inputs["hidden_states"].shape
        assert context.modulated_input.shape == (batch_size, img_seq_len, flux_module.inner_dim)

    @torch.no_grad()
    def test_modulated_input_with_distributed_layerwise_offload(self, flux_module, sample_inputs, enable_cpu_dlo):
        first, second = flux_module.transformer_blocks
        first.norm1.linear.weight.fill_(0.02)
        first.norm1.linear.bias.zero_()
        expected = extract_flux_context(flux_module, **sample_inputs).modulated_input

        enable_cpu_dlo(flux_module)
        assert first.norm1.linear.weight.numel() == 0
        actual = extract_flux_context(flux_module, **sample_inputs).modulated_input
        torch.testing.assert_close(actual, expected)
        assert second.norm1.linear.weight.numel() == 0

    def test_run_transformer_blocks_callable(self, flux_module, sample_inputs):
        """Test that run_transformer_blocks is callable."""
        context = extract_flux_context(flux_module, **sample_inputs)
        assert callable(context.run_transformer_blocks)

    def test_postprocess_callable(self, flux_module, sample_inputs):
        """Test that postprocess is callable."""
        context = extract_flux_context(flux_module, **sample_inputs)
        assert callable(context.postprocess)

    def test_postprocess_output_shape(self, flux_module, sample_inputs):
        """Test that postprocess projects back to the input channel width."""
        context = extract_flux_context(flux_module, **sample_inputs)
        output = context.postprocess(context.hidden_states)

        assert output.sample.shape == sample_inputs["hidden_states"].shape

    def test_postprocess_return_tuple_when_return_dict_false(self, flux_module, sample_inputs):
        """Test that postprocess honors return_dict=False."""
        context = extract_flux_context(flux_module, **sample_inputs, return_dict=False)
        output = context.postprocess(context.hidden_states)

        assert isinstance(output, tuple)
        assert len(output) == 1
        assert output[0].shape == sample_inputs["hidden_states"].shape

    def test_without_guidance(self, flux_module_without_guidance, sample_inputs):
        """Test context extraction works for FLUX variants without guidance embeddings."""
        inputs = sample_inputs.copy()
        inputs["guidance"] = None

        context = extract_flux_context(flux_module_without_guidance, **inputs)

        assert context is not None
        assert context.temb is not None

    def test_invalid_module_raises_error(self):
        """Test that invalid module without transformer_blocks raises ValueError."""
        invalid_module = Mock()
        invalid_module.transformer_blocks = []

        with pytest.raises(ValueError, match="Module must have transformer_blocks"):
            extract_flux_context(
                invalid_module,
                hidden_states=torch.randn(1, 16, 64),
                encoder_hidden_states=torch.randn(1, 8, 32),
                pooled_projections=torch.randn(1, 16),
                timestep=torch.tensor([500]),
                img_ids=torch.randint(0, 64, (1, 16, 3)),
                txt_ids=torch.randint(0, 64, (1, 8, 3)),
            )


class _MiniMaxH3FakeLinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        *,
        bias=False,
        params_dtype=None,
        quant_config=None,
        prefix="",
        total_num_heads=None,
        total_num_kv_heads=None,
        **kwargs,
    ):
        del kwargs
        super().__init__()
        self.prefix = prefix
        self.quant_config = quant_config
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=params_dtype or torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=params_dtype or torch.float32))
        else:
            self.register_parameter("bias", None)
        self.num_heads = total_num_heads
        self.num_kv_heads = total_num_kv_heads

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias), None


class _MiniMaxH3FakeMergedLinear(_MiniMaxH3FakeLinear):
    def __init__(self, in_features, out_features, **kwargs):
        super().__init__(in_features, sum(out_features), **kwargs)


class _MiniMaxH3FakeQKVLinear(_MiniMaxH3FakeLinear):
    def __init__(
        self,
        *,
        hidden_size,
        head_size,
        total_num_heads,
        total_num_kv_heads,
        **kwargs,
    ):
        qkv_features = (total_num_heads + 2 * total_num_kv_heads) * head_size
        super().__init__(
            hidden_size,
            qkv_features,
            total_num_heads=total_num_heads,
            total_num_kv_heads=total_num_kv_heads,
            **kwargs,
        )


class _MiniMaxH3FakeAttention(nn.Module):
    class FakeBackend:
        supports_prefix_kv_slicing = False

        @staticmethod
        def get_name() -> str:
            return "FLASH_ATTN"

        # Mirror AttentionBackend.supports_packed_mask_free: H3's packed
        # attention path calls attn_backend.supports_packed_mask_free() to decide
        # whether to build the padding mask. Return False so the fake exercises
        # the masked path (the abstract backend default).
        @classmethod
        def supports_packed_mask_free(cls) -> bool:
            return False

    def __init__(self, **kwargs):
        del kwargs
        super().__init__()
        self.attn_backend = self.FakeBackend
        self.use_ring = False

    def add_schedule_candidate_check(self, check):
        del check

    def effective_attention(self):
        return self, self.attn_backend, None

    def forward(self, q, k, v, metadata=None):
        del k, v, metadata
        return q


def _minimax_h3_small_od_config():
    arch = {
        "num_layers": 1,
        "token_refiner_num_layers": 1,
        "hidden_size": 8,
        "num_attention_heads": 1,
        "attention_head_dim": 8,
        "ffn_hidden_size": 16,
        "latents_dim": 2,
        "audio_latents_dim": 2,
        "patch_size": (1, 2, 2),
        "text_dim": 6,
        "timestep_input_dim": 4,
        "time_embed_hidden_size": 8,
        "time_embed_dim": 4,
        "adaln_out_features": 18 * 8,
        "final_adaln_out_features": 2 * 8,
        "rope_inv_freq_len": 1,
    }
    return SimpleNamespace(
        tf_model_config=arch,
        cache_config={"minimax_h3_adaln_offload": False},
        parallel_config=SimpleNamespace(ulysses_degree=1, use_hsdp=False, hsdp_shard_layers=-1),
    )


def _minimax_h3_sample_kwargs(*, seq_len: int = 8, device: torch.device | str = "cpu") -> dict:
    video_row_dim = 2 * 1 * 2 * 2
    audio_row_dim = 2
    text_len = 2
    img_rows = 2

    img_pos = torch.tensor([2, 3], dtype=torch.long, device=device)
    audio_pos = torch.tensor([4, 5], dtype=torch.long, device=device)
    text_pos = torch.tensor([0, 1], dtype=torch.long, device=device)
    infer_out_pos = img_pos.clone()

    token_tags = torch.full((seq_len,), -1, dtype=torch.long, device=device)
    token_tags[text_pos] = 1
    token_tags[img_pos] = 0
    token_tags[audio_pos] = 2

    inverse_indices = torch.zeros(seq_len, dtype=torch.long, device=device)

    return {
        "x": torch.randn(1, seq_len, video_row_dim, device=device),
        "audio_x": torch.randn(1, seq_len, audio_row_dim, device=device),
        "img_position_ids": torch.zeros(1, seq_len, 3, dtype=torch.float64, device=device),
        "unique_timesteps": torch.tensor([0.5], dtype=torch.float32, device=device),
        "inverse_indices": inverse_indices,
        "update_mask": torch.ones(img_rows, dtype=torch.bool, device=device),
        "token_tags": token_tags,
        "prompt_embeds": torch.randn(text_len, 6, device=device),
        "img_pos_info": {"position_ids": img_pos},
        "audio_pos_info": {"position_ids": audio_pos},
        "text_pos_info": {"position_ids": text_pos},
        "img_pos_for_infer_output_info": {"position_ids": infer_out_pos},
        "packed_seq_params": {
            "cu_seqlens_q": torch.tensor([0, seq_len], dtype=torch.int32, device=device),
            "max_seqlen_q": seq_len,
        },
        "refiner_packed_seq_params": {
            "cu_seqlens_q": torch.tensor([0, text_len], dtype=torch.int32, device=device),
            "max_seqlen_q": text_len,
        },
    }


@pytest.mark.cpu
class TestMiniMaxH3Extractor(BaseExtractorTest):
    """Test extract_minimax_h3_context function."""

    def get_extractor(self):
        return extract_minimax_h3_context

    @pytest.fixture
    def minimax_h3_module(self, monkeypatch):
        """Create a minimal MiniMaxH3DiTModel with fake parallel linears for CPU tests."""
        from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
        from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3

        monkeypatch.setattr(h3, "ColumnParallelLinear", _MiniMaxH3FakeLinear)
        monkeypatch.setattr(h3, "RowParallelLinear", _MiniMaxH3FakeLinear)
        monkeypatch.setattr(blocks, "ColumnParallelLinear", _MiniMaxH3FakeLinear)
        monkeypatch.setattr(blocks, "MergedColumnParallelLinear", _MiniMaxH3FakeMergedLinear)
        monkeypatch.setattr(blocks, "QKVParallelLinear", _MiniMaxH3FakeQKVLinear)
        monkeypatch.setattr(blocks, "RowParallelLinear", _MiniMaxH3FakeLinear)
        monkeypatch.setattr(blocks, "build_attention", _MiniMaxH3FakeAttention)
        monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 1)

        model = h3.MiniMaxH3DiTModel(_minimax_h3_small_od_config(), quant_config=None)
        # Normally loaded from the checkpoint; torch.empty() can contain NaNs.
        # With one frequency per axis, the RoPE inverse frequency is 1.
        model.rope.inv_freq.fill_(1.0)
        for submodule in model.modules():
            if isinstance(submodule, blocks.MiniMaxH3Attention):
                submodule.rope._forward_method = submodule.rope.forward_native
        model.eval()
        return model

    def get_module(self, minimax_h3_module):
        return minimax_h3_module

    @pytest.fixture
    def sample_inputs(self):
        """Create sample packed forward kwargs for MiniMaxH3DiTModel."""
        return _minimax_h3_sample_kwargs(seq_len=8)

    def get_sample_inputs(self, sample_inputs):
        return sample_inputs

    def test_modulated_input_shape(self, minimax_h3_module, sample_inputs):
        """Test that modulated_input matches packed sequence shape [T, H]."""
        context = extract_minimax_h3_context(minimax_h3_module, **sample_inputs)

        seq_len = sample_inputs["x"].shape[1]
        assert context.modulated_input.shape == (seq_len, minimax_h3_module.hidden_size)

    @torch.no_grad()
    def test_teacache_with_distributed_layerwise_offload(
        self, minimax_h3_module, sample_inputs, enable_cpu_dlo, mocker
    ):
        """The statistic needs both AdaLN and RMSNorm before the first block runs."""
        from copy import deepcopy

        from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook
        from vllm_omni.diffusion.offloader.tensor_utils import is_materialized_tensor

        first = minimax_h3_module.blocks[0]
        minimax_h3_module.blocks.append(deepcopy(first))
        expected = extract_minimax_h3_context(minimax_h3_module, **sample_inputs)
        expected_output = expected.postprocess(expected.run_transformer_blocks()[0])

        backend = enable_cpu_dlo(minimax_h3_module)
        assert not is_materialized_tensor(first.norm1.weight)
        assert not is_materialized_tensor(first.adaln_proj.linear.weight)
        hook = TeaCacheHook(TeaCacheConfig(transformer_type="MiniMaxH3DiTModel", coefficients=[0.0] * 5))
        hook.initialize_hook(minimax_h3_module)
        output = hook.new_forward(minimax_h3_module, **sample_inputs)
        torch.testing.assert_close(output, expected_output)
        state = hook.state_manager.get_state()
        torch.testing.assert_close(state.previous_modulated_input, expected.modulated_input)

        for group in backend._all_hook_groups:
            for offload_hook in group:
                offload_hook.offload_layer()
        forward = mocker.spy(first, "forward")
        hook.new_forward(minimax_h3_module, **sample_inputs)
        forward.assert_not_called()
        torch.testing.assert_close(state.previous_modulated_input, expected.modulated_input)
        assert not is_materialized_tensor(minimax_h3_module.blocks[1].norm1.weight)

    @pytest.mark.parametrize(
        ("case", "expected_reads"),
        [("schedule", 2), ("one_group", 3), ("hook", 4), ("lora", 4), ("peer", 4), ("disabled", 4)],
    )
    def test_h3_dlo_modulation_schedule(
        self, minimax_h3_module, sample_inputs, enable_cpu_dlo, mocker, case, expected_reads
    ):
        """Cold slots on both paths must preserve every statistic and the final video/audio rows."""
        from copy import deepcopy

        from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook
        from vllm_omni.diffusion.models.minimax_h3.denoise_loop import MiniMaxH3DenoiseBranch, minimax_h3_denoise_loop
        from vllm_omni.diffusion.offloader import DistributedLayerwiseOffloadHook

        model = minimax_h3_module
        first = model.blocks[0]
        model.blocks.append(deepcopy(first))
        packed = {
            "seq_len": 8,
            "img_pos": torch.tensor([2, 3]),
            "audio_pos": torch.tensor([4, 5]),
            "text_pos": torch.tensor([0, 1]),
            "update_mask": torch.tensor([False, True]),
            "audio_update_mask": torch.tensor([True, False]),
            "cu_seqlens": torch.tensor([0, 8]),
            "img_position_ids": sample_inputs["img_position_ids"][0],
            "latent_grid": torch.tensor([1, 1, 2]),
            "video_row_start": 2,
        }
        device = torch.device("cpu")
        branch = MiniMaxH3DenoiseBranch(
            packed=packed,
            text_embeddings=sample_inputs["prompt_embeds"],
            token_tags=sample_inputs["token_tags"],
            device=device,
        )
        branch.x_base = torch.zeros_like(sample_inputs["x"])
        branch.audio_x_base = torch.zeros_like(sample_inputs["audio_x"])
        config = TeaCacheConfig(
            transformer_type="MiniMaxH3DiTModel", rel_l1_thresh=0.15, coefficients=[0.0, 0.0, 0.0, 0.0, 0.1]
        )
        apply_teacache_hook(model, config)
        tea = model._hook_registry.get_hook(TeaCacheHook._HOOK_NAME)
        if case == "hook":
            first.adaln_proj.register_forward_hook(lambda *_: None)
        if case == "lora":
            from vllm.lora.layers import BaseLayerWithLoRA

            class WrappedProjection(BaseLayerWithLoRA):
                def __init__(self, base_layer):
                    nn.Module.__init__(self)
                    self.base_layer = base_layer

                def forward(self, x):
                    return self.base_layer(x)

            model.time_embedder.proj_in = WrappedProjection(model.time_embedder.proj_in)
        if case == "disabled":
            model.adaln_cache.max_bytes = 0
        if case == "one_group":
            model.adaln_cache.max_bytes = 4 * 3 * 2 * model.hidden_size * torch.bfloat16.itemsize

        def run(backend=None):
            tea.reset_state(model)
            stats = []

            def finish_step(*_):
                stats.append(tea.state_manager.get_state().previous_modulated_input)
                if backend is not None:
                    for group in backend._all_hook_groups:
                        for hook in group:
                            hook.offload_layer()

            output = minimax_h3_denoise_loop(
                model=model,
                positive=branch,
                initial_video_rows=sample_inputs["x"][0, 2:4],
                initial_audio_rows=sample_inputs["audio_x"][0, 4:6],
                keyframe_cond_rows=sample_inputs["x"][0, 2:3],
                audio_ref_rows=sample_inputs["audio_x"][0, 5:6],
                sigmas_video=[1.0, 0.8, 0.55, 0.01, 0.0],
                sigmas_audio=[1.0, 0.65, 0.55, 0.2, 0.0],
                imgvid_cond_noise_aug_for_inference=0.9,
                update_progress=finish_step,
                device=device,
            )
            assert "teacache_modulation" not in branch.static_kwargs
            return stats, output

        expected = run()
        backend = enable_cpu_dlo(model)
        dlo = first._hook_registry.get_hook(DistributedLayerwiseOffloadHook._HOOK_NAME)
        if case == "peer":
            mocker.patch.object(dlo, "any_rank_needs_weights", return_value=True)
        read = mocker.spy(dlo, "prepare_for_direct_read")
        actual = run(backend)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert read.call_count == expected_reads

    def test_run_transformer_blocks_callable(self, minimax_h3_module, sample_inputs):
        """Test that run_transformer_blocks is callable."""
        context = extract_minimax_h3_context(minimax_h3_module, **sample_inputs)
        assert callable(context.run_transformer_blocks)

    def test_postprocess_callable(self, minimax_h3_module, sample_inputs):
        """Test that postprocess is callable."""
        context = extract_minimax_h3_context(minimax_h3_module, **sample_inputs)
        assert callable(context.postprocess)

    def test_postprocess_output_shape(self, minimax_h3_module, sample_inputs):
        """Test that postprocess returns video/audio logits for infer rows."""
        context = extract_minimax_h3_context(minimax_h3_module, **sample_inputs)
        (hidden,) = context.run_transformer_blocks()
        video_logits, audio_logits = context.postprocess(hidden)

        num_video_rows = sample_inputs["img_pos_info"]["position_ids"].shape[0]
        num_audio_rows = sample_inputs["audio_pos_info"]["position_ids"].shape[0]
        assert video_logits.shape[0] == num_video_rows
        assert audio_logits.shape[0] == num_audio_rows

    def test_extractor_matches_native_forward(self, minimax_h3_module, sample_inputs):
        """The uncached extractor path must preserve the model's forward result."""
        expected_video, expected_audio = minimax_h3_module(**sample_inputs)

        context = extract_minimax_h3_context(minimax_h3_module, **sample_inputs)
        (hidden,) = context.run_transformer_blocks()
        actual_video, actual_audio = context.postprocess(hidden)

        torch.testing.assert_close(actual_video, expected_video)
        torch.testing.assert_close(actual_audio, expected_audio)

    def test_extractor_uses_prepared_rope_table(
        self,
        minimax_h3_module,
        sample_inputs,
        monkeypatch,
    ):
        """TeaCache must consume the denoise-loop RoPE table without rebuilding it."""
        rope_table = minimax_h3_module.prepare_rope_table(
            sample_inputs["img_position_ids"],
            seq_len=sample_inputs["x"].shape[1],
        )

        def unexpected_rope_build(*args, **kwargs):
            raise AssertionError("TeaCache extractor rebuilt the prepared RoPE table")

        monkeypatch.setattr(minimax_h3_module, "prepare_rope_table", unexpected_rope_build)
        monkeypatch.setattr(minimax_h3_module.rope, "forward", unexpected_rope_build)
        context = extract_minimax_h3_context(
            minimax_h3_module,
            **{**sample_inputs, "rope_table": rope_table},
        )
        context.run_transformer_blocks()

    def test_run_transformer_blocks_forwards_packed_layout(
        self,
        minimax_h3_module,
        sample_inputs,
        monkeypatch,
    ):
        """The extractor block call must mirror the native packed contract."""
        from vllm_omni.diffusion.attention.backends.abstract import VideoTokenLayout

        video_layout = VideoTokenLayout(prefix_len=2, latent_grid=(1, 1, 2))
        inputs = {**sample_inputs, "video_token_layout": video_layout}
        block = minimax_h3_module.blocks[0]
        original_forward = block.forward
        received: list[tuple[int, VideoTokenLayout | None]] = []

        def capture_forward(*args, **kwargs):
            received.append((kwargs["packed_total"], kwargs["video_layout"]))
            return original_forward(*args, **kwargs)

        monkeypatch.setattr(block, "forward", capture_forward)
        context = extract_minimax_h3_context(minimax_h3_module, **inputs)
        context.run_transformer_blocks()

        assert received == [(sample_inputs["x"].shape[1], video_layout)]

    def test_teacache_reuses_h3_block_residual(self, minimax_h3_module, sample_inputs, monkeypatch):
        """A guaranteed cache hit must skip the H3 transformer block."""
        from vllm_omni.diffusion.cache.teacache.config import TeaCacheConfig
        from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook

        block = minimax_h3_module.blocks[0]
        original_forward = block.forward
        block_calls = 0

        def counted_forward(*args, **kwargs):
            nonlocal block_calls
            block_calls += 1
            return original_forward(*args, **kwargs)

        monkeypatch.setattr(block, "forward", counted_forward)
        hook = TeaCacheHook(
            TeaCacheConfig(
                transformer_type="MiniMaxH3DiTModel",
                rel_l1_thresh=0.3,
            )
        )
        hook.initialize_hook(minimax_h3_module)

        hook.new_forward(minimax_h3_module, **sample_inputs)
        video_logits, audio_logits = hook.new_forward(minimax_h3_module, **sample_inputs)

        assert block_calls == 1
        assert video_logits.shape[0] == sample_inputs["img_pos_info"]["position_ids"].shape[0]
        assert audio_logits.shape[0] == sample_inputs["audio_pos_info"]["position_ids"].shape[0]

    @pytest.mark.sp
    def test_teacache_strict_sp_keeps_cache_state_rank_local(
        self,
        minimax_h3_module,
        sample_inputs,
        monkeypatch,
    ):
        """Strict SP must not mix local TeaCache state with gathered block rows."""
        from vllm_omni.diffusion.cache.teacache.config import TeaCacheConfig
        from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook
        from vllm_omni.diffusion.distributed import parallel_state
        from vllm_omni.diffusion.layers import indexed_modulation

        seq_len = sample_inputs["x"].shape[1]
        local_len = seq_len // 2
        hidden_size = minimax_h3_module.hidden_size
        video_width = minimax_h3_module.arch.latents_dim * math.prod(minimax_h3_module.arch.patch_size)
        audio_width = minimax_h3_module.arch.audio_latents_dim
        captured_modulation_indices: list[torch.Tensor] = []

        class _StrictSPPrepare(nn.Module):
            def __init__(self):
                super().__init__()
                self.global_indices: list[torch.Tensor] = []

            def forward(self, hidden, rope_table, combined_indices):
                assert hidden.shape[0] == local_len
                assert rope_table.shape[0] == local_len
                self.global_indices.append(combined_indices.clone())
                return hidden, rope_table, combined_indices.narrow(0, 0, local_len)

        class _StrictSPGather(nn.Module):
            def __init__(self):
                super().__init__()
                self.inputs: list[torch.Tensor] = []
                self.outputs: list[torch.Tensor] = []

            def forward(self, tensor):
                self.inputs.append(tensor.clone())
                if tensor.shape[-1] == hidden_size:
                    raise AssertionError("TeaCache must not gather hidden states in strict SP")
                assert tensor.shape == (local_len, video_width + audio_width)
                # Model the all-gather of compact logits from every SP rank.
                # postprocess() indexes the resulting global layout with
                # infer_out_pos/audio_pos, including rows owned by another rank.
                gathered = tensor.repeat(seq_len // local_len, 1)
                assert gathered.shape == (seq_len, video_width + audio_width)
                self.outputs.append(gathered)
                return gathered

        class _StrictSPGroup:
            def __init__(self):
                super().__init__()
                self.local_decisions: list[int] = []
                self.ops = []

            def all_reduce(self, decision, op):
                self.local_decisions.append(int(decision.item()))
                self.ops.append(op)
                # Simulate another rank requiring the second step to execute
                # the collective block path even though this rank would cache.
                if len(self.local_decisions) == 2:
                    decision.fill_(1)
                return decision

        class _StrictSPBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.block_indices: list[torch.Tensor] = []

            def adaln_proj(self, t_emb):
                del t_emb
                zeros = torch.zeros(3, hidden_size, dtype=torch.float32)
                return zeros, zeros

            def norm1(self, hidden):
                return hidden.clone()

            def forward(self, hidden, *, combined_indices, rope_table, **kwargs):
                del kwargs
                assert hidden.shape[0] == local_len
                assert rope_table.shape[0] == local_len
                self.block_indices.append(combined_indices.clone())
                return hidden + 1

        class _StrictSPFinalLayer(nn.Module):
            def forward(self, hidden, *, t_emb, inverse_indices):
                del t_emb, inverse_indices
                assert hidden.shape == (local_len, hidden_size)
                return hidden[:, :video_width].float(), hidden[:, :audio_width].float()

        local_prepare = _StrictSPPrepare()
        gather = _StrictSPGather()
        sp_group = _StrictSPGroup()
        block = _StrictSPBlock()
        minimax_h3_module.local_sp_prepare = local_prepare
        minimax_h3_module.sp_gather = gather
        minimax_h3_module.blocks = nn.ModuleList([block])
        minimax_h3_module.final_layer = _StrictSPFinalLayer()
        monkeypatch.setattr(minimax_h3_module, "_rope_local_span", lambda _seq_len: (0, local_len))
        monkeypatch.setattr(
            minimax_h3_module,
            "_embed",
            lambda **kwargs: (
                torch.arange(local_len * hidden_size, dtype=torch.float32).reshape(local_len, hidden_size),
                torch.zeros(3, hidden_size, dtype=torch.float32),
            ),
        )
        monkeypatch.setattr(
            minimax_h3_module,
            "prepare_rope_table",
            lambda *args, **kwargs: torch.zeros(local_len, 6, dtype=torch.float32),
        )
        monkeypatch.setattr(parallel_state, "get_sp_group", lambda: sp_group)

        original_indexed_scale_shift = indexed_modulation.indexed_scale_shift_

        def capture_indexed_scale_shift(hidden, shift, scale, indices):
            captured_modulation_indices.append(indices.clone())
            return original_indexed_scale_shift(hidden, shift, scale, indices)

        monkeypatch.setattr(indexed_modulation, "indexed_scale_shift_", capture_indexed_scale_shift)

        local_img_pos = torch.tensor([0, 1])
        local_audio_pos = torch.tensor([2, 3])
        token_tags = torch.full((seq_len,), -1, dtype=torch.long)
        token_tags[local_img_pos] = 0
        token_tags[local_audio_pos] = 2
        inverse_indices = torch.zeros(seq_len, dtype=torch.long)
        inputs = {
            **sample_inputs,
            "inverse_indices": inverse_indices,
            "token_tags": token_tags,
            "update_mask": torch.ones(local_img_pos.numel(), dtype=torch.bool),
            "prompt_embeds": torch.empty(0, 6),
            "img_pos_info": {"position_ids": local_img_pos},
            "audio_pos_info": {"position_ids": local_audio_pos},
            "text_pos_info": {"position_ids": torch.empty(0, dtype=torch.long)},
            "img_pos_for_infer_output_info": {"position_ids": local_img_pos},
            "refiner_packed_seq_params": {
                "cu_seqlens_q": torch.tensor([0, 0], dtype=torch.int32),
                "max_seqlen_q": 0,
            },
        }
        expected_local_indices = (inverse_indices * 3 + token_tags.clamp(min=0))[:local_len]

        hook = TeaCacheHook(
            TeaCacheConfig(
                transformer_type="MiniMaxH3DiTModel",
                rel_l1_thresh=0.3,
            )
        )
        hook.initialize_hook(minimax_h3_module)

        hook.new_forward(minimax_h3_module, **inputs)
        hook.new_forward(minimax_h3_module, **inputs)
        video_logits, audio_logits = hook.new_forward(minimax_h3_module, **inputs)
        state = hook.state_manager.get_state()

        assert state.previous_residual is not None
        assert state.previous_residual.shape == (local_len, hidden_size)
        assert len(captured_modulation_indices) == 3
        assert all(torch.equal(indices, expected_local_indices) for indices in captured_modulation_indices)
        assert sp_group.local_decisions == [1, 0, 0]
        assert len(sp_group.ops) == 3
        assert all(op == torch.distributed.ReduceOp.MAX for op in sp_group.ops)
        assert len(local_prepare.global_indices) == 2
        assert all(indices.shape == (seq_len,) for indices in local_prepare.global_indices)
        assert len(block.block_indices) == 2
        assert all(torch.equal(indices, expected_local_indices) for indices in block.block_indices)
        assert len(gather.inputs) == 3
        assert video_logits.shape == (local_img_pos.numel(), video_width)
        assert audio_logits.shape == (local_audio_pos.numel(), audio_width)

    @pytest.mark.cpu
    def test_teacache_non_strict_sp_gathers_hidden_once(
        self,
        minimax_h3_module,
        sample_inputs,
        monkeypatch,
    ):
        """The non-strict SP cache path must not gather global hidden rows twice."""
        from vllm_omni.diffusion.cache.teacache.config import TeaCacheConfig
        from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook

        class _Prepare(nn.Module):
            def forward(self, hidden, rope_table, combined_indices):
                return hidden, rope_table, combined_indices

        class _Gather(nn.Module):
            def __init__(self):
                super().__init__()
                self.inputs: list[torch.Tensor] = []

            def forward(self, tensor):
                self.inputs.append(tensor.clone())
                return tensor

        seq_len = sample_inputs["x"].shape[1]
        gather = _Gather()
        minimax_h3_module.sp_prepare = _Prepare()
        minimax_h3_module.sp_gather = gather
        monkeypatch.setattr(minimax_h3_module, "_rope_local_span", lambda _seq_len: (0, seq_len))

        hook = TeaCacheHook(
            TeaCacheConfig(
                transformer_type="MiniMaxH3DiTModel",
                rel_l1_thresh=0.3,
            )
        )
        hook.initialize_hook(minimax_h3_module)
        hook.new_forward(minimax_h3_module, **sample_inputs)

        assert len(gather.inputs) == 1
        assert gather.inputs[0].shape == (seq_len, minimax_h3_module.hidden_size)

    def test_invalid_module_raises_error(self):
        """Test that invalid module without blocks raises ValueError."""
        invalid_module = Mock()
        invalid_module.blocks = []

        with pytest.raises(ValueError, match="Module must have blocks"):
            extract_minimax_h3_context(invalid_module, **_minimax_h3_sample_kwargs())
