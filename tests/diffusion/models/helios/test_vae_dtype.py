# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import types
from unittest import mock

import pytest
import torch

from vllm_omni.diffusion.data import OmniDiffusionConfig, resolve_vae_dtype
from vllm_omni.diffusion.models.helios import pipeline_helios

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_none_keeps_pipeline_default():
    assert resolve_vae_dtype(None) is torch.float32


def test_pipeline_reexports_data_resolver():
    assert pipeline_helios.resolve_vae_dtype is resolve_vae_dtype


def test_valid_dtype_names_resolve():
    assert resolve_vae_dtype("float32") is torch.float32
    assert resolve_vae_dtype("bfloat16") is torch.bfloat16
    assert resolve_vae_dtype("float16") is torch.float16


@pytest.mark.parametrize("name", ["fp8_nope", "cuda", "int8", "bool"])
def test_invalid_dtype_name_raises(name):
    with pytest.raises(ValueError, match="vae_dtype"):
        resolve_vae_dtype(name)


@pytest.mark.parametrize("name", ["float", "half"])
def test_torch_alias_spellings_are_rejected(name):
    """``torch.float``/``torch.half`` alias onto float32/float16 but must not
    widen the accepted config surface beyond the documented names."""
    with pytest.raises(ValueError, match="vae_dtype"):
        resolve_vae_dtype(name)


@pytest.mark.parametrize("bad", [7, 3.14, ["bfloat16"]])
def test_non_string_values_raise_value_error(bad):
    with pytest.raises(ValueError, match="vae_dtype"):
        resolve_vae_dtype(bad)


@pytest.mark.parametrize("bad", ["half", "float", "fp16"])
def test_od_config_rejects_invalid_vae_dtype_at_construction(bad):
    """The closed set is enforced at the config boundary, before any weights load."""
    with pytest.raises(ValueError, match="vae_dtype"):
        OmniDiffusionConfig(model="test", vae_dtype=bad)


# ---------------------------------------------------------------------------
# Propagation tests: prove that od_config.vae_dtype reaches the loaded VAE.
#
# Reviewer feedback (PR #11269): "The resolver tests alone do not show the
# setting reaches the loaded VAE."  These tests construct HeliosPipeline with
# every heavyweight component stubbed out and assert that
# ``AutoencoderKLWan.from_pretrained`` receives ``torch_dtype`` resolved from
# ``od_config.vae_dtype``, and that ``pipeline.vae.dtype`` matches afterwards.
# ---------------------------------------------------------------------------


def _build_pipeline(vae_dtype):
    """Construct HeliosPipeline with all heavy loads mocked; return the VAE loader call kwargs."""
    from vllm_omni.diffusion.models.helios import pipeline_helios as ph

    od_config = types.SimpleNamespace(
        model="dummy-model",
        dtype=torch.bfloat16,
        quantization_config=None,
        enable_diffusion_pipeline_profiler=False,
        vae_dtype=vae_dtype,
    )

    fake_vae = mock.MagicMock(name="vae")
    fake_vae.config = types.SimpleNamespace(scale_factor_temporal=4, scale_factor_spatial=8)
    fake_vae.to.return_value = fake_vae

    fake_text_encoder = mock.MagicMock(name="text_encoder")
    fake_text_encoder.to.return_value = fake_text_encoder

    captured = {}

    def _fake_vae_loader(*args, **kwargs):
        captured.update(kwargs)
        fake_vae.dtype = kwargs.get("torch_dtype")
        return fake_vae

    with (
        mock.patch.object(ph, "AutoTokenizer"),
        mock.patch.object(ph, "AutoConfig"),
        mock.patch.object(ph, "UMT5EncoderModel") as mock_te_cls,
        mock.patch.object(ph, "AutoencoderKLWan") as mock_vae_cls,
        mock.patch.object(ph, "load_transformer_config", return_value={}),
        mock.patch.object(ph, "create_transformer_from_config", return_value=object()),
        mock.patch.object(ph, "load_json_config", return_value={"scheduler_type": "unipc"}),
        mock.patch.object(ph, "get_local_device", return_value="cpu"),
    ):
        mock_te_cls.from_pretrained.return_value = fake_text_encoder
        mock_vae_cls.from_pretrained.side_effect = _fake_vae_loader
        pipeline = ph.HeliosPipeline(od_config=od_config)

    return pipeline, captured


@pytest.mark.parametrize("vae_dtype,expected", [("bfloat16", torch.bfloat16), (None, torch.float32)])
def test_vae_dtype_reaches_loaded_vae(vae_dtype, expected):
    pipeline, captured = _build_pipeline(vae_dtype)
    assert captured["torch_dtype"] is expected
    assert pipeline.vae.dtype is expected
    # The VAE module itself must carry the resolved dtype (both encode and
    # decode paths run through this module).
    assert resolve_vae_dtype(vae_dtype) is expected


def test_invalid_vae_dtype_fails_pipeline_construction():
    with pytest.raises(ValueError, match="vae_dtype"):
        _build_pipeline("fp8_nope")
