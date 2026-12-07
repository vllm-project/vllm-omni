# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Verify isolation between dense attention imports and paged cache specs."""

import subprocess
import sys
import textwrap

import pytest
import torch
from vllm.config import CacheConfig, DeviceConfig, VllmConfig
from vllm.v1 import kv_cache_interface

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _attention_layer(role: str | None):
    """Return a real attention layer with only its cache role initialized."""
    from vllm_omni.diffusion.attention.layer import Attention

    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.paged_kv_cache_role = role
    return layer


@pytest.mark.parametrize("spec_source", ["simulated", "native"])
def test_dense_attention_import_without_paged_spec(spec_source: str):
    if spec_source == "native" and hasattr(kv_cache_interface, "FullAttentionSpec"):
        pytest.skip("This scenario requires a vLLM without the legacy paged cache API")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                import builtins
                import sys

                import torch
                from vllm.v1 import kv_cache_interface

                layer_module = "vllm_omni.diffusion.attention.layer"
                assert layer_module not in sys.modules
                if sys.argv[1] == "simulated":
                    original_import = builtins.__import__

                    def import_without_paged_spec(name, globals=None, locals=None, fromlist=(), level=0):
                        if (
                            name == kv_cache_interface.__name__
                            and globals is not None
                            and globals.get("__name__") == layer_module
                            and "FullAttentionSpec" in (fromlist or ())
                        ):
                            raise ImportError("cannot import name 'FullAttentionSpec' from " + name)
                        return original_import(name, globals, locals, fromlist, level)

                    builtins.__import__ = import_without_paged_spec
                else:
                    assert not hasattr(kv_cache_interface, "FullAttentionSpec")

                from vllm_omni.diffusion.attention.layer import Attention

                layer = Attention.__new__(Attention)
                torch.nn.Module.__init__(layer)
                layer.paged_kv_cache_role = None
                assert layer.get_kv_cache_spec(None) is None
            """),
            spec_source,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_paged_attention_still_requires_native_spec(monkeypatch):
    layer = _attention_layer("self")
    monkeypatch.delattr(kv_cache_interface, "FullAttentionSpec", raising=False)

    with pytest.raises(ImportError, match="FullAttentionSpec"):
        layer.get_kv_cache_spec(None)


@pytest.mark.parametrize("causal", [False, True])
def test_paged_attention_preserves_native_spec(causal):
    spec_type = getattr(kv_cache_interface, "FullAttentionSpec", None)
    if spec_type is None:
        pytest.skip("The installed vLLM does not expose the legacy paged cache API")
    assert isinstance(spec_type, type)

    from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend

    layer = _attention_layer("self")
    layer.attn_backend = SDPABackend
    layer.paged_kv_cache_dtype = torch.bfloat16
    layer.num_kv_heads = 2
    layer.head_size = 8
    layer.causal = causal
    config = VllmConfig(cache_config=CacheConfig(block_size=16), device_config=DeviceConfig(device="cpu"))

    spec = layer.get_kv_cache_spec(config)

    assert spec.block_size == 16
    assert spec.num_kv_heads == 2
    assert spec.head_size == 8
    assert spec.dtype == torch.bfloat16
    assert spec.non_causal is not causal
    assert spec.page_size_bytes == 1024
    assert type(spec) is spec_type
