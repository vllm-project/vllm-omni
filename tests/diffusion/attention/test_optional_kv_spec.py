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
                removed = {
                    kv_cache_interface.__name__: {"FullAttentionSpec"},
                    "vllm.v1.core.kv_cache_planning": {"get_kv_cache_configs"},
                    "vllm.v1.core.kv_cache_utils": {"generate_scheduler_kv_cache_config"},
                }
                if sys.argv[1] == "simulated":
                    original_import = builtins.__import__

                    def import_without_paged_spec(name, globals=None, locals=None, fromlist=(), level=0):
                        if (
                            name in removed
                            and globals is not None
                            and globals.get("__name__", "").startswith("vllm_omni.")
                            and removed[name].intersection(fromlist or ())
                        ):
                            raise ImportError("optional paged cache API is unavailable: " + name)
                        return original_import(name, globals, locals, fromlist, level)

                    builtins.__import__ = import_without_paged_spec
                else:
                    assert not hasattr(kv_cache_interface, "FullAttentionSpec")

                from vllm_omni.diffusion.attention.layer import Attention

                from vllm_omni.diffusion.data import OmniDiffusionConfig
                from vllm_omni.diffusion.diffusion_kv.initialization import initialize_diffusion_kv_control_plane

                assert initialize_diffusion_kv_control_plane(None, OmniDiffusionConfig()) is None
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


@pytest.mark.parametrize("causal", [False, True])
def test_paged_attention_preserves_native_spec(causal, monkeypatch):
    from vllm_omni.diffusion.attention.layer import DiffusionFullAttentionSpec

    monkeypatch.delattr(kv_cache_interface, "FullAttentionSpec", raising=False)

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
    assert isinstance(spec, kv_cache_interface.AttentionSpec)
    assert type(spec) is DiffusionFullAttentionSpec


def test_paged_builder_rejects_missing_native_planner(monkeypatch):
    from vllm.v1.core import kv_cache_planning

    from vllm_omni.diffusion.diffusion_kv.initialization import build_native_kv_cache_configs

    monkeypatch.delattr(kv_cache_planning, "get_kv_cache_configs", raising=False)
    with pytest.raises(ImportError, match="get_kv_cache_configs"):
        build_native_kv_cache_configs(None, [], [])
