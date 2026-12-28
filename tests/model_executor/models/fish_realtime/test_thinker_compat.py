# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Standalone compatibility tests for Fish Realtime1-Mini MTP, GDN fallback, and parser cache."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_streaming_parsers_share_the_compiled_special_token_lexer():
    """Vocabularies with thousands of audio tokens must not recompile per request."""
    from vllm.parser.engine.parser_engine_config import ParserEngineConfig
    from vllm.parser.engine.streaming_parser_engine import _build_drop_info

    tokenizer = Mock(all_special_tokens=["<|a|>", "<|keep|>"], all_special_ids=[100, 102])
    config = ParserEngineConfig(name="test", preserve_tokens=frozenset({"<|keep|>"}))

    first = _build_drop_info(config, tokenizer)

    assert first is not None and set(first.extra_token_ids) == {100}
    assert _build_drop_info(config, tokenizer) is first


def test_fish_realtime_mtp_config_override_isolation():
    from vllm.config.speculative import SpeculativeConfig

    import vllm_omni.patch  # noqa: F401

    class _FakeConfig:
        def __init__(self, **kwargs: Any) -> None:
            for key, val in kwargs.items():
                setattr(self, key, val)

        def get_text_config(self) -> Any:
            return getattr(self, "text_config", self)

        def update(self, mapping: dict[str, Any]) -> None:
            for key, val in mapping.items():
                setattr(self, key, val)

    # 0. Override function must be module-level so EngineCore spawn can pickle VllmConfig.
    import importlib

    override_fn = SpeculativeConfig.hf_config_override
    assert "<locals>" not in override_fn.__qualname__
    assert getattr(importlib.import_module(override_fn.__module__), override_fn.__qualname__) is override_fn

    # 1. Fish Realtime1-Mini-Thinker (fish_omni, audio_decoder_config=None, mtp_num_hidden_layers=1)
    #    rewrites cleanly to qwen3_5_mtp + FishRealtimeThinkerMTP.
    thinker_cfg = _FakeConfig(
        model_type="fish_omni",
        architectures=["FishOmniModel"],
        audio_decoder_config=None,
        text_config=_FakeConfig(mtp_num_hidden_layers=1),
    )
    mapped = SpeculativeConfig.hf_config_override(thinker_cfg)
    assert mapped.model_type == "qwen3_5_mtp"
    assert mapped.architectures == ["FishRealtimeThinkerMTP"]
    assert mapped.n_predict == 1

    # 2. Drama 3 (fish_omni with audio_decoder_config != None) is untouched.
    drama3_cfg = _FakeConfig(
        model_type="fish_omni",
        architectures=["FishOmniModel"],
        audio_decoder_config={"hidden_size": 64},
        text_config=_FakeConfig(mtp_num_hidden_layers=1),
    )
    drama3_out = SpeculativeConfig.hf_config_override(drama3_cfg)
    assert drama3_out.model_type == "fish_omni"
    assert drama3_out.architectures == ["FishOmniModel"]

    # 3. FishOmni without MTP layers (0 or None) is untouched.
    for mtp_layers in (0, None):
        no_mtp_cfg = _FakeConfig(
            model_type="fish_omni",
            architectures=["FishOmniModel"],
            audio_decoder_config=None,
            text_config=_FakeConfig(mtp_num_hidden_layers=mtp_layers),
        )
        no_mtp_out = SpeculativeConfig.hf_config_override(no_mtp_cfg)
        assert no_mtp_out.model_type == "fish_omni"
        assert no_mtp_out.architectures == ["FishOmniModel"]

    # 4. Unrelated built-in model types (e.g. qwen3_5_moe) keep upstream behavior.
    qwen_cfg = _FakeConfig(
        model_type="qwen3_5_moe",
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        text_config=_FakeConfig(mtp_num_hidden_layers=1, num_attention_heads=16),
    )
    qwen_out = SpeculativeConfig.hf_config_override(qwen_cfg)
    assert qwen_out.model_type == "qwen3_5_mtp"
    assert qwen_out.architectures == ["Qwen3_5MoeMTP"]

    # 5. Explicit transformers_mtp_overrides bypasses custom Fish rewrite.
    t_cfg = _FakeConfig(
        model_type="fish_omni",
        architectures=["FishOmniModel"],
        audio_decoder_config=None,
        text_config=_FakeConfig(mtp_num_hidden_layers=1),
    )
    t_out = SpeculativeConfig.hf_config_override(t_cfg, {"architectures": ["CustomMTP"]})
    assert t_out.architectures == ["CustomMTP"]
    assert t_out.model_type == "fish_omni"


def test_flashinfer_gdn_install_skipped_for_mtp_and_prefix_caching(monkeypatch):
    import vllm_omni.model_executor.models.fish_omni.gdn as gdn_mod
    from vllm_omni.model_executor.models.fish_realtime import atd as atd_mod
    from vllm_omni.model_executor.models.fish_realtime import thinker as thinker_mod

    installed: list[object] = []
    monkeypatch.setattr(gdn_mod, "install_drama3_gdn", lambda m: installed.append(m))

    class _DummyGdnModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enable_fused_gdn_decode = True

    cfg_spec = SimpleNamespace(speculative_config=object(), cache_config=SimpleNamespace(enable_prefix_caching=False))
    cfg_pc = SimpleNamespace(speculative_config=None, cache_config=SimpleNamespace(enable_prefix_caching=True))
    cfg_ok = SimpleNamespace(speculative_config=None, cache_config=SimpleNamespace(enable_prefix_caching=False))

    for mod in (thinker_mod, atd_mod):
        # Non-CUDA skips unconditionally.
        monkeypatch.setattr(mod.current_platform, "is_cuda_alike", lambda: False)
        m_cpu = _DummyGdnModule()
        mod._maybe_install_flashinfer_gdn(m_cpu, cfg_ok)  # type: ignore[arg-type]
        assert m_cpu.enable_fused_gdn_decode is True
        assert installed == []

        # CUDA skips when speculative decoding or prefix caching is enabled.
        monkeypatch.setattr(mod.current_platform, "is_cuda_alike", lambda: True)
        m_spec = _DummyGdnModule()
        m_pc = _DummyGdnModule()
        mod._maybe_install_flashinfer_gdn(m_spec, cfg_spec)  # type: ignore[arg-type]
        mod._maybe_install_flashinfer_gdn(m_pc, cfg_pc)  # type: ignore[arg-type]
        assert m_spec.enable_fused_gdn_decode is True
        assert m_pc.enable_fused_gdn_decode is True
        assert installed == []

        # CUDA installs Drama 3 GDN and disables fused GDN decode when both are off.
        m_ok = _DummyGdnModule()
        mod._maybe_install_flashinfer_gdn(m_ok, cfg_ok)  # type: ignore[arg-type]
        assert m_ok.enable_fused_gdn_decode is False
        assert installed == [m_ok]
        installed.clear()


def test_import_vllm_omni_does_not_load_the_streaming_parser():
    """openai_harmony is a Rust library whose TLS segment can exhaust glibc's dynamic TLS slots."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "import vllm_omni; "
        "assert 'vllm.parser.engine.streaming_parser_engine' not in sys.modules, 'streaming_parser_engine loaded eagerly'; "
        "assert 'openai_harmony' not in sys.modules, 'openai_harmony loaded eagerly'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
