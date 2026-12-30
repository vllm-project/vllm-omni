# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Standalone compatibility tests for Fish Realtime1-Mini MTP, GDN fallback, and parser cache."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import regex as re
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _MutableFakeTokenizer:
    """Tokenizer stub whose special tokens/IDs can be mutated in place."""

    def __init__(self, tokens: list[str], ids: list[int]) -> None:
        self.all_special_tokens = list(tokens)
        self.all_special_ids = list(ids)


class _BrokenTokenizer:
    """Tokenizer stub raising NotImplementedError on special token lookup."""

    @property
    def all_special_tokens(self) -> list[str]:
        raise NotImplementedError

    @property
    def all_special_ids(self) -> list[int]:
        raise NotImplementedError


def _make_parser_config(
    *,
    terminal_defs: tuple[Any, ...] = (),
    token_id_terminals: dict[int, str] | None = None,
    terminal_literals: frozenset[str] = frozenset(),
    preserve_tokens: frozenset[str] = frozenset(),
) -> SimpleNamespace:
    return SimpleNamespace(
        terminal_defs=terminal_defs,
        token_id_terminals=dict(token_id_terminals or {}),
        terminal_literals=frozenset(terminal_literals),
        preserve_tokens=frozenset(preserve_tokens),
    )


def test_streaming_parser_drop_info_cache_hits_mutations_flags_and_bounds():
    from vllm.parser.engine import streaming_parser_engine as spe

    import vllm_omni.patch  # noqa: F401

    build_fn = spe._build_drop_info
    assert getattr(build_fn, "_omni_drop_info_cached", False) is True

    build_fn.cache_clear()
    try:
        tok = _MutableFakeTokenizer(["<|a|>", "<|b|>", "<|keep|>"], [100, 101, 102])
        cfg_keep = _make_parser_config(preserve_tokens=frozenset({"<|keep|>"}))

        # 1. Repeated calls with identical immutable snapshot hit cache.
        res1 = build_fn(cfg_keep, tok)
        res2 = build_fn(cfg_keep, tok)
        assert res1 is res2
        assert res1 is not None
        assert 102 not in res1.extra_token_ids
        assert 100 in res1.extra_token_ids and 101 in res1.extra_token_ids
        info_hit = build_fn.cache_info()
        assert info_hit.hits == 1 and info_hit.misses == 1

        # 2. Mutating special tokens on the same tokenizer instance invalidates lookup (no stale cache).
        tok.all_special_tokens.append("<|c|>")
        tok.all_special_ids.append(103)
        res3 = build_fn(cfg_keep, tok)
        assert res3 is not None and res3 is not res1
        assert 103 in res3.extra_token_ids
        assert build_fn.cache_info().misses == 2

        # 3. Changing preserve_tokens / terminal_literals / token_id_terminals yields distinct entries.
        cfg_keep_more = _make_parser_config(preserve_tokens=frozenset({"<|keep|>", "<|a|>"}))
        res_keep_more = build_fn(cfg_keep_more, tok)
        assert res_keep_more is not None and res_keep_more is not res3
        assert 100 not in res_keep_more.extra_token_ids
        assert 101 in res_keep_more.extra_token_ids

        # 4. LexerShape / TerminalDef fields (flags, is_literal, literal) differentiate cache keys.
        td_plain = SimpleNamespace(
            name="T",
            pattern=re.compile(r"<\|a\|>"),
            is_literal=False,
            literal=None,
            priority=0,
        )
        td_icase = SimpleNamespace(
            name="T",
            pattern=re.compile(r"<\|a\|>", re.IGNORECASE),
            is_literal=False,
            literal=None,
            priority=0,
        )
        td_lit = SimpleNamespace(
            name="T",
            pattern=re.compile(r"<\|a\|>"),
            is_literal=True,
            literal="<|a|>",
            priority=0,
        )
        before_td_misses = build_fn.cache_info().misses
        build_fn(_make_parser_config(terminal_defs=(td_plain,)), tok)
        build_fn(_make_parser_config(terminal_defs=(td_icase,)), tok)
        build_fn(_make_parser_config(terminal_defs=(td_lit,)), tok)
        assert build_fn.cache_info().misses == before_td_misses + 3

        # 5. Tokenizer raising NotImplementedError falls through cleanly without crashing.
        assert build_fn(cfg_keep, _BrokenTokenizer()) is None

        # 6. Bounded LRU respects maxsize and does not grow unboundedly.
        maxsize = build_fn.cache_info().maxsize
        assert maxsize is not None and maxsize > 0
        for idx in range(maxsize + 16):
            cfg_i = _make_parser_config(preserve_tokens=frozenset({f"<|p_{idx}|>"}))
            build_fn(cfg_i, tok)
        assert build_fn.cache_info().currsize <= maxsize
    finally:
        build_fn.cache_clear()


def test_streaming_parser_drop_info_cache_propagates_type_error(monkeypatch):
    from vllm.parser.engine import streaming_parser_engine as spe

    import vllm_omni.patch as omni_patch

    def _boom(_config: Any, _tokenizer: Any) -> Any:
        raise TypeError("simulated compile failure")

    monkeypatch.setattr(spe, "_build_drop_info", _boom)
    omni_patch._patch_streaming_parser_drop_info_cache()
    tok = _MutableFakeTokenizer(["<|a|>"], [100])
    with pytest.raises(TypeError, match="simulated compile failure"):
        spe._build_drop_info(_make_parser_config(), tok)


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


def test_import_vllm_omni_defers_streaming_parser_and_patches_on_import():
    """Importing vllm_omni must not eagerly load vllm.parser / openai_harmony, yet still patch on first import."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "import vllm_omni; "
        "assert 'vllm.parser.engine.streaming_parser_engine' not in sys.modules, 'streaming_parser_engine loaded eagerly'; "
        "assert 'openai_harmony' not in sys.modules, 'openai_harmony loaded eagerly'; "
        "from vllm.parser.engine import streaming_parser_engine as spe; "
        "assert getattr(spe._build_drop_info, '_omni_drop_info_cached', False) is True"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
