# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import contextlib

import pytest

from tests.helpers.mock import patch_hf_snapshot_download
from vllm_omni.diffusion.model_loader import hub_prefetch

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_prefetch_subfolders_propagates_revision(monkeypatch, tmp_path):
    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)

    patch_hf_snapshot_download(monkeypatch, fake_snapshot_download, hf_home=tmp_path)
    monkeypatch.setattr(hub_prefetch, "_repo_prefetch_lock", lambda _model: contextlib.nullcontext())

    hub_prefetch.prefetch_subfolders(
        "org/model",
        ["transformer"],
        revision="pinned-revision",
    )

    assert calls == [
        {
            "repo_id": "org/model",
            "revision": "pinned-revision",
            "allow_patterns": ["transformer/*", "transformer/**", "*.json", "*.txt"],
        }
    ]


def test_prefetch_subfolders_preserves_configured_cache_and_exclusions(monkeypatch, tmp_path):
    calls = []
    patch_hf_snapshot_download(monkeypatch, lambda **kwargs: calls.append(kwargs), hf_home=tmp_path)
    monkeypatch.setattr(hub_prefetch, "_repo_prefetch_lock", lambda _model: contextlib.nullcontext())
    hub_prefetch.prefetch_subfolders(
        "org/model", ["encoder"], revision="pinned", cache_dir="selected-cache", ignore_patterns=["*.unused"]
    )
    assert calls[0]["cache_dir"] == "selected-cache"
    assert calls[0]["ignore_patterns"] == ["*.unused"]
    assert calls[0]["revision"] == "pinned"


def test_from_pretrained_retry_preserves_revision(monkeypatch):
    factory_calls = []
    prefetch_calls = []

    def fake_factory(model, **kwargs):
        factory_calls.append((model, kwargs))
        if len(factory_calls) == 1:
            raise OSError("partial cache")
        return "loaded"

    def fake_prefetch(model, subfolders, **kwargs):
        prefetch_calls.append((model, tuple(subfolders), kwargs))

    monkeypatch.setattr(hub_prefetch, "prefetch_subfolders", fake_prefetch)
    monkeypatch.setattr(hub_prefetch.time, "sleep", lambda _seconds: None)

    result = hub_prefetch.from_pretrained_with_prefetch(
        fake_factory,
        "org/model",
        subfolder="transformer",
        prefetch_list=["transformer", "vae"],
        revision="pinned-revision",
        max_attempts=2,
    )

    assert result == "loaded"
    assert len(factory_calls) == 2
    assert all(call[1]["revision"] == "pinned-revision" for call in factory_calls)
    assert prefetch_calls == [
        (
            "org/model",
            ("transformer", "vae"),
            {"local_files_only": False, "revision": "pinned-revision"},
        )
    ]


def test_from_pretrained_disables_hub_kernels_for_transformers_models(tmp_path):
    from transformers import AutoTokenizer, PreTrainedModel, UMT5Config, UMT5EncoderModel
    from transformers.models.auto.auto_factory import _BaseAutoModelClass

    cfg = UMT5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2, dense_act_fn="gelu_new")
    UMT5EncoderModel(cfg).save_pretrained(tmp_path / "text_encoder")

    loaded = hub_prefetch.from_pretrained_with_prefetch(
        UMT5EncoderModel.from_pretrained,
        str(tmp_path),
        subfolder="text_encoder",
        prefetch_list=["text_encoder"],
        local_files_only=True,
    )
    assert loaded.use_kernels is False

    seen: list[tuple[str, dict]] = []

    class _FakePreTrained(PreTrainedModel):
        @classmethod
        def from_pretrained(cls, model, **kwargs):
            seen.append(("pretrained", kwargs))
            return "ok"

    class _FakeAuto(_BaseAutoModelClass):
        @classmethod
        def from_pretrained(cls, model, **kwargs):
            seen.append(("auto", kwargs))
            return "ok"

    class _FakeTokenizer(AutoTokenizer):
        @classmethod
        def from_pretrained(cls, model, **kwargs):
            seen.append(("tokenizer", kwargs))
            return "ok"

    hub_prefetch.from_pretrained_with_prefetch(
        _FakePreTrained.from_pretrained, "org/model", subfolder="text_encoder", prefetch_list=[], local_files_only=True
    )
    hub_prefetch.from_pretrained_with_prefetch(
        _FakePreTrained.from_pretrained,
        "org/model",
        subfolder="text_encoder",
        prefetch_list=[],
        local_files_only=True,
        use_kernels=True,
    )
    hub_prefetch.from_pretrained_with_prefetch(
        _FakeAuto.from_pretrained, "org/model", subfolder="text_encoder", prefetch_list=[], local_files_only=True
    )
    hub_prefetch.from_pretrained_with_prefetch(
        _FakeTokenizer.from_pretrained, "org/model", subfolder="tokenizer", prefetch_list=[], local_files_only=True
    )

    assert seen[0][1]["use_kernels"] is False
    assert seen[1][1]["use_kernels"] is True
    assert seen[2][1]["use_kernels"] is False
    assert "use_kernels" not in seen[3][1]
