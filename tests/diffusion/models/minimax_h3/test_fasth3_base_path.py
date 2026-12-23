# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3
from vllm_omni.diffusion.models.minimax_h3.fasth3_checkpoint import (
    FastH3CheckpointSpec,
    FastH3OmniCheckpointSpec,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _make_base_root(tmp_path):
    base = tmp_path / "MiniMax-H3"
    for partition_name in ("FL2VA", "Ref2VA"):
        partition = base / partition_name
        (partition / "video_vae").mkdir(parents=True)
        (partition / "audio_vae").mkdir()
        (partition / "model_index.json").write_text("{}", encoding="utf-8")
        (partition / "video_vae" / "config.json").write_text("{}", encoding="utf-8")
        (partition / "audio_vae" / "config.json").write_text("{}", encoding="utf-8")
    return base


def test_v2_resolves_local_base_vaes(tmp_path, monkeypatch):
    base = _make_base_root(tmp_path)
    spec = FastH3CheckpointSpec()

    assert spec.resolve_native_vaes(tmp_path / "model", base_root=base) == base / "FL2VA"
    assert spec.resolve_native_vaes(tmp_path / "model", base_root=base / "FL2VA") == base / "FL2VA"

    monkeypatch.setenv("VLLM_OMNI_MINIMAX_H3_BASE_PATH", str(base))
    assert spec.resolve_native_vaes(tmp_path / "model") == base / "FL2VA"

    with pytest.raises(ValueError, match="does not exist"):
        spec.resolve_native_vaes(tmp_path / "model", base_root=tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="FL2VA"):
        spec.resolve_native_vaes(tmp_path / "model", base_root=empty)


def test_base_path_override_from_additional_config():
    assert (
        pipeline_minimax_h3._fasth3_base_root_override(
            SimpleNamespace(additional_config={"minimax_h3_base_path": "/tmp/base"})
        )
        == "/tmp/base"
    )
    assert pipeline_minimax_h3._fasth3_base_root_override(SimpleNamespace(additional_config={})) is None
    with pytest.raises(ValueError, match="nonempty"):
        pipeline_minimax_h3._fasth3_base_root_override(SimpleNamespace(additional_config={"minimax_h3_base_path": " "}))


def test_omni_native_vae_resolution_accepts_a_local_base_root(tmp_path):
    base = _make_base_root(tmp_path)
    spec = FastH3OmniCheckpointSpec()
    assert spec.resolve_native_vaes(tmp_path / "model", base_root=base) == base / "Ref2VA"
