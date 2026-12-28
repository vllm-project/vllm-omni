# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from examples.offline_inference.duo import load_check
from vllm_omni.diffusion.models.duo.pipeline import _resolve_weights_subfolder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("subfolder", [None, "transformer", "backbone"])
@pytest.mark.parametrize("failure", [None, "adapter", "engine"])
def test_shared_snapshot_config(tmp_path, monkeypatch, failure, subfolder):
    shared = tmp_path / "blob"
    original = b'{"model_type":"minimax_h3_dit"}'
    shared.write_bytes(original)
    root = tmp_path / "first"
    backbone = root / "realization/backbone"
    other = tmp_path / "second"
    for snapshot in (backbone, other):
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").symlink_to(shared)
    files = ("model-00001.safetensors", "model.safetensors.index.json")
    weights = backbone / (subfolder or ".")
    weights.mkdir(exist_ok=True)
    for name in files:
        (weights / name).touch()
    if subfolder is None:
        # The root must win even when a second valid layout exists.
        (backbone / "transformer").mkdir()
        (backbone / "transformer" / files[1]).touch()
    adapter = tmp_path / "adapter.safetensors"
    if failure != "adapter":
        adapter.touch()
    monkeypatch.setattr(sys, "argv", ["load_check", "--model", str(root), "--adapter", str(adapter)])
    staged = []
    engine = MagicMock()

    def construct(model, **kwargs):
        path = Path(model)
        staged.append(path)
        assert json.loads((path / "config.json").read_bytes()) == {"architectures": ["DuoPipeline"]}
        assert _resolve_weights_subfolder(path) == subfolder
        for name in files:
            assert (path / (subfolder or ".") / name).samefile(weights / name)
        if failure == "engine":
            raise RuntimeError("engine failed")
        return engine

    monkeypatch.setitem(sys.modules, "vllm_omni.entrypoints.omni", SimpleNamespace(Omni=construct))
    if failure == "adapter":
        with pytest.raises(SystemExit, match="adapter not found"):
            load_check.main()
        assert not staged
    elif failure == "engine":
        with pytest.raises(RuntimeError, match="engine failed"):
            load_check.main()
    else:
        assert load_check.main() == 0
        engine.close.assert_called_once()
    for snapshot in (backbone, other):
        assert (snapshot / "config.json").read_bytes() == original
    assert not (backbone / "config.json.orig").exists()
    assert all(not path.exists() for path in staged)
