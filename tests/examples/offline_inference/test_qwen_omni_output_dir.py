# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from importlib import import_module

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("model", ["qwen2_5_omni", "qwen3_omni"])
def test_output_dir_takes_precedence(monkeypatch, mocker, tmp_path, model):
    example = import_module(f"examples.offline_inference.{model}.end2end")
    output_dir = tmp_path / "preferred"
    legacy_dir = tmp_path / "legacy"
    monkeypatch.setattr(
        sys,
        "argv",
        ["end2end.py", "--query-type", "text", "--output-dir", str(output_dir), "--output-wav", str(legacy_dir)],
    )

    engine = mocker.Mock(num_stages=3)
    engine.generate.return_value = [
        mocker.Mock(
            final_output_type="text",
            request_id="request",
            prompt="Prompt",
            outputs=[mocker.Mock(text="Generated text")],
        )
    ]
    create_engine = mocker.patch.object(example, "Omni", return_value=engine)

    example.main(example.parse_args())

    assert "Generated text" in (output_dir / "request.txt").read_text(encoding="utf-8")
    assert not legacy_dir.exists()
    assert "output_dir" not in create_engine.call_args.kwargs
