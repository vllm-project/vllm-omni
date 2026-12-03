# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep the server-VAD fallback available in the CUDA CI image."""

from pathlib import Path

import pytest
import tomllib

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "docker" / "Dockerfile.ci"
PYPROJECT = REPO_ROOT / "pyproject.toml"


def test_cuda_ci_image_installs_and_exercises_server_vad() -> None:
    """The duplex benchmark preflight must not fail before model startup."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    assert "silero-vad" in project["optional-dependencies"]["server-vad"]

    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    install_block = next(block for block in dockerfile.split("RUN ") if '-e ".[dev,server-vad]"' in block)
    assert '"silero-vad==6.2.3"' in install_block

    import_at = dockerfile.index("from silero_vad import load_silero_vad")
    load_at = dockerfile.index("load_silero_vad(onnx=False)", import_at)
    infer_at = dockerfile.index(
        "silero_vad_model(torch.zeros(512, dtype=torch.float32), 16_000)",
        load_at,
    )
    assert infer_at < dockerfile.index("FROM deps")
