# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pin the third-party snapshot excluded from first-party source rewriting."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_bundled_resource_manifest_covers_exact_snapshot():
    root = Path(str(files("vllm_omni_cosmos3_client._vendor")))
    manifest = json.loads((root / "RESOURCE_MANIFEST.json").read_text())
    assert set(manifest["suites"]) == {"libero_spatial", "libero_object", "libero_goal", "libero_10"}
    actual = {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    assert actual == set(manifest["files"]) | {"RESOURCE_MANIFEST.json", "NOTICE.md"}
    assert (root / "libero/LICENSE").is_file()
    for name, expected in manifest["files"].items():
        data = (root / name).read_bytes()
        assert len(data) == expected["bytes"], name
        assert hashlib.sha256(data).hexdigest() == expected["sha256"], name
    assert sum(item["bytes"] for item in manifest["files"].values()) == manifest["total_bytes"]


def test_render_vendor_configuration_is_bundled():
    data = json.loads(files("vllm_omni_cosmos3_client").joinpath("egl_vendor.json").read_text())
    assert data["file_format_version"] == "1.0.0"
    assert data["ICD"]["library_path"]
