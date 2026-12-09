# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from tools.vidu_s3.prepack import main

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_prepack_preserves_signed_values_and_native_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Two TP ranks, two experts, and a partial group tile.
    shape = (2, 2, 264, 2 * 64)
    packed = np.random.default_rng(42).integers(0, 256, size=shape, dtype=np.uint8)
    scales = np.full((*shape[:-1], shape[-1] // 8), 18, dtype=np.uint8)
    tensors = {
        "experts.weight": packed,
        "experts.group_scale": scales,
        "unsupported.weight": packed[0, 0],
        "unsupported.group_scale": np.full(scales.shape[-2:], 19, dtype=np.uint8),
    }
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    shard = "weights.safetensors"
    save_file(tensors, checkpoint / shard)
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, shard)}))
    output = tmp_path / "cache"
    monkeypatch.setattr(sys, "argv", ["prepack.py", str(checkpoint), str(output)])
    main()

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["unconverted_weights"] == 1
    assert set(manifest["weights"]) == {"experts.weight"}
    entry = manifest["weights"]["experts.weight"]
    assert entry["vendor_shape"] == [2, 2, 2 * 128, 33]
    assert entry["max_group_scale"] == 18

    native = np.fromfile(output / entry["filename"], dtype="<u4").reshape(entry["vendor_shape"])
    expected = np.zeros_like(native)
    for k in range(expected.shape[-2]):
        block, within_block = divmod(k, 128)
        for lane in range(8):
            byte = packed[..., lane::8, 64 * block + within_block % 64].astype(np.uint32)
            nibble = (byte >> (4 if within_block >= 64 else 0)) & 15
            signed = np.where(nibble < 8, nibble, -(nibble & 7)) & 15
            expected[..., k, :] |= signed << (4 * lane)
    np.testing.assert_array_equal(native, expected)
