# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest

from vllm_omni.diffusion.models.sam3.pipeline_sam3 import _raise_if_native_sam31_checkpoint

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_native_sam31_snapshot_points_to_the_converter(tmp_path):
    (tmp_path / "sam3.1_multiplex.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="convert_sam31_checkpoint"):
        _raise_if_native_sam31_checkpoint(str(tmp_path), None)


def test_converted_directory_passes(tmp_path):
    (tmp_path / "sam3.1_multiplex.pt").write_bytes(b"")
    (tmp_path / "sam3.1_multiplex.safetensors").write_bytes(b"")
    _raise_if_native_sam31_checkpoint(str(tmp_path), None)
