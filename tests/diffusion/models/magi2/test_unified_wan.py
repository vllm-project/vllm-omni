# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch import nn
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.diffusion.weight_management.loader.test_reader import context_for
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from vllm_omni.diffusion.models.lance import wan_vae
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_unified_wan_preserves_stage_rounding_before_fp32(tmp_path, monkeypatch):
    """MAGI-2 loads Wan under the stage dtype, then runs the image encoder in FP32."""
    monkeypatch.setattr(wan_vae, "WanVAE_", lambda **kwargs: nn.Linear(2, 1, bias=False))
    path = str(tmp_path / "Wan2.2_VAE.pth")
    weight = torch.tensor([[1.001, -1.002]], dtype=torch.float32)
    torch.save({"weight": weight}, path)
    with set_default_torch_dtype(torch.bfloat16):
        legacy = wan_vae.LanceWanVAE(path, dtype=torch.float32)
    assert not torch.equal(legacy.model.weight, weight)

    def construct():
        pipeline = nn.Module()
        pipeline.image_vae = wan_vae.LanceWanVAE(path, dtype=torch.float32)
        declare_components(pipeline, [ComponentDecl("image_vae", "vae", "image_vae")])
        return pipeline

    context = context_for(tmp_path)
    context.od_config.dtype = torch.bfloat16
    loader = UnifiedLoader(context)
    monkeypatch.setattr(loader, "_construct", construct)
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        pipeline, catalog = loader.build_structure()
        manifest = loader.preflight(catalog, None).expected_manifest
        storage = Storage(manifest, {"image_vae.model.weight"})
        loader.write(pipeline, storage, Transaction(storage))
        loader.finalize(pipeline, storage)
        torch.testing.assert_close(pipeline.image_vae.model.weight, legacy.model.weight, rtol=0, atol=0)
    finally:
        loader.close()
        clear_process_weight_backend(owner=owner)
