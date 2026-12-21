# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One real 1024-pixel tile: the native transformer against the reference transformer on the published weights.

Needs ``KANDINSKY_IMAGE_SR_MODEL_DIR`` and ``KANDINSKY_IMAGE_SR_POSTER``; skipped without them. The reference runs
its transformer under BF16 CUDA autocast exactly as ``KandinskyImageSRPipeline._infer_tiles`` does; ours runs in BF16
without autocast through the TORCH_SDPA backend. Both velocities go through the reference VAE decoder.
"""

import json
import os
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors import safe_open
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.diffusion.models.kandinsky_image_sr_omni.fixtures import sdpa_diffusion_config
from tests.e2e.accuracy.kandinsky_image_sr.cases import poster_crop, psnr
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.kandinsky_image_sr.kandinsky_image_sr_transformer import (
    KandinskyImageSRTransformer3DModel,
)
from vllm_omni.diffusion.models.kandinsky_image_sr.request_params import baked_timestep_index

pytestmark = [pytest.mark.local_model, pytest.mark.diffusion]

TIMESTEPS = (0.05, 0.244, 0.38)


def _rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    return float((candidate.double() - reference.double()).norm() / reference.double().norm())


def _reference_velocity(ref, lq: torch.Tensor, t: float) -> torch.Tensor:
    _, _, height, width = lq.shape
    device = lq.device
    index = ref.transformer._timestep_indices(torch.tensor([t * 1000.0], device=device))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = ref.transformer(
            hidden_states=lq.permute(0, 2, 3, 1).unsqueeze(1).to(torch.bfloat16),
            encoder_hidden_states=None,
            timestep=torch.full((1,), t * 1000.0, device=device, dtype=torch.float32),
            pooled_projections=None,
            visual_rope_pos=(
                torch.arange(1, device=device),
                torch.arange(height // 2, device=device),
                torch.arange(width // 2, device=device),
            ),
            text_rope_pos=None,
            scale_factor=(1.0, 1.0, 1.0),
            return_dict=False,
            baked_timestep_indices=index,
        )
    if isinstance(prediction, tuple):
        prediction = prediction[0]
    return prediction.squeeze(1).permute(0, 3, 1, 2).float()


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_tile_matches_reference(dist_env):
    model_dir = os.environ.get("KANDINSKY_IMAGE_SR_MODEL_DIR", "")
    poster = os.environ.get("KANDINSKY_IMAGE_SR_POSTER", "")
    if not model_dir or not poster:
        pytest.skip("KANDINSKY_IMAGE_SR_MODEL_DIR and KANDINSKY_IMAGE_SR_POSTER are required")
    reference_module = pytest.importorskip("kandinsky_image_sr")
    from kandinsky_image_sr.image_processor import image_to_tensor

    root = Path(model_dir)
    device = torch.device("cuda")
    ref = reference_module.KandinskyImageSRPipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16).to(device)
    config = json.loads((root / "transformer" / "config.json").read_text())
    with set_default_torch_dtype(torch.bfloat16), device, sdpa_diffusion_config():
        ours = KandinskyImageSRTransformer3DModel.from_config(config).eval()
    with safe_open(root / "transformer" / "diffusion_pytorch_model.safetensors", framework="pt", device="cuda") as f:
        loaded = AutoWeightsLoader(ours).load_weights((name, f.get_tensor(name)) for name in f.keys())
    assert set(loaded) == set(ours.state_dict())

    with Image.open(poster) as opened:
        pixels = image_to_tensor(poster_crop(opened.convert("RGB"), (1024, 1024)))
    failures = []
    with torch.inference_mode():
        lq = ref._encode(pixels, device)
        for t in TIMESTEPS:
            index = torch.tensor([baked_timestep_index(t, ours.baked_timesteps)], device=device)
            v_ours = ours(lq.permute(0, 2, 3, 1).to(torch.bfloat16), index).permute(0, 3, 1, 2).float()
            v_ref = _reference_velocity(ref, lq, t)
            rel_l2 = _rel_l2(v_ours, v_ref)
            decoded_psnr = psnr(ref._decode(lq - t * v_ours), ref._decode(lq - t * v_ref))
            print(f"t={t}: rel_l2(v)={rel_l2:.3e} decoded PSNR={decoded_psnr:.2f} dB", flush=True)
            if not (rel_l2 < 1e-2 and decoded_psnr >= 50.0):
                failures.append((t, rel_l2, decoded_psnr))
    assert not failures, f"tile parity below rel_l2 < 1e-2 and PSNR >= 50 dB: {failures}"
