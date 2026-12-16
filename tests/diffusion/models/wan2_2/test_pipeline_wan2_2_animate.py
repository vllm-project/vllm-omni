# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import numpy as np
import PIL.Image
import pytest
import torch

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_animate import (
    Wan22AnimatePipeline,
    create_wan_animate2_transformer_from_config,
)
from vllm_omni.diffusion.offloader.block_discovery import get_blocks_from_dit
from vllm_omni.diffusion.registry import (
    _DIFFUSION_MODELS,
    _DIFFUSION_POST_PROCESS_FUNCS,
    _DIFFUSION_PRE_PROCESS_FUNCS,
    _NO_CACHE_ACCELERATION,
)
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _tiny_config() -> dict:
    return {
        "patch_size": [1, 2, 2],
        "text_len": 8,
        "in_dim": 36,
        "dim": 48,
        "ffn_dim": 96,
        "freq_dim": 16,
        "text_dim": 32,
        "out_dim": 16,
        "num_heads": 2,
        "num_layers": 2,
        "use_img_emb": False,
        "refer_offset_t": 1,
        "refer_offset_h": 0,
        "refer_offset_w": -1,
        "refer_stride": 1,
        "log_scale": -1.3,
    }


class _FakeVAE:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.config = SimpleNamespace(
            z_dim=16,
            latents_mean=[0.0] * 16,
            latents_std=[1.0] * 16,
            scale_factor_temporal=4,
            scale_factor_spatial=8,
        )

    def encode(self, x: torch.Tensor):
        b, _, t, h, w = x.shape
        lat_t = (t - 1) // 4 + 1
        lat = torch.zeros(b, 16, lat_t, h // 8, w // 8, dtype=x.dtype, device=x.device)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: lat))

    def decode(self, z: torch.Tensor, return_dict: bool = False):
        b, _, lat_t, lat_h, lat_w = z.shape
        out = torch.zeros(b, 3, (lat_t - 1) * 4 + 1, lat_h * 8, lat_w * 8, dtype=z.dtype, device=z.device)
        return (out,)


class _FakeScheduler:
    def __init__(self) -> None:
        self.timesteps = torch.tensor([900.0, 500.0])

    def set_timesteps(self, num_inference_steps: int = 2, device=None) -> None:
        n = num_inference_steps
        self.timesteps = torch.linspace(900.0, 100.0, n, device=device)

    def step(self, noise_pred: torch.Tensor, _t: torch.Tensor, sample: torch.Tensor, return_dict: bool = False):
        return (sample - 0.01 * noise_pred,)


def _make_fake_pipeline() -> Wan22AnimatePipeline:
    pipe = object.__new__(Wan22AnimatePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.dtype = torch.float32
    pipe.transformer = create_wan_animate2_transformer_from_config(_tiny_config()).eval()
    pipe.transformer.slg_layer_idx = 1
    pipe.vae = _FakeVAE()
    pipe.scheduler = _FakeScheduler()
    pipe.image_encoder = None
    pipe.image_processor = None
    pipe._flow_shift = 5.0
    pipe.cache_post_rope_k = True
    pipe.reuse_workspace = True
    pipe.encode_prompt = lambda prompt, **_kw: torch.ones(1, 8, 32) * (2.0 if prompt else 0.5)  # type: ignore[method-assign]
    return pipe


def test_wan_animate2_registered_and_layerwise_discoverable() -> None:
    assert _DIFFUSION_MODELS["WanAnimate2Pipeline"] == (
        "wan2_2",
        "pipeline_wan2_2_animate",
        "Wan22AnimatePipeline",
    )
    assert _DIFFUSION_PRE_PROCESS_FUNCS["WanAnimate2Pipeline"] == "get_wan22_animate_pre_process_func"
    assert _DIFFUSION_POST_PROCESS_FUNCS["WanAnimate2Pipeline"] == "get_wan22_animate_post_process_func"
    assert "WanAnimate2Pipeline" in _NO_CACHE_ACCELERATION
    metadata = get_diffusion_model_metadata("WanAnimate2Pipeline")
    assert metadata.final_output_type == "video"
    assert metadata.supports_multimodal_inputs is True

    model = create_wan_animate2_transformer_from_config(_tiny_config())
    attr_names, blocks = get_blocks_from_dit(model)
    assert attr_names == ["blocks"]
    assert len(blocks) == 2


def test_pipeline_forward_distill_cfg_and_finally_cleanup() -> None:
    torch.manual_seed(0)
    pipe = _make_fake_pipeline()
    ref_img = PIL.Image.new("RGB", (32, 32), color=(128, 64, 32))
    drv_vid = [PIL.Image.new("RGB", (32, 32), color=(i * 20, 40, 80)) for i in range(5)]

    req_distill = OmniDiffusionRequest(
        request_id="req-distill",
        prompt={"prompt": "dancing character", "multi_modal_data": {"image": ref_img, "video": drv_vid}},
        sampling_params=OmniDiffusionSamplingParams(
            height=32, width=32, num_frames=5, num_inference_steps=2, guidance_scale=1.0, seed=42
        ),
    )
    out_d = pipe.forward(req_distill)
    assert isinstance(out_d, DiffusionOutput)
    assert out_d.output.shape == (1, 3, 5, 32, 32)

    req_cfg = OmniDiffusionRequest(
        request_id="req-cfg",
        prompt={
            "prompt": "dancing character",
            "negative_prompt": "blurry",
            "multi_modal_data": {"image": ref_img, "video": drv_vid},
        },
        sampling_params=OmniDiffusionSamplingParams(
            height=32, width=32, num_frames=5, num_inference_steps=2, guidance_scale=5.0, seed=42
        ),
    )
    out_c = pipe.forward(req_cfg)
    assert isinstance(out_c, DiffusionOutput)
    assert out_c.output.shape == (1, 3, 5, 32, 32)

    lat = torch.randn(1, 16, 3, 4, 4)
    y_cond = torch.randn(1, 20, 3, 4, 4)
    x_ref = torch.randn(1, 36, 2, 4, 4)
    ctx = torch.randn(1, 8, 32)
    ts = torch.tensor([900.0, 500.0])

    def _fail(*_args):
        raise RuntimeError("injected")

    with pytest.raises(RuntimeError, match="injected"):
        pipe.denoise_latents(lat, y_cond, x_ref, ctx, ts, origin_len=4, origin_area=(32, 32), step_fn=_fail)


def test_pipeline_forward_request_batch_and_dummy_run() -> None:
    torch.manual_seed(0)
    pipe = _make_fake_pipeline()
    ref_img = PIL.Image.new("RGB", (32, 32), color=(128, 64, 32))
    drv_vid = [PIL.Image.new("RGB", (32, 32), color=(i * 20, 40, 80)) for i in range(5)]

    req1 = OmniDiffusionRequest(
        request_id="req-batch-1",
        prompt={"prompt": "dancing", "multi_modal_data": {"image": ref_img, "video": drv_vid}},
        sampling_params=OmniDiffusionSamplingParams(
            height=32, width=32, num_frames=5, num_inference_steps=2, guidance_scale=1.0, seed=1
        ),
    )
    req2 = OmniDiffusionRequest(
        request_id="req-batch-2",
        prompt={"prompt": "waving", "multi_modal_data": {"image": ref_img, "video": drv_vid}},
        sampling_params=OmniDiffusionSamplingParams(
            height=32, width=32, num_frames=5, num_inference_steps=2, guidance_scale=1.0, seed=2
        ),
    )
    outs = pipe.forward(DiffusionRequestBatch([req1, req2]))
    assert isinstance(outs, list)
    assert len(outs) == 2
    assert all(isinstance(o, DiffusionOutput) and o.output.shape == (1, 3, 5, 32, 32) for o in outs)

    dummy_req = OmniDiffusionRequest(
        request_id=DUMMY_DIFFUSION_REQUEST_ID,
        prompt="dummy",
        sampling_params=OmniDiffusionSamplingParams(
            height=32, width=32, num_frames=1, num_inference_steps=1, guidance_scale=1.0, seed=0
        ),
    )
    dummy_outs = pipe.forward(DiffusionRequestBatch([dummy_req]))
    assert isinstance(dummy_outs, list)
    assert len(dummy_outs) == 1
    assert dummy_outs[0].output.shape == (1, 3, 1, 32, 32)


def test_slg_layer_idx_config_and_request_override(monkeypatch: pytest.MonkeyPatch) -> None:
    default_model = create_wan_animate2_transformer_from_config(_tiny_config())
    assert default_model.slg_layer_idx == 9

    disabled_model = create_wan_animate2_transformer_from_config({**_tiny_config(), "slg_layer_idx": None})
    assert disabled_model.slg_layer_idx is None

    custom_model = create_wan_animate2_transformer_from_config({**_tiny_config(), "slg_layer_idx": 0})
    assert custom_model.slg_layer_idx == 0

    torch.manual_seed(0)
    pipe = _make_fake_pipeline()
    monkeypatch.setattr(pipe, "encode_prompt", lambda _prompt, **_kw: torch.ones(1, 8, 32))
    monkeypatch.setattr(pipe.vae, "decode", lambda z, return_dict=False: (z,))
    ref_img = PIL.Image.new("RGB", (32, 32), color=(128, 64, 32))
    drv_vid = [PIL.Image.new("RGB", (32, 32), color=(i * 20, 40, 80)) for i in range(5)]

    def _run(guidance_scale: float, extra_args: dict | None = None) -> torch.Tensor:
        req = OmniDiffusionRequest(
            request_id="req-slg",
            prompt={
                "prompt": "same",
                "negative_prompt": "same",
                "multi_modal_data": {"image": ref_img, "video": drv_vid},
            },
            sampling_params=OmniDiffusionSamplingParams(
                height=32,
                width=32,
                num_frames=5,
                num_inference_steps=2,
                guidance_scale=guidance_scale,
                seed=42,
                extra_args=extra_args or {},
            ),
        )
        out = pipe.forward(req)
        assert isinstance(out, DiffusionOutput)
        assert isinstance(out.output, torch.Tensor)
        return out.output

    out_no_cfg = _run(guidance_scale=1.0)
    out_cfg_slg = _run(guidance_scale=3.0)
    out_cfg_disabled = _run(guidance_scale=3.0, extra_args={"slg_layer_idx": None})

    assert not torch.allclose(out_no_cfg, out_cfg_slg)
    torch.testing.assert_close(out_no_cfg, out_cfg_disabled)
    assert pipe.transformer.slg_layer_idx == 1


def test_pipeline_load_weights_delegates_to_transformer() -> None:
    pipe = _make_fake_pipeline()
    weight = torch.full_like(pipe.transformer.patch_embedding.weight, 0.25)
    loaded = pipe.load_weights(
        [
            ("transformer.patch_embedding.weight", weight),
            ("unused.weight", torch.ones(1)),
        ]
    )
    assert loaded == {"transformer.patch_embedding.weight"}
    torch.testing.assert_close(pipe.transformer.patch_embedding.weight, weight)

    with pytest.raises(ValueError, match="Unexpected WanAnimate2Transformer3DModel weight"):
        pipe.load_weights([("transformer.nonexistent.weight", torch.ones(1))])

    with pytest.raises(ValueError, match="Shape mismatch"):
        pipe.load_weights([("transformer.patch_embedding.weight", torch.ones(1))])


def test_pipeline_accepts_tensor_and_ndarray_multimodal_inputs() -> None:
    torch.manual_seed(0)
    pipe = _make_fake_pipeline()

    req_tensor = OmniDiffusionRequest(
        request_id="req-tensor-mm",
        prompt={
            "prompt": "dancing",
            "multi_modal_data": {
                "image": torch.zeros(3, 32, 32, dtype=torch.float32),
                "video": torch.zeros(1, 3, 5, 32, 32, dtype=torch.float32),
            },
        },
        sampling_params=OmniDiffusionSamplingParams(
            height=32,
            width=32,
            num_frames=5,
            num_inference_steps=1,
            guidance_scale=1.0,
            seed=42,
            extra_args={"flow_shift": None},
        ),
    )
    out_tensor = pipe.forward(req_tensor)
    assert isinstance(out_tensor, DiffusionOutput)
    assert out_tensor.output.shape == (1, 3, 5, 32, 32)

    req_ndarray = OmniDiffusionRequest(
        request_id="req-ndarray-mm",
        prompt={
            "prompt": "dancing",
            "multi_modal_data": {
                "image": np.zeros((32, 32, 3), dtype=np.uint8),
                "video": np.zeros((5, 32, 32, 3), dtype=np.uint8),
            },
        },
        sampling_params=OmniDiffusionSamplingParams(
            height=32,
            width=32,
            num_frames=5,
            num_inference_steps=1,
            guidance_scale=1.0,
            seed=42,
        ),
    )
    out_ndarray = pipe.forward(req_ndarray)
    assert isinstance(out_ndarray, DiffusionOutput)
    assert out_ndarray.output.shape == (1, 3, 5, 32, 32)
