# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts and fixed-output regression tests for the PiperX policy.

Reference poses from Dexmal dexinf 5fe8c90, geometry/python-reference.json (Apache-2.0).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from vllm_omni.diffusion.models.dm1_flash.backbone import Backbone, rotary
from vllm_omni.diffusion.models.dm1_flash.expert import Expert
from vllm_omni.diffusion.models.dm1_flash.model import DM1Flash, sample_noise
from vllm_omni.diffusion.models.dm1_flash.processor import CAMERAS, Processor, restore_tcp, task_body, tcp_anchor
from vllm_omni.diffusion.models.dm1_flash.vision import Vision, _image_patches
from vllm_omni.diffusion.models.dm1_flash.weights import Weights

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

JOINT = [0, 0.82, -1.25, 0.17, 0.3, -0.15, 0.023, 0.1, 0.92, -1.3, 0.14, 0.23, -0.1, 0.037]
TCP = [
    0.29117691659765477,
    -0.05237798336329855,
    0.5927928699188069,
    -0.09534314418405361,
    -0.32134118582160587,
    -0.32203700222286374,
    0.023,
    0.3297429208078354,
    -0.00752494898464192,
    0.5929890133211646,
    -0.04522788381935381,
    -0.3160212413398804,
    -0.1448090544691518,
    0.037,
]


@pytest.mark.parametrize("space,measured", [("joint", JOINT), ("tcp", TCP)])
def test_dexinf_piperx_fixture(space, measured):
    anchor = tcp_anchor(measured, space)
    np.testing.assert_allclose(anchor.ravel(), TCP, atol=1e-12, rtol=0)
    raw = np.zeros((50, 64), dtype=np.float32)
    progress = np.arange(1, 51)[:, None] / 50
    raw[:, 7:14] = progress * [0.003, -0.0033, 0.0051, 0.009, -0.003, 0.01, 0.08]
    raw[:, 21:28] = progress * [-0.008, 0.003, 0.0032, -0.012, -0.008, 0.0033, -0.075]
    result = restore_tcp(raw, anchor, np.tile(np.array([[-1], [1]], dtype=np.float32), (1, 64)))
    expected = [
        [
            0.291179257,
            -0.052443497,
            0.592911455,
            -0.095207695,
            -0.321417874,
            -0.321807157,
            0.023112,
            0.329581819,
            -0.007439781,
            0.592998433,
            -0.045487631,
            -0.316162097,
            -0.144778662,
            0.036895,
        ],
        [
            0.291212022,
            -0.053360686,
            0.594571651,
            -0.093311433,
            -0.322490997,
            -0.318589140,
            0.02468,
            0.327326397,
            -0.006247432,
            0.593130308,
            -0.049124261,
            -0.318133715,
            -0.144352917,
            0.035425,
        ],
        [
            0.291293936,
            -0.055653659,
            0.598722141,
            -0.088570948,
            -0.325169607,
            -0.310542633,
            0.0286,
            0.321687841,
            -0.003266560,
            0.593459996,
            -0.058217195,
            -0.323059837,
            -0.143286508,
            0.03175,
        ],
    ]
    np.testing.assert_allclose(result[[0, 14, 49]], expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize("space", ["joint", "tcp"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gripper_opening_bounds(space, dtype):
    state = np.zeros(14, dtype=dtype)
    state[6] = 0.07
    np.testing.assert_array_equal(tcp_anchor(state, space)[:, 6], [0.07, 0.0])

    state[6] = np.nextafter(state[6], dtype(1))
    with pytest.raises(ValueError, match="opening"):
        tcp_anchor(state, space)


def test_grippers_and_hidden_axes():
    x = np.zeros((50, 64), np.float32)
    x[:, 13], x[:, 27], x[:, 63] = 2, -3, 42
    anchor = tcp_anchor(TCP, "tcp")
    bounds = np.tile(np.array([[-0.1], [0.2]], np.float32), (1, 64))
    out = restore_tcp(x, anchor, bounds)
    np.testing.assert_allclose(out[:, 6], 0.037, atol=1e-7)
    np.testing.assert_allclose(out[:, 13], 0.030, atol=1e-7)
    x[0, 63] = np.nan
    with pytest.raises(ValueError, match="finite"):
        restore_tcp(x, anchor, bounds)


@pytest.mark.parametrize("bad", ["", "Task: ...", "None", "nan", "move <|image_pad|>", "<reference_image_object>"])
def test_bad_prompt(bad):
    with pytest.raises(ValueError):
        task_body(bad)


def test_task_and_noise():
    assert task_body(" TaSK: task: pick  up\tbox?！ ") == "pick up box"
    state = torch.random.get_rng_state()
    n = sample_noise(42)
    assert torch.equal(n, sample_noise(42)) and not torch.equal(n, sample_noise(43))
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("value", [[0] * 13, [0] * 13 + [np.inf], [0] * 13 + [0.8]])
def test_bad_state(value):
    with pytest.raises(ValueError):
        tcp_anchor(value, "joint")


@pytest.mark.parametrize(
    "options", [{"enable_cot": True}, {"enable_cot": 1}, {"mode": "cot"}, {"enable_thinking": True}, {"thinking": True}]
)
def test_unsupported_mode(options):
    with pytest.raises(ValueError, match="Non-Thinking"):
        Processor.__new__(Processor).prepare(options)


def test_no_silent_fallback():
    p = Processor.__new__(Processor)
    invalid: tuple[dict[str, object], ...] = (
        {"robot": "other"},
        {"control": "joint"},
        {"images": {}},
        {"history": []},
        {"images": dict.fromkeys(CAMERAS, np.zeros((480, 640, 3), np.float32))},
    )
    for bad in invalid:
        with pytest.raises(ValueError):
            p.prepare(bad)


def test_image_patches_respect_ascend_copy_rank_limit():
    from torch.utils._python_dispatch import TorchDispatchMode

    class CheckCopyRank(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.clone.default, torch.ops.aten.copy_.default):
                assert args[0].ndim <= 8
            return func(*args, **(kwargs or {}))

    with CheckCopyRank():
        _image_patches(torch.zeros(3, 8, 12, 3, dtype=torch.uint8), patch_size=2)


def test_image_patches_preserve_view_and_merge_order():
    images = torch.arange(3 * 8 * 12 * 3).reshape(3, 8, 12, 3).to(torch.uint8)
    patches = _image_patches(images, patch_size=2)
    frames = (images.float() - 127.5) / 127.5
    expected = torch.stack(
        [
            view[y : y + 2, x : x + 2].permute(2, 0, 1)
            for view in frames
            for top in range(0, 8, 4)
            for left in range(0, 12, 4)
            for y in (top, top + 2)
            for x in (left, left + 2)
        ]
    )
    assert patches.shape == (72, 3, 2, 2, 2)
    assert torch.equal(patches[:, :, 0], expected)
    assert torch.equal(patches[:, :, 1], expected)


class Tiny(Weights):
    def __init__(self):
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.rng = torch.Generator().manual_seed(7)

    def checked_tensor(self, name, shape):
        weight = torch.randn(tuple(shape), generator=self.rng, dtype=torch.float32) * 0.07
        if name.endswith(("norm1.weight", "norm2.weight", "merger.norm.weight", "linear_attn.norm.weight")):
            weight += 1.0
        return weight


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_flow_and_request_isolation(dtype):
    cfg = dict(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        partial_rotary_factor=0.5,
        rope_parameters={"rope_theta": 10000.0},
        vocab_size=24,
        linear_key_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
        num_hidden_layers=1,
    )
    w = Tiny()
    w.dtype = dtype
    vision = Vision(
        w,
        dict(
            hidden_size=16,
            depth=1,
            patch_size=4,
            num_position_embeddings=16,
            num_heads=2,
            intermediate_size=32,
            out_hidden_size=32,
        ),
        height=16,
        width=16,
    )
    backbone = Backbone(w, cfg)
    final = dict(backbone.layers[-1].named_parameters())
    assert set(final) == {"norm1", "mixer.k_norm", "mixer.qkv"}
    assert final["mixer.qkv"].shape == (32, 32)
    expert = Expert(w, cfg)
    obs = torch.randint(256, (3, 16, 16, 3), dtype=torch.uint8, generator=w.rng)
    ids = torch.arange(16)
    noise = sample_noise(41)

    def evaluate(frames):
        kv = backbone(ids, ids[1:13], ids.repeat(3, 1), vision(frames))
        assert len(kv) == 1 and kv[0][0].shape == (1, 2, 16, 8)
        before = kv[0][0].clone()
        result = expert(noise, kv, rotary(torch.arange(50) + len(ids), backbone.inv))
        assert torch.equal(kv[0][0], before)
        assert result[..., expert.invalid].count_nonzero().item() == 0
        return result

    first = evaluate(obs)
    assert torch.isfinite(first).all()
    assert not torch.equal(first, evaluate(255 - obs))
    assert torch.equal(first, evaluate(obs))


def test_weight_errors():
    class Checkpoint:
        def keys(self):
            return ["test"]

        def get_tensor(self, name):
            return torch.zeros(3)

    w = Weights(Checkpoint(), torch.device("cpu"), torch.float32)
    with pytest.raises(ValueError, match="Unexpected"):
        w.finish()
    with pytest.raises(ValueError, match="Missing"):
        w.take("missing", (1,))
    with pytest.raises(ValueError, match="expected F32"):
        w.take("test", (1, 3))


@pytest.mark.skipif("DM1_CHECKPOINT" not in os.environ, reason="requires DM1-Flash and the PiperX sample")
def test_checkpoint():
    from PIL import Image

    directory = Path(os.environ["DM1_CHECKPOINT"])
    p = Processor(directory)
    ex = directory / "examples/piperx"
    obs = {
        "images": {k: np.array(Image.open(ex / (k.split("_")[0] + ".png"))) for k in CAMERAS},
        "state": json.loads((ex / "states.json").read_text()),
        "prompt": "pick up the blue block",
    }
    prompt, frames, anchor = p.prepare(obs)
    assert len(prompt[0]) == 957 and prompt[-1] == 117
    assert prompt[1][::300].tolist() == [40, 348, 656]
    model = DM1Flash.from_checkpoint(directory, torch.device("cpu"))
    raw = model(prompt, frames, sample_noise(42))
    assert torch.isfinite(raw).all()
    assert restore_tcp(raw.numpy(), anchor, p.limits).shape == (50, 14)
