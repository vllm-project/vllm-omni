# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for Depth Anything 3: checkpoint recognition, preprocessing, view selection, cameras and loading.

The encoder's position handling (RoPE, position-embedding resampling), its
per-view / all-view block schedule and its reference-view reordering are
checked against independent computations on random weights. Numerical parity
with the reference implementation needs its code and real weights; see
``recipes/depth-anything/Depth-Anything-3-B300.md``.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from fractions import Fraction

import av
import numpy as np
import PIL.Image
import pytest
import torch

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.depth_anything_3 import da3_model as M
from vllm_omni.diffusion.models.depth_anything_3 import pipeline_depth_anything_3 as P
from vllm_omni.diffusion.models.depth_anything_3.checkpoints import HUB_CHECKPOINTS, resolve_variant
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils.hf_utils import resolve_native_diffusion_model_class
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _checkpoint_dir(path, model_name: str = "da3-small") -> str:
    """Create a local directory laid out like a Hub repository and return its path."""
    path.mkdir(exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model_name": model_name, "config": {}}))
    (path / "model.safetensors").touch()
    return str(path)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory) -> P.DepthAnything3Pipeline:
    """The smallest model with random weights, built the way the server builds it."""
    torch.manual_seed(0)
    model = _checkpoint_dir(tmp_path_factory.mktemp("da3") / "small")
    return P.DepthAnything3Pipeline(od_config=OmniDiffusionConfig(model=model, dtype=torch.float32)).eval()


@pytest.fixture
def encoder(pipeline) -> Iterator[M.DinoVisionTransformer]:
    """The pipeline's encoder with distinct, non-zero camera tokens for the duration of one test.

    Tests may overwrite the position embedding in place; both are restored.
    """
    encoder = pipeline.model.backbone.pretrained
    saved = (encoder.camera_token.detach().clone(), encoder.pos_embed.detach().clone())
    with torch.no_grad():
        encoder.camera_token.copy_(torch.randn(1, 2, encoder.embed_dim, generator=torch.Generator().manual_seed(1)))
    yield encoder
    with torch.no_grad():
        encoder.camera_token.copy_(saved[0])
        encoder.pos_embed.copy_(saved[1])


def _video(frames: int, height: int = 20, width: int = 30) -> np.ndarray:
    """A random uint8 RGB clip [frames, height, width, 3]."""
    return np.random.default_rng(0).integers(0, 255, (frames, height, width, 3), dtype=np.uint8)


def _request(prompt, **extra) -> DiffusionRequestBatch:
    """A one-request batch with ``extra`` as the request's ``extra_args``."""
    single = OmniDiffusionRequest(
        prompt=prompt, request_id="depth", sampling_params=OmniDiffusionSamplingParams(extra_args=extra)
    )
    return DiffusionRequestBatch(requests=[single])


def test_released_checkpoints_are_recognized(tmp_path):
    """Hub ids resolve by name and local copies by ``model_name`` next to the weights.

    The metric, monocular and nested models use other heads and are not served.
    """
    assert len(HUB_CHECKPOINTS) == 6
    assert resolve_variant("depth-anything/DA3-SMALL") == "da3-small"
    assert resolve_variant("depth-anything/da3-large-1.1/") == "da3-large"
    assert resolve_variant("depth-anything/DA3-GIANT") == resolve_variant("depth-anything/DA3-GIANT-1.1") == "da3-giant"
    assert resolve_native_diffusion_model_class("depth-anything/DA3-BASE") == "DepthAnything3Pipeline"
    for repo in ("DA3METRIC-LARGE", "DA3MONO-LARGE", "DA3NESTED-GIANT-LARGE-1.1"):
        assert resolve_variant(f"depth-anything/{repo}") is None
    assert resolve_variant("depth-anything/Video-Depth-Anything-Small") is None

    local = _checkpoint_dir(tmp_path / "base", "da3-base")
    assert resolve_variant(local) == "da3-base"
    assert resolve_native_diffusion_model_class(local) == "DepthAnything3Pipeline"
    assert resolve_variant(_checkpoint_dir(tmp_path / "metric", "da3metric-large")) is None
    (tmp_path / "base" / "model.safetensors").unlink()
    assert resolve_variant(local) is None
    broken = tmp_path / "broken"
    _checkpoint_dir(broken)
    (broken / "config.json").write_text("{not json")
    assert resolve_variant(str(broken)) is None


def test_local_checkpoint_resolves_to_the_pipeline_despite_its_config_json(tmp_path):
    """The root config.json names no pipeline; the config must still end up on this one."""
    od_config = OmniDiffusionConfig(model=_checkpoint_dir(tmp_path / "large", "da3-large"))
    od_config.enrich_config()
    assert od_config.model_class_name == "DepthAnything3Pipeline"


@pytest.mark.parametrize(
    ("height", "width", "input_size", "expected"),
    [
        (576, 1024, 504, ((284, 504), (280, 504))),
        (832, 480, 504, ((504, 291), (504, 294))),
        (1080, 1920, 504, ((284, 504), (280, 504))),
        (480, 640, 504, ((378, 504), (378, 504))),
        (240, 320, 504, ((378, 504), (378, 504))),
        (2160, 3840, 1022, ((575, 1022), (574, 1022))),
        (100, 1000, 504, ((50, 504), (56, 504))),
        (1080, 1920, 14, ((8, 14), (14, 14))),
    ],
)
def test_network_sizes_follow_the_reference_resize(height, width, input_size, expected):
    """Both resize steps equal the reference ``InputProcessor`` (upper_bound_resize) for these geometries.

    They cover shrinking, enlarging, a first step that already is a multiple of
    14, and two steps that round in opposite directions.
    """
    assert P.network_sizes(height, width, input_size) == expected


def test_frames_too_elongated_for_one_patch_are_rejected():
    """A short edge below one patch is a client error, not a failing patch embedding."""
    with pytest.raises(ValueError, match="short edge falls below one 14-pixel patch"):
        P.network_sizes(4, 1000, 504)


def test_preprocess_normalizes_like_the_reference():
    """At the network size preprocessing is exactly ToTensor and ImageNet normalization in FP32.

    Other sizes are resized twice in uint8: here area to shrink, then bicubic
    because one edge grows.
    """
    frame = _video(1, 28, 42)[0]
    tensor = P.preprocess(frame, ((28, 42), (28, 42)))
    mean, std = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
    expected = (frame.astype(np.float32) / np.float32(255) - mean) / std
    assert tensor.dtype == torch.float32 and tensor.shape == (3, 28, 42)
    np.testing.assert_array_equal(tensor.numpy(), expected.transpose(2, 0, 1))
    assert P.preprocess(_video(1, 100, 1000)[0], P.network_sizes(100, 1000, 504)).shape == (3, 56, 504)


def test_output_size_is_bounded_by_max_res_and_never_empty():
    """``max_res`` scales the long edge down; a thin clip keeps at least one pixel on its short edge."""
    assert P.output_size(576, 1024, 1280) == (576, 1024)
    assert P.output_size(1080, 1920, 1280) == (720, 1280)
    assert P.output_size(2160, 3840, -1) == (2160, 3840)
    assert P.output_size(20, 200, 2) == (1, 2)
    assert P.output_size(200, 20, 2) == (2, 1)


def test_options_are_validated():
    """Defaults, accepted values and every rejected option."""
    assert P.parse_options({}) == P.DepthOptions(504, 1280, None, True)
    assert P.parse_options({"latent_cache_key": "job"}) == P.DepthOptions()
    options = P.parse_options({"input_size": 392, "max_res": -1, "frame_stride": 4, "return_confidence": False})
    assert options == P.DepthOptions(392, -1, 4, False)
    for extra, message in (
        ({"input_size": 500}, "multiple of 14"),
        ({"input_size": 1036}, "multiple of 14"),
        ({"input_size": True}, "integer"),
        ({"max_res": 0}, "max_res"),
        ({"frame_stride": 0}, "frame_stride must be at least 1"),
        ({"frame_stride": 2.5}, "integer"),
        ({"return_confidence": "yes"}, "return_confidence must be a boolean"),
    ):
        with pytest.raises(ValueError, match=message):
            P.parse_options(extra)


def test_stride_is_the_smallest_that_fits_the_view_cap():
    """Larger inputs have more patches per view, so fewer views fit; an explicit stride is kept or rejected."""
    assert P.max_views(504) == P.max_views(14) == P.MAX_VIEWS
    assert P.max_views(1008) == P.MAX_VIEWS // 4
    cap = P.MAX_VIEWS
    assert P.select_stride(1, None, cap) == P.select_stride(cap, None, cap) == 1
    assert P.select_stride(cap + 1, None, cap) == 2
    assert P.select_stride(P.MAX_VIDEO_FRAMES, None, cap) == -(-P.MAX_VIDEO_FRAMES // cap)
    assert P.select_stride(124, 4, cap) == 4
    with pytest.raises(ValueError, match=f"at most {cap} views"):
        P.select_stride(4 * cap + 1, 4, cap)
    assert P.select_stride(4 * cap, 4, cap) == 4


def test_reference_view_moves_to_the_front_and_back():
    """The reference view is gathered first, the others keep their order, and argsort undoes it."""
    order = M.reference_first_order(torch.tensor([2, 0, 4]), 5)
    assert order.tolist() == [[2, 0, 1, 3, 4], [0, 1, 2, 3, 4], [4, 0, 1, 2, 3]]
    x = torch.arange(3 * 5 * 2).reshape(3, 5, 2)
    reordered = M.reorder_views(x, order)
    assert reordered[0, :, 0].tolist() == [4, 0, 2, 6, 8]
    torch.testing.assert_close(M.reorder_views(reordered, torch.argsort(order, dim=1)), x)


def test_reference_view_selection_prefers_the_most_average_view():
    """``saddle_balanced``: the view nearest the middle of the range of three class-token statistics.

    The expected views come from a float64 NumPy evaluation of that rule; the
    two batch items pick different views.
    """
    tokens = torch.randn(2, 7, 3, 16, generator=torch.Generator().manual_seed(0)) + 1
    cls_tokens = tokens[:, :, 0].double().numpy()
    expected = []
    for views in cls_tokens:
        norms = np.linalg.norm(views, axis=-1)
        unit = views / norms[:, None]
        similarity = (unit @ unit.T - np.eye(7)).sum(axis=-1) / 6
        score = np.zeros(7)
        for metric in (similarity, norms, unit.var(axis=-1, ddof=1)):
            score += np.abs((metric - metric.min()) / (metric.max() - metric.min()) - 0.5)
        expected.append(int(score.argmin()))
    assert M.select_reference_view(tokens).tolist() == expected
    assert len(set(expected)) == 2


def _complex_pairs(half: torch.Tensor) -> torch.Tensor:
    """View the channel pairs ``(i, i + n/2)`` of a [..., n] tensor as complex numbers [..., n/2]."""
    quarter = half.shape[-1] // 2
    return torch.complex(half[..., :quarter], half[..., quarter:])


def test_rope_rotates_channel_pairs_by_row_and_column_position():
    """Each channel pair turns by ``position / 100 ** (pair / pairs)``: rows in the first half, columns in the second."""
    tokens = torch.randn(1, 2, 5, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    positions = torch.tensor([[[0, 0], [1, 3], [2, 1], [4, 4], [3, 0]]])
    rotated = M.RotaryPositionEmbedding2D()(tokens, positions, 5)
    assert rotated.shape == tokens.shape and rotated.dtype == tokens.dtype
    frequencies = 100.0 ** (-torch.arange(4, dtype=torch.float64) / 4)
    for axis, (before, after) in enumerate(zip(tokens.chunk(2, dim=-1), rotated.chunk(2, dim=-1))):
        angles = positions[0, :, axis, None].double() * frequencies
        expected = _complex_pairs(before) * torch.polar(torch.ones_like(angles), angles)
        torch.testing.assert_close(_complex_pairs(after), expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(rotated[:, :, 0], tokens[:, :, 0])


def test_rope_attention_scores_depend_only_on_relative_position():
    """Shifting query and key by the same offset leaves their dot product unchanged; a different offset does not."""
    rope = M.RotaryPositionEmbedding2D()
    generator = torch.Generator().manual_seed(0)
    query, key = (torch.randn(1, 1, 1, 32, dtype=torch.float64, generator=generator) for _ in range(2))

    def score(query_position: tuple[int, int], key_position: tuple[int, int]) -> float:
        """The dot product of the query at one position with the key at another."""
        rotated_query = rope(query, torch.tensor([[query_position]]), 9)
        rotated_key = rope(key, torch.tensor([[key_position]]), 9)
        return float((rotated_query * rotated_key).sum())

    assert score((1, 2), (3, 1)) == pytest.approx(score((4, 6), (6, 5)), rel=1e-5, abs=1e-5)
    assert score((1, 2), (3, 1)) != pytest.approx(score((1, 2), (3, 2)), rel=1e-3)


def test_rope_positions_are_spatial_inside_a_view_and_constant_across_views():
    """The class token sits at (0, 0); patches are 1-based per view and all (1, 1) in the joint sequence."""
    view, joint = M.DinoVisionTransformer.rope_positions(2, 3, 2, torch.device("cpu"))
    assert view.tolist() == [[[0, 0], [1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [2, 3]]]
    assert joint.tolist() == [[[0, 0], *[[1, 1]] * 6] * 2]


def _cubic_resample(values: np.ndarray, size: int, scale: float) -> np.ndarray:
    """Resample a 1-D signal like PyTorch's bicubic: cubic convolution (a = -0.75), half-pixel centers, clamped edges."""
    a = -0.75
    resampled = np.zeros(size)
    for index in range(size):
        source = (index + 0.5) / scale - 0.5
        base = int(np.floor(source))
        t = source - base
        weights = (
            ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a,
            ((a + 2) * t - (a + 3)) * t * t + 1,
            ((a + 2) * (1 - t) - (a + 3)) * (1 - t) ** 2 + 1,
            ((a * (2 - t) - 5 * a) * (2 - t) + 8 * a) * (2 - t) - 4 * a,
        )
        taps = np.clip(np.arange(base - 1, base + 3), 0, len(values) - 1)
        resampled[index] = np.dot(weights, values[taps])
    return resampled


def test_position_embedding_is_resampled_with_the_reference_scale(encoder):
    """The 37x37 grid is resampled bicubically with DINOv2's scale of ``(target + 0.1) / 37`` per axis.

    Channel 0 of the embedding varies with the row only and channel 1 with the
    column only, so each must equal a 1-D resampling of its profile. The
    trained 518x518 size returns the embedding itself.
    """
    side, dim = 37, encoder.embed_dim
    profiles = np.random.default_rng(0).normal(size=(2, side))
    grid = torch.zeros(side, side, dim)
    grid[:, :, 0] = torch.from_numpy(profiles[0]).float()[:, None]
    grid[:, :, 1] = torch.from_numpy(profiles[1]).float()[None, :]
    class_position = torch.full((1, dim), 7.0)
    with torch.no_grad():
        encoder.pos_embed.copy_(torch.cat((class_position, grid.reshape(-1, dim)))[None])

    rows, cols = 20, 36
    resampled = encoder.interpolate_pos_encoding(torch.zeros(1, 1 + rows * cols, dim), rows * 14, cols * 14)
    assert resampled.shape == (1, 1 + rows * cols, dim)
    torch.testing.assert_close(resampled[0, 0], class_position[0])
    patches = resampled[0, 1:].reshape(rows, cols, dim).detach().numpy()
    expected_rows = _cubic_resample(profiles[0], rows, (rows + 0.1) / side)
    expected_cols = _cubic_resample(profiles[1], cols, (cols + 0.1) / side)
    np.testing.assert_allclose(patches[:, :, 0], np.broadcast_to(expected_rows[:, None], (rows, cols)), atol=1e-5)
    np.testing.assert_allclose(patches[:, :, 1], np.broadcast_to(expected_cols[None, :], (rows, cols)), atol=1e-5)
    assert encoder.interpolate_pos_encoding(torch.zeros(1, 1 + side * side, dim), 518, 518) is encoder.pos_embed


def _record_block_inputs(encoder: M.DinoVisionTransformer, views: torch.Tensor) -> list[tuple]:
    """Run the encoder and return every block's ``(tokens, rope, positions, length)`` call arguments."""
    calls: list[tuple] = []
    hooks = [block.register_forward_pre_hook(lambda module, args: calls.append(args)) for block in encoder.blocks]
    try:
        with torch.inference_mode():
            encoder(views)
    finally:
        for hook in hooks:
            hook.remove()
    return calls


def test_blocks_alternate_between_one_view_and_all_views(encoder):
    """Blocks before ``alt_start`` and even blocks see one view each, without RoPE before ``alt_start``.

    Odd blocks from ``alt_start`` on see the tokens of all views as one
    sequence, with the constant joint positions.
    """
    views, tokens, dim = 3, 1 + 2 * 3, encoder.embed_dim
    calls = _record_block_inputs(encoder, torch.randn(1, views, 3, 28, 42))
    assert len(calls) == 12 and encoder.alt_start == 4
    for index, (x, rope, positions, length) in enumerate(calls):
        joint = index >= 4 and index % 2 == 1
        assert x.shape == ((1, views * tokens, dim) if joint else (views, tokens, dim))
        assert (rope is not None) == (index >= 4)
        assert positions.shape == (1, x.shape[1], 2)
        assert length == (2 if joint else 4)


def test_camera_tokens_replace_the_class_tokens_with_the_reference_view_first(encoder, monkeypatch):
    """At block ``alt_start`` the selected reference view leads and carries the reference camera token."""
    monkeypatch.setattr(M, "select_reference_view", lambda tokens: torch.tensor([2]))
    calls = _record_block_inputs(encoder, torch.randn(1, 4, 3, 28, 42))
    before, at_start = calls[encoder.alt_start - 1][0], calls[encoder.alt_start][0]
    reference_token, other_token = encoder.camera_token[0]
    assert not torch.allclose(before[0, 0], reference_token)
    torch.testing.assert_close(at_start[0, 0], reference_token)
    torch.testing.assert_close(at_start[1:, 0], other_token.expand(3, -1))


def test_outputs_follow_the_input_order_whichever_view_is_the_reference(pipeline, encoder, monkeypatch):
    """Permuting the views permutes the outputs when the same physical view stays the reference.

    Choosing another reference view changes the result, so the reordering is
    live and undone at the outputs.
    """
    views = torch.randn(1, 4, 3, 28, 42, generator=torch.Generator().manual_seed(0))
    permutation = [2, 0, 3, 1]

    def run(x: torch.Tensor, reference: int) -> dict[str, torch.Tensor]:
        """Run the network with ``reference`` as the selected view."""
        monkeypatch.setattr(M, "select_reference_view", lambda tokens: torch.tensor([reference]))
        with torch.inference_mode():
            return pipeline.model(x)

    expected = run(views, 1)
    permuted = run(views[:, permutation], permutation.index(1))
    for name in ("depth", "conf", "extrinsics", "intrinsics"):
        torch.testing.assert_close(permuted[name], expected[name][:, permutation], rtol=1e-3, atol=1e-4)
    assert not torch.allclose(run(views, 0)["extrinsics"], expected["extrinsics"], rtol=1e-3, atol=1e-4)


def test_pose_encoding_decodes_to_world_to_camera_and_pixel_intrinsics():
    """A quarter turn about z with a shift, given as a quaternion of norm 2, inverts to world-to-camera.

    Fields of view (h, w) of (90, 60) degrees give ``fy = (H/2) / tan(45)`` and
    ``fx = (W/2) / tan(30)`` with the principal point at the center.
    """
    half = np.sqrt(0.5)
    pose = torch.tensor([[[1.0, 2.0, 3.0, 0.0, 0.0, 2 * half, 2 * half, np.pi / 2, np.pi / 3]]], dtype=torch.float32)
    camera_to_world = torch.tensor([[0.0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
    torch.testing.assert_close(M.quaternion_to_matrix(pose[0, 0, 3:7]), camera_to_world[:3, :3], rtol=0, atol=1e-6)

    extrinsics, intrinsics = M.pose_encoding_to_cameras(pose, height=100, width=200)
    assert extrinsics.shape == (1, 1, 3, 4) and intrinsics.shape == (1, 1, 3, 3)
    torch.testing.assert_close(extrinsics[0, 0] @ camera_to_world, torch.eye(3, 4), rtol=0, atol=1e-6)
    expected = torch.tensor([[100 / np.tan(np.pi / 6), 0, 100], [0, 50.0, 50], [0, 0, 1]], dtype=torch.float32)
    torch.testing.assert_close(intrinsics[0, 0], expected, rtol=1e-5, atol=0)


def _rigid(rng: np.random.Generator, count: int) -> np.ndarray:
    """Random world-to-camera [count, 3, 4] with proper rotations."""
    rotations, _ = np.linalg.qr(rng.normal(size=(count, 3, 3)))
    rotations *= np.sign(np.linalg.det(rotations))[:, None, None]
    return np.concatenate([rotations, rng.normal(size=(count, 3, 1))], axis=2).astype(np.float32)


def _homogeneous(extrinsics: np.ndarray) -> np.ndarray:
    """Append the ``[0, 0, 0, 1]`` row to [..., 3, 4] matrices."""
    bottom = np.broadcast_to(np.array([0.0, 0, 0, 1]), (*extrinsics.shape[:-2], 1, 4))
    return np.concatenate([extrinsics, bottom], axis=-2)


def _camera_center_distances(extrinsics: np.ndarray) -> np.ndarray:
    """Pairwise distances between the camera centers ``C = -R^T t`` of [N, 3, 4] extrinsics."""
    centers = -np.einsum("nji,nj->ni", extrinsics[:, :, :3], extrinsics[:, :, 3])
    return np.linalg.norm(centers[:, None] - centers[None], axis=-1)


def test_cameras_are_anchored_to_the_first_view_without_rescaling():
    """View 0 becomes the identity by a rigid change of the world frame.

    Mapping into view 0's camera first gives the original cameras back, and
    relative poses and distances between camera centers are unchanged.
    """
    extrinsics = _rigid(np.random.default_rng(0), 6)
    anchored = P.anchor_to_first_view(extrinsics)
    assert anchored.shape == (6, 3, 4) and anchored.dtype == np.float64
    np.testing.assert_array_equal(anchored[0], np.eye(3, 4))
    full, full_anchored = _homogeneous(extrinsics.astype(np.float64)), _homogeneous(anchored)
    np.testing.assert_allclose(full_anchored @ full[0], full, atol=1e-6)
    relative = full[1:] @ np.linalg.inv(full[:-1])
    np.testing.assert_allclose(full_anchored[1:] @ np.linalg.inv(full_anchored[:-1]), relative, atol=1e-6)
    np.testing.assert_allclose(
        _camera_center_distances(anchored), _camera_center_distances(extrinsics.astype(np.float64)), atol=1e-6
    )


def test_weights_load_strictly(pipeline):
    """Tensors of the parts that are not built are skipped by name; anything else unexpected, missing or misshapen fails."""
    state = {name: tensor.clone() for name, tensor in pipeline.state_dict().items()}
    assert all(name.startswith("model.") for name in state)
    unused = {
        "model.cam_enc.token_norm.weight": torch.zeros(1),
        "model.head.scratch.refinenet4_aux.out_conv.weight": torch.zeros(1),
        "model.head.scratch.output_conv1_aux.0.0.weight": torch.zeros(1),
        "model.head.scratch.output_conv2_aux.0.2.weight": torch.zeros(1),
        "model.gs_head.norm.weight": torch.zeros(1),
    }
    assert pipeline.load_weights((state | unused).items()) == set(state)

    with pytest.raises(ValueError, match="Unexpected Depth Anything 3 weight 'model.head.sky.weight'"):
        pipeline.load_weights((state | {"model.head.sky.weight": torch.zeros(1)}).items())
    missing = dict(state)
    del missing["model.cam_dec.fc_fov.0.bias"]
    with pytest.raises(ValueError, match=r"lacks 1 weights, e.g. \['model.cam_dec.fc_fov.0.bias'\]"):
        pipeline.load_weights(missing.items())
    with pytest.raises(AssertionError):
        pipeline.load_weights((state | {"model.head.norm.weight": torch.zeros(3)}).items())
    pipeline.load_weights(state.items())


def test_network_builds_only_the_served_parts():
    """Parameter names are the checkpoint's: the any-view encoder, the depth branch and the camera decoder.

    QK-norm starts with the multi-view part, the coarsest fusion has no skip
    unit, and the giant model swaps the MLP for a SwiGLU of two thirds the width.
    """
    names = set(dict(M.DepthAnything3Net(M.DepthAnything3Config("da3-small")).named_parameters()))
    assert {"backbone.pretrained.camera_token", "backbone.pretrained.blocks.4.attn.q_norm.weight"} <= names
    assert "backbone.pretrained.blocks.3.attn.q_norm.weight" not in names
    assert "head.scratch.refinenet4.resConfUnit1.conv1.weight" not in names
    assert {"head.scratch.output_conv2.2.weight", "cam_dec.fc_qvec.weight"} <= names
    assert not any("_aux" in name or name.startswith(("cam_enc", "gs_head")) for name in names)
    giant = M.DepthAnything3Config("da3-giant")
    assert giant.depth == 40 and giant.out_layers[-1] == 39 and giant.swiglu
    block = M.Block(giant.embed_dim, giant.num_heads, qk_norm=True, swiglu=True)
    assert block.mlp.w12.weight.shape == (8192, 1536) and block.mlp.w3.weight.shape == (1536, 4096)


def test_importing_checkpoints_does_not_load_the_pipeline():
    """The config resolver imports ``.checkpoints`` for every served model."""
    pipeline_module = P.__name__
    code = (
        "import sys\n"
        "import vllm_omni.diffusion.models.depth_anything_3.checkpoints\n"
        f"assert {pipeline_module!r} not in sys.modules\n"
        "from vllm_omni.diffusion.models.depth_anything_3 import DepthAnything3Pipeline\n"
        f"assert DepthAnything3Pipeline.__module__ == {pipeline_module!r}\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("frames", [1, 2, 5])
def test_forward_runs_end_to_end_on_random_weights(pipeline, frames):
    """One and two views skip reference-view selection; five exercise the reordering.

    The principal point is the center of the returned maps, whatever the
    network resolution.
    """
    video = _video(frames)
    output = pipeline(_request({"prompt": "", "multi_modal_data": {"video": video}}, input_size=28, max_res=-1))
    assert output.error is None
    result = output.output["video_depth"]
    assert result["num_frames"] == frames and result["frame_indices"] == list(range(frames))
    assert (result["height"], result["width"]) == (20, 30)
    assert result["metric"] is False and result["inverse"] is False and result["fps"] is None
    for name in ("depth", "conf"):
        assert result[name].shape == (frames, 20, 30) and result[name].dtype == np.float16
        assert np.isfinite(result[name]).all()
    assert (result["depth"] > 0).all() and (result["conf"] >= 1).all()
    cameras = result["cameras"]
    assert cameras["convention"] == "opencv_world_to_camera"
    assert cameras["extrinsics"].shape == (frames, 3, 4) and cameras["intrinsics"].shape == (frames, 3, 3)
    np.testing.assert_array_equal(cameras["extrinsics"][0], np.eye(3, 4))
    rotations = cameras["extrinsics"][:, :, :3]
    identity = np.broadcast_to(np.eye(3), (frames, 3, 3))
    np.testing.assert_allclose(rotations @ rotations.transpose(0, 2, 1), identity, atol=1e-5)
    np.testing.assert_allclose(cameras["intrinsics"][:, :2, 2], np.broadcast_to([15.0, 10.0], (frames, 2)))


def test_confidence_is_returned_unless_the_request_declines_it(pipeline):
    """Offline callers get the confidence by default; a request with ``return_confidence=False`` gets depth only."""
    prompt = {"prompt": "", "multi_modal_data": {"video": _video(2)}}
    declined = pipeline(_request(prompt, input_size=28, max_res=-1, return_confidence=False))
    assert declined.error is None and "conf" not in declined.output["video_depth"]
    default = pipeline(_request(prompt, input_size=28, max_res=-1)).output["video_depth"]
    np.testing.assert_array_equal(declined.output["video_depth"]["depth"], default["depth"])
    assert default["conf"].shape == default["depth"].shape


def test_views_do_not_depend_on_how_many_are_decoded_together(pipeline, monkeypatch):
    """The DPT head decodes eight views at a time, fewer at high resolution; that must not change a view's result.

    The three runs decode 8 + 2 views, one view at a time (as for inputs far
    above the default size) and all ten together.
    """
    features = [torch.randn(1, 10, 2 * 3, 768) for _ in range(4)]
    head = pipeline.model.head
    with torch.inference_mode():
        chunked = head(features, 28, 42)
        monkeypatch.setattr(M, "HEAD_CHUNK_PIXELS", 28 * 42)
        single = head(features, 28, 42)
        monkeypatch.setattr(M, "HEAD_CHUNK_PIXELS", 16 * 28 * 42)
        monkeypatch.setattr(M, "HEAD_CHUNK_SIZE", 16)
        whole = head(features, 28, 42)
    assert whole[0].shape == whole[1].shape == (1, 10, 28, 42)
    for partial in (chunked, single):
        torch.testing.assert_close(partial[0], whole[0], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(partial[1], whole[1], rtol=1e-4, atol=1e-5)


def _fake_outputs(views: torch.Tensor) -> dict[str, torch.Tensor]:
    """Network outputs that identify each view.

    Depth is the view's constant pixel value plus 10, and view ``i`` sits at
    ``x = -(i + 5)`` in the network's world.
    """
    count, _, height, width = views.shape
    values = views[:, 0, 0, 0]
    extrinsics = torch.eye(3, 4).repeat(count, 1, 1)
    extrinsics[:, 0, 3] = torch.arange(count) + 5.0
    intrinsics = torch.tensor([[100.0, 0, width / 2], [0, 80.0, height / 2], [0, 0, 1]]).repeat(count, 1, 1)
    return {
        "depth": values[:, None, None].expand(count, height, width) + 10,
        "conf": torch.ones(count, height, width),
        "extrinsics": extrinsics,
        "intrinsics": intrinsics,
    }


def _constant_frames(count: int, height: int = 40, width: int = 60) -> np.ndarray:
    """A clip whose frame ``i`` is the constant gray level ``2 * i``."""
    return np.stack([np.full((height, width, 3), 2 * index, np.uint8) for index in range(count)])


def _expected_depth(index: int) -> float:
    """The depth ``_fake_outputs`` gives frame ``index`` of ``_constant_frames``."""
    return (2 * index / 255 - 0.485) / 0.229 + 10


def test_stride_selects_views_and_cameras_follow_the_returned_resolution(pipeline, monkeypatch):
    """Maps come back at the ``max_res``-bounded size (60x40 -> 30x20), not at the 28x14 network size.

    Intrinsics scale from network pixels to returned pixels, each axis by its
    own factor, and the first returned view is the origin of the poses.
    """
    monkeypatch.setattr(pipeline, "_infer", _fake_outputs)
    result = pipeline.estimate(_constant_frames(10), input_size=28, max_res=30, frame_stride=3)
    assert result["frame_indices"] == [0, 3, 6, 9] and result["num_frames"] == 4
    assert result["depth"].shape == (4, 20, 30) and (result["height"], result["width"]) == (20, 30)
    np.testing.assert_allclose(result["depth"][:, 0, 0], [_expected_depth(index) for index in (0, 3, 6, 9)], rtol=1e-3)
    np.testing.assert_allclose(
        result["cameras"]["intrinsics"][2], [[100 * 30 / 28, 0, 15], [0, 80 * 20 / 14, 10], [0, 0, 1]]
    )
    np.testing.assert_allclose(result["cameras"]["extrinsics"][:, 0, 3], [0, 1, 2, 3], atol=1e-6)


def test_degenerate_max_res_still_returns_maps(pipeline, monkeypatch):
    """A thin clip under a tiny ``max_res`` is returned one pixel high instead of failing the resize."""
    monkeypatch.setattr(pipeline, "_infer", _fake_outputs)
    video = {"video": _constant_frames(2, 20, 200)}
    output = pipeline(_request({"prompt": "", "multi_modal_data": video}, input_size=140, max_res=2))
    assert output.error is None
    result = output.output["video_depth"]
    assert result["depth"].shape == (2, 1, 2) and (result["height"], result["width"]) == (1, 2)


def test_default_stride_fits_the_clip_under_the_view_cap(pipeline, monkeypatch):
    """Ten frames under a cap of four views are sampled every third frame; an explicit stride of two is rejected."""
    monkeypatch.setattr(pipeline, "_infer", _fake_outputs)
    monkeypatch.setattr(P, "MAX_VIEWS", 4)
    result = pipeline.estimate(_constant_frames(10, 20, 30), input_size=28, max_res=-1)
    assert result["frame_indices"] == [0, 3, 6, 9]
    assert pipeline.estimate(_constant_frames(4, 20, 30), input_size=28, max_res=-1)["frame_indices"] == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="at most 4 views in one request"):
        pipeline.estimate(_constant_frames(10, 20, 30), input_size=28, max_res=-1, frame_stride=2)


def _write_video(path, frames: np.ndarray, fps: int = 24) -> str:
    """Encode ``frames`` with libx264 into the container named by ``path`` and return the path."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=Fraction(fps))
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return str(path)


@pytest.mark.parametrize("suffix", [".mp4", ".mkv"])
def test_video_files_are_sampled_by_stride_and_report_the_sampled_rate(pipeline, monkeypatch, tmp_path, suffix):
    """MP4 reports its frame count; Matroska does not and is counted from its packets.

    Each view is the frame at its index; lossy encoding moves the gray levels
    by a step or two.
    """
    path = _write_video(tmp_path / f"clip{suffix}", _constant_frames(10, 32, 48))
    with av.open(path) as container:
        assert bool(container.streams.video[0].frames) == (suffix == ".mp4")
    monkeypatch.setattr(pipeline, "_infer", _fake_outputs)
    monkeypatch.setattr(P, "MAX_VIEWS", 4)
    result = pipeline.estimate(path, input_size=28, max_res=-1)
    assert result["frame_indices"] == [0, 3, 6, 9] and result["fps"] == pytest.approx(8.0)
    assert result["depth"].shape == (4, 32, 48)
    np.testing.assert_allclose(result["depth"][:, 0, 0], [_expected_depth(index) for index in (0, 3, 6, 9)], atol=0.06)


def test_file_of_a_request_rejected_before_decoding_is_not_left_open(pipeline, monkeypatch, tmp_path):
    """A stride that leaves too many views is rejected from the frame count alone, with the file closed again.

    The open file descriptors are counted with the garbage collector off, so a
    container that only a collection would release fails the test.
    """
    path = _write_video(tmp_path / "clip.mp4", _constant_frames(10, 32, 48))
    monkeypatch.setattr(P, "MAX_VIEWS", 4)
    monkeypatch.setattr(pipeline, "_infer", lambda views: pytest.fail("ran the model on a rejected request"))
    gc.disable()
    try:
        before = len(os.listdir("/proc/self/fd"))
        for _ in range(8):
            with pytest.raises(ValueError, match="at most 4 views in one request"):
                pipeline.estimate(path, input_size=28, max_res=-1, frame_stride=1)
        assert len(os.listdir("/proc/self/fd")) == before
    finally:
        gc.enable()


def test_container_that_under_reports_its_frames_is_rejected_while_decoding(pipeline, monkeypatch):
    """The view cap also holds when a container claims fewer frames than it decodes to."""
    frames = list(_constant_frames(10, 20, 30))
    monkeypatch.setattr(P, "_video_frames", lambda video: (iter(frames), None, 4))
    monkeypatch.setattr(P, "MAX_VIEWS", 4)
    monkeypatch.setattr(pipeline, "_infer", lambda views: pytest.fail("ran the model on too many views"))
    with pytest.raises(ValueError, match="at most 4 views in one request"):
        pipeline.estimate("stream.mkv", input_size=28, max_res=-1)


def test_oversized_output_is_rejected_before_inference(pipeline, monkeypatch):
    """A request whose maps would exceed the output limit never reaches the model."""
    monkeypatch.setattr(P, "MAX_OUTPUT_PIXELS", 3 * 20 * 30)
    monkeypatch.setattr(pipeline, "_infer", lambda views: pytest.fail("ran the model on an oversized clip"))
    with pytest.raises(ValueError, match="Lower max_res or raise frame_stride"):
        pipeline.estimate(_video(4), input_size=28, max_res=-1)


def test_forward_rejects_bad_requests(pipeline):
    """Every unusable request is answered with status 400 and a message, never an exception.

    Array frames must be uint8 RGB: float, grayscale and RGBA arrays are
    rejected, while PIL images of any mode are converted.
    """
    video = {"video": _video(2)}
    for bad, message in (
        (_request({"prompt": ""}), "requires an input video"),
        (_request({"prompt": "", "multi_modal_data": video}, input_size=500), "multiple of 14"),
        (_request({"prompt": "", "multi_modal_data": video}, frame_stride=0), "frame_stride must be at least 1"),
        (_request({"prompt": "", "multi_modal_data": {"video": _video(0)}}), "has no frames"),
        (_request({"prompt": "", "multi_modal_data": {"video": 7}}), "cannot read a video of type int"),
        (
            _request({"prompt": "", "multi_modal_data": {"video": [_video(1)[0], _video(1, 24, 30)[0]]}}),
            "same size",
        ),
        (
            _request({"prompt": "", "multi_modal_data": {"video": _video(2).astype(np.float32) / 255}}),
            "must be uint8 RGB arrays [H, W, 3] or PIL images, got float32 [20, 30, 3]",
        ),
        (
            _request({"prompt": "", "multi_modal_data": {"video": [np.zeros((20, 30), np.uint8)]}}),
            "got uint8 [20, 30]",
        ),
        (
            _request({"prompt": "", "multi_modal_data": {"video": np.zeros((2, 20, 30, 4), np.uint8)}}),
            "got uint8 [20, 30, 4]",
        ),
        (_request({"prompt": "", "multi_modal_data": {"video": ["frame.png"]}}), "got str"),
    ):
        output = pipeline(bad)
        assert output.error_status_code == 400 and message in output.error, output.error
    images = [PIL.Image.fromarray(frame).convert("RGBA") for frame in _video(2)]
    accepted = pipeline(_request({"prompt": "", "multi_modal_data": {"video": images}}, input_size=28))
    assert accepted.error is None and accepted.output["video_depth"]["num_frames"] == 2
