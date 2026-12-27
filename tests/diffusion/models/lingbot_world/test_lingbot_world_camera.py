# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

_MODULE_PATH = Path(__file__).parents[4] / "vllm_omni/diffusion/models/lingbot_world/camera.py"
_SPEC = importlib.util.spec_from_file_location("_lingbot_world_camera_under_test", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_CAMERA_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _CAMERA_MODULE
_SPEC.loader.exec_module(_CAMERA_MODULE)

if TYPE_CHECKING:
    from vllm_omni.diffusion.models.lingbot_world.camera import CameraTrajectory
else:
    CameraTrajectory = _CAMERA_MODULE.CameraTrajectory
build_plucker_embedding = _CAMERA_MODULE.build_plucker_embedding
interpolate_camera_trajectory = _CAMERA_MODULE.interpolate_camera_trajectory
load_camera_trajectory = _CAMERA_MODULE.load_camera_trajectory
prepare_camera_geometry = _CAMERA_MODULE.prepare_camera_geometry
render_plucker_embedding = _CAMERA_MODULE.render_plucker_embedding
resolve_trusted_action_directory = _CAMERA_MODULE.resolve_trusted_action_directory

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _identity_poses(num_frames: int) -> np.ndarray:
    return np.repeat(np.eye(4, dtype=np.float64)[None], num_frames, axis=0)


def _write_trajectory(
    directory: Path,
    poses: np.ndarray,
    intrinsics: np.ndarray,
) -> None:
    np.save(directory / "poses.npy", poses)
    np.save(directory / "intrinsics.npy", intrinsics)


def _trusted(directory: Path):
    return resolve_trusted_action_directory(".", directory)


def _trajectory(
    poses: torch.Tensor,
    intrinsics: torch.Tensor | None = None,
) -> CameraTrajectory:
    if intrinsics is None:
        intrinsics = torch.tensor([[832.0 / 3.0, 160.0, 416.0, 240.0]]).repeat(poses.shape[0], 1)
    return CameraTrajectory(poses=poses, intrinsics=intrinsics)


@pytest.mark.parametrize("present_file", [None, "poses.npy"])
def test_load_camera_trajectory_rejects_missing_files(tmp_path: Path, present_file: str | None) -> None:
    if present_file == "poses.npy":
        np.save(tmp_path / present_file, _identity_poses(1))

    missing_file = "poses.npy" if present_file is None else "intrinsics.npy"
    with pytest.raises(FileNotFoundError, match=missing_file):
        load_camera_trajectory(_trusted(tmp_path))


@pytest.mark.parametrize(
    ("poses", "intrinsics", "message"),
    [
        (np.zeros((2, 3, 4)), np.zeros((2, 4)), "poses.npy"),
        (_identity_poses(2), np.zeros((2, 3)), "intrinsics.npy"),
        (_identity_poses(0), np.zeros((0, 4)), "1 and 4096 source frames"),
        (_identity_poses(2), np.zeros((1, 4)), "same number of frames"),
    ],
)
def test_load_camera_trajectory_rejects_invalid_shapes(
    tmp_path: Path,
    poses: np.ndarray,
    intrinsics: np.ndarray,
    message: str,
) -> None:
    _write_trajectory(tmp_path, poses, intrinsics)

    with pytest.raises(ValueError, match=message):
        load_camera_trajectory(_trusted(tmp_path))


@pytest.mark.parametrize("array_name", ["poses", "intrinsics"])
def test_load_camera_trajectory_rejects_non_finite_values(tmp_path: Path, array_name: str) -> None:
    poses = _identity_poses(1)
    intrinsics = np.ones((1, 4), dtype=np.float64)
    if array_name == "poses":
        poses[0, 0, 0] = np.nan
    else:
        intrinsics[0, 0] = np.inf
    _write_trajectory(tmp_path, poses, intrinsics)

    with pytest.raises(ValueError, match="finite"):
        load_camera_trajectory(_trusted(tmp_path))


def test_load_camera_trajectory_preserves_raw_c2w_poses(tmp_path: Path) -> None:
    first_c2w = np.array(
        [
            [0.0, -1.0, 0.0, 2.0],
            [1.0, 0.0, 0.0, 3.0],
            [0.0, 0.0, 1.0, 4.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    second_c2w = np.array(
        [
            [0.0, 0.0, 1.0, 5.0],
            [0.0, 1.0, 0.0, 4.0],
            [-1.0, 0.0, 0.0, 6.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    poses = np.stack((first_c2w, second_c2w))
    intrinsics = np.array([[100.0, 110.0, 120.0, 130.0]] * 2)
    _write_trajectory(tmp_path, poses, intrinsics)

    trajectory = load_camera_trajectory(_trusted(tmp_path))

    assert trajectory.poses.dtype == torch.float32
    assert trajectory.intrinsics.dtype == torch.float32
    torch.testing.assert_close(trajectory.poses, torch.from_numpy(poses).float())
    torch.testing.assert_close(trajectory.intrinsics, torch.from_numpy(intrinsics).float())


def test_load_camera_trajectory_rejects_object_dtype_before_materializing(tmp_path: Path) -> None:
    poses = _identity_poses(1).astype(object)
    intrinsics = np.ones((1, 4), dtype=np.float32)
    _write_trajectory(tmp_path, poses, intrinsics)

    with pytest.raises(ValueError, match="poses.npy.*real numeric"):
        load_camera_trajectory(_trusted(tmp_path))


@pytest.mark.parametrize("num_frames", [129, 269, 4096])
def test_load_camera_trajectory_preserves_all_bounded_source_frames(tmp_path: Path, num_frames: int) -> None:
    poses = _identity_poses(num_frames)
    poses[:, 0, 3] = np.arange(num_frames)
    intrinsics = np.arange(num_frames * 4, dtype=np.float32).reshape(num_frames, 4)
    _write_trajectory(tmp_path, poses, intrinsics)

    trajectory = load_camera_trajectory(_trusted(tmp_path))

    assert trajectory.poses.shape == (num_frames, 4, 4)
    assert trajectory.intrinsics.shape == (num_frames, 4)
    assert trajectory.poses.dtype == trajectory.intrinsics.dtype == torch.float32
    np.testing.assert_array_equal(trajectory.poses.numpy(), poses.astype(np.float32))
    np.testing.assert_array_equal(trajectory.intrinsics.numpy(), intrinsics)


def test_load_camera_trajectory_rejects_unbounded_source_frame_count(tmp_path: Path) -> None:
    _write_trajectory(
        tmp_path,
        _identity_poses(4097),
        np.ones((4097, 4), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="poses.npy.*bounded camera-array limit|4096 source frames"):
        load_camera_trajectory(_trusted(tmp_path))


def test_load_camera_trajectory_rejects_truncated_payload_before_loading(tmp_path: Path) -> None:
    _write_trajectory(tmp_path, _identity_poses(1), np.ones((1, 4), dtype=np.float32))
    poses_path = tmp_path / "poses.npy"
    poses_path.write_bytes(poses_path.read_bytes()[:-1])

    with pytest.raises(ValueError, match="poses.npy byte size"):
        load_camera_trajectory(_trusted(tmp_path))


def test_load_camera_trajectory_rejects_oversized_npy_header(tmp_path: Path) -> None:
    header_size = 20_000
    (tmp_path / "poses.npy").write_bytes(
        np.lib.format.magic(2, 0) + header_size.to_bytes(4, "little") + b" " * (header_size - 1) + b"\n"
    )
    np.save(tmp_path / "intrinsics.npy", np.ones((1, 4), dtype=np.float32))

    with pytest.raises(ValueError, match="poses.npy.*oversized NPY header"):
        load_camera_trajectory(_trusted(tmp_path))


def test_load_camera_trajectory_rejects_symlink_swap_after_resolution(tmp_path: Path) -> None:
    trusted_root = tmp_path / "trusted"
    action_directory = trusted_root / "action"
    outside = tmp_path / "outside"
    action_directory.mkdir(parents=True)
    outside.mkdir()
    _write_trajectory(action_directory, _identity_poses(1), np.ones((1, 4), dtype=np.float32))
    _write_trajectory(outside, _identity_poses(1), np.ones((1, 4), dtype=np.float32))
    resolved = resolve_trusted_action_directory("action", trusted_root)
    action_directory.rename(trusted_root / "original-action")
    action_directory.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="securely open.*action directory"):
        load_camera_trajectory(resolved)


def test_load_camera_trajectory_rejects_symlinked_camera_file(tmp_path: Path) -> None:
    trusted_root = tmp_path / "trusted"
    action_directory = trusted_root / "action"
    outside = tmp_path / "outside"
    action_directory.mkdir(parents=True)
    outside.mkdir()
    _write_trajectory(action_directory, _identity_poses(1), np.ones((1, 4), dtype=np.float32))
    np.save(outside / "poses.npy", _identity_poses(1))
    resolved = resolve_trusted_action_directory("action", trusted_root)
    (action_directory / "poses.npy").unlink()
    (action_directory / "poses.npy").symlink_to(outside / "poses.npy")

    with pytest.raises(ValueError, match="poses.npy.*opened securely"):
        load_camera_trajectory(resolved)


@pytest.mark.skipif(not hasattr(__import__("os"), "mkfifo"), reason="requires POSIX FIFO support")
def test_load_camera_trajectory_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    import os

    os.mkfifo(tmp_path / "poses.npy")
    np.save(tmp_path / "intrinsics.npy", np.ones((1, 4), dtype=np.float32))
    script = """
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("_lingbot_camera_fifo_test", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
action = module.resolve_trusted_action_directory(".", sys.argv[2])
try:
    module.load_camera_trajectory(action)
except ValueError as error:
    print(error)
else:
    raise AssertionError("FIFO camera input was accepted")
"""

    completed = subprocess.run(
        [sys.executable, "-c", script, str(_MODULE_PATH), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "poses.npy must be a regular NPY file" in completed.stdout


def test_load_camera_trajectory_decodes_the_validated_file_snapshot(tmp_path: Path, monkeypatch) -> None:
    original_poses = _identity_poses(1)
    replacement_poses = original_poses.copy()
    replacement_poses[0, 0, 3] = 123.0
    _write_trajectory(tmp_path, original_poses, np.ones((1, 4), dtype=np.float32))
    poses_path = tmp_path / "poses.npy"
    original_load = _CAMERA_MODULE.np.load
    mutation_count = 0

    def mutate_source_then_decode(source, *args, **kwargs):
        nonlocal mutation_count
        if mutation_count == 0:
            mutation_count += 1
            np.save(poses_path, replacement_poses)
        return original_load(source, *args, **kwargs)

    monkeypatch.setattr(_CAMERA_MODULE.np, "load", mutate_source_then_decode)

    trajectory = load_camera_trajectory(_trusted(tmp_path))

    assert mutation_count == 1
    torch.testing.assert_close(trajectory.poses, torch.from_numpy(original_poses).float())


def test_load_camera_trajectory_ignores_non_camera_event_files(tmp_path: Path) -> None:
    poses = _identity_poses(1)
    intrinsics = np.ones((1, 4), dtype=np.float32)
    _write_trajectory(tmp_path, poses, intrinsics)
    np.save(tmp_path / "wasd_events.npy", np.array([{"key": "w"}], dtype=object))

    trajectory = load_camera_trajectory(_trusted(tmp_path))

    torch.testing.assert_close(trajectory.poses, torch.from_numpy(poses).float())


def test_interpolate_camera_trajectory_uses_linear_and_spherical_interpolation() -> None:
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[1, :3, :3] = torch.tensor(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    poses[1, :3, 3] = torch.tensor([2.0, 4.0, 6.0])
    intrinsics = torch.tensor([[10.0, 20.0, 30.0, 40.0], [20.0, 40.0, 60.0, 80.0]])
    trajectory = CameraTrajectory(poses=poses, intrinsics=intrinsics)

    result = interpolate_camera_trajectory(trajectory, 3)

    torch.testing.assert_close(result.poses[0], poses[0])
    torch.testing.assert_close(result.poses[-1], poses[-1])
    torch.testing.assert_close(result.poses[1, :3, 3], torch.tensor([1.0, 2.0, 3.0]))
    expected_mid_rotation = torch.tensor(
        [
            [math.sqrt(0.5), -math.sqrt(0.5), 0.0],
            [math.sqrt(0.5), math.sqrt(0.5), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    torch.testing.assert_close(result.poses[1, :3, :3], expected_mid_rotation)
    torch.testing.assert_close(result.intrinsics[1], torch.tensor([15.0, 30.0, 45.0, 60.0]))


def test_build_plucker_embedding_has_forward_center_ray() -> None:
    trajectory = _trajectory(torch.eye(4).unsqueeze(0))

    result = build_plucker_embedding(
        trajectory,
        height=3,
        width=3,
        target_height=3,
        target_width=3,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    torch.testing.assert_close(result[0, :3, 1, 1], torch.zeros(3))
    torch.testing.assert_close(result[0, 3:, 1, 1], torch.tensor([0.0, 0.0, 1.0]))


def test_build_plucker_embedding_scales_reference_intrinsics() -> None:
    trajectory = _trajectory(
        torch.eye(4).unsqueeze(0),
        torch.tensor([[416.0, 240.0, 416.0, 240.0]]),
    )

    result = build_plucker_embedding(
        trajectory,
        height=4,
        width=8,
        target_height=4,
        target_width=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    expected_corner_direction = torch.tensor([-0.875, -0.75, 1.0])
    expected_corner_direction /= torch.linalg.vector_norm(expected_corner_direction)
    torch.testing.assert_close(result[0, 3:, 0, 0], expected_corner_direction)


def test_build_plucker_embedding_samples_target_pixel_centers() -> None:
    trajectory = _trajectory(
        torch.eye(4).unsqueeze(0),
        torch.tensor([[416.0, 240.0, 416.0, 240.0]]),
    )

    result = build_plucker_embedding(
        trajectory,
        height=6,
        width=10,
        target_height=2,
        target_width=5,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    # Target centers map through the source scale: (0.5 * 2, 0.5 * 3).
    expected_direction = torch.tensor([-0.8, -0.5, 1.0])
    expected_direction /= torch.linalg.vector_norm(expected_direction)
    torch.testing.assert_close(result[0, 3:, 0, 0], expected_direction)


def test_build_plucker_embedding_uses_framewise_deltas_for_rotations_and_translations() -> None:
    poses = torch.eye(4).repeat(3, 1, 1)
    poses[0, :3, 3] = torch.tensor([5.0, 7.0, 11.0])
    poses[1, :3, :3] = torch.tensor(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    poses[1, :3, 3] = torch.tensor([5.0, 9.0, 11.0])
    poses[2, :3, :3] = torch.tensor(
        [
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    poses[2, :3, 3] = torch.tensor([3.0, 9.0, 11.0])
    trajectory = _trajectory(
        poses,
        torch.tensor([[416.0, 480.0, 208.0, 240.0]]).repeat(3, 1),
    )

    result = build_plucker_embedding(
        trajectory,
        height=1,
        width=2,
        target_height=1,
        target_width=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    expected_direction = torch.tensor([0.0, 1.0, 1.0]) / math.sqrt(2.0)
    torch.testing.assert_close(result[0, :3, 0, 1], torch.zeros(3))
    torch.testing.assert_close(result[1, :3, 0, 1], torch.tensor([0.0, 1.0, 0.0]))
    torch.testing.assert_close(result[2, :3, 0, 1], torch.tensor([0.0, 1.0, 0.0]))
    torch.testing.assert_close(result[1, 3:, 0, 1], expected_direction)
    torch.testing.assert_close(result[2, 3:, 0, 1], expected_direction)


@pytest.mark.parametrize(
    ("translation_scale", "expected_origins"),
    [
        (None, [[0.0, 0.0, 0.0], [0.3, 0.4, 0.0], [0.6, 0.8, 0.0]]),
        (0.05, [[0.0, 0.0, 0.0], [60.0, 80.0, 0.0], [120.0, 160.0, 0.0]]),
    ],
)
def test_build_plucker_embedding_normalizes_framewise_translation_by_max_norm(
    translation_scale: float | None,
    expected_origins: list[list[float]],
) -> None:
    poses = torch.eye(4).repeat(3, 1, 1)
    poses[:, :3, 3] = torch.tensor(
        [
            [10.0, -2.0, 5.0],
            [13.0, 2.0, 5.0],
            [19.0, 10.0, 5.0],
        ]
    )

    result = build_plucker_embedding(
        _trajectory(poses),
        height=1,
        width=1,
        target_height=1,
        target_width=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        translation_scale=translation_scale,
    )

    torch.testing.assert_close(result[:, :3, 0, 0], torch.tensor(expected_origins))

    from vllm_omni.diffusion.models.lingbot_world.actions import LINGBOT_CONTROLLER_TRANSLATION_UNIT

    if translation_scale != LINGBOT_CONTROLLER_TRANSLATION_UNIT:
        return
    # Fixed controller unit keeps relative speed; max-norm would collapse both to 1.
    slow = torch.eye(4).repeat(2, 1, 1)
    slow[1, 2, 3] = 0.005
    fast = torch.eye(4).repeat(2, 1, 1)
    fast[1, 2, 3] = 0.5
    kwargs = dict(
        height=1,
        width=1,
        target_height=1,
        target_width=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        translation_scale=LINGBOT_CONTROLLER_TRANSLATION_UNIT,
    )
    slow_origin = build_plucker_embedding(_trajectory(slow), **kwargs)[1, :3, 0, 0]
    fast_origin = build_plucker_embedding(_trajectory(fast), **kwargs)[1, :3, 0, 0]
    torch.testing.assert_close(slow_origin, torch.tensor([0.0, 0.0, 0.1]))
    torch.testing.assert_close(fast_origin, torch.tensor([0.0, 0.0, 10.0]))
    wasd = torch.eye(4).repeat(2, 1, 1)
    wasd[1, 2, 3] = LINGBOT_CONTROLLER_TRANSLATION_UNIT
    wasd_origin = build_plucker_embedding(_trajectory(wasd), **kwargs)[1, :3, 0, 0]
    torch.testing.assert_close(wasd_origin, torch.tensor([0.0, 0.0, 1.0]))


@pytest.mark.parametrize("offset", [1000.0, 10000.0])
def test_sliced_prepared_geometry_renders_the_whole_path_embedding_exactly(offset: float) -> None:
    yaw = 0.1 * torch.arange(9)
    poses = torch.eye(4).repeat(9, 1, 1)
    poses[:, 0, 0] = torch.cos(yaw)
    poses[:, 0, 2] = torch.sin(yaw)
    poses[:, 2, 0] = -torch.sin(yaw)
    poses[:, 2, 2] = torch.cos(yaw)
    poses[:, 0, 3] = offset + 0.01 * torch.arange(9)
    poses[:, 2, 3] = offset
    trajectory = _trajectory(poses)
    kwargs = {"height": 8, "width": 12, "target_height": 4, "target_width": 6, "dtype": torch.float32}
    whole = build_plucker_embedding(trajectory, device=torch.device("cpu"), **kwargs)

    geometry = prepare_camera_geometry(
        trajectory,
        height=8,
        width=12,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert geometry.poses.shape == (9, 4, 4) and geometry.intrinsics.shape == (9, 4)
    for start in (0, 3, 6):
        block = render_plucker_embedding(
            CameraTrajectory(
                poses=geometry.poses[start : start + 3],
                intrinsics=geometry.intrinsics[start : start + 3],
            ),
            **kwargs,
        )
        assert block.shape == (3, 6, 4, 6)
        torch.testing.assert_close(block, whole[start : start + 3], rtol=0.0, atol=0.0)


def test_build_plucker_embedding_interpolates_raw_poses_before_framewise_conversion() -> None:
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[0, :3, 3] = torch.tensor([20.0, 4.0, -2.0])
    poses[1, :3, 3] = torch.tensor([26.0, 12.0, -2.0])
    raw = _trajectory(poses)

    interpolated = interpolate_camera_trajectory(raw, 3)
    result = build_plucker_embedding(
        interpolated,
        height=1,
        width=1,
        target_height=1,
        target_width=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    expected_delta = torch.tensor([0.6, 0.8, 0.0])
    torch.testing.assert_close(result[0, :3, 0, 0], torch.zeros(3))
    torch.testing.assert_close(result[1, :3, 0, 0], expected_delta)
    torch.testing.assert_close(result[2, :3, 0, 0], expected_delta)


def test_build_plucker_embedding_uses_half_pixel_centers_and_origin_direction_channel_order() -> None:
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[1, :3, 3] = torch.tensor([2.0, 0.0, 0.0])
    trajectory = _trajectory(
        poses,
        torch.tensor([[832.0, 480.0, 0.0, 0.0]]).repeat(2, 1),
    )

    result = build_plucker_embedding(
        trajectory,
        height=1,
        width=2,
        target_height=1,
        target_width=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    expected_direction = torch.tensor([0.25, 0.5, 1.0])
    expected_direction /= torch.linalg.vector_norm(expected_direction)
    torch.testing.assert_close(result[1, :3, 0, 0], torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(result[1, 3:, 0, 0], expected_direction)


def test_build_plucker_embedding_honors_shape_dtype_and_device() -> None:
    trajectory = _trajectory(torch.eye(4).repeat(2, 1, 1))

    result = build_plucker_embedding(
        trajectory,
        height=12,
        width=20,
        target_height=3,
        target_width=5,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )

    assert result.shape == (2, 6, 3, 5)
    assert result.dtype == torch.float64
    assert result.device == torch.device("cpu")


def test_build_plucker_embedding_is_deterministic() -> None:
    trajectory = _trajectory(torch.eye(4).repeat(2, 1, 1))
    kwargs = {
        "height": 12,
        "width": 20,
        "target_height": 3,
        "target_width": 5,
        "device": torch.device("cpu"),
        "dtype": torch.float32,
    }

    first = build_plucker_embedding(trajectory, **kwargs)
    second = build_plucker_embedding(trajectory, **kwargs)

    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)
