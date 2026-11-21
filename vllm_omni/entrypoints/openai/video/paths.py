# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Storage keys shared by the video generation path and the job store."""

LIDAR_STORAGE_SUFFIX = ".lidar.safetensors"


def lidar_storage_key(video_id: str) -> str:
    """Storage key of the LiDAR sidecar written for a joint drive job."""
    return f"{video_id}{LIDAR_STORAGE_SUFFIX}"


def is_lidar_storage_key(key: str) -> bool:
    return key.endswith(LIDAR_STORAGE_SUFFIX)


def parent_storage_key(key: str) -> str:
    """Map a LiDAR sidecar key back to the job key that owns its record."""
    if is_lidar_storage_key(key):
        return key[: -len(LIDAR_STORAGE_SUFFIX)]
    return key
