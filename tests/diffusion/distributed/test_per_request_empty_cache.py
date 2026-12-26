# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The per-request empty_cache is skipped only on multi-rank XPU (oneCCL IPC pinning)."""

import pytest
import torch.distributed as dist

from vllm_omni.diffusion.distributed import utils

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Platform:
    def __init__(self, xpu: bool):
        self.xpu = xpu
        self.emptied = 0

    def is_xpu(self) -> bool:
        return self.xpu

    def empty_cache(self) -> None:
        self.emptied += 1


@pytest.mark.parametrize(
    ("xpu", "initialized", "world_size", "skipped"),
    [
        (True, True, 2, True),
        (True, True, 8, True),
        (True, True, 1, False),
        (True, False, 2, False),
        (False, True, 2, False),
        (False, False, 1, False),
    ],
)
def test_empty_cache_skipped_only_on_multi_rank_xpu(monkeypatch, xpu, initialized, world_size, skipped):
    platform = _Platform(xpu)
    monkeypatch.setattr(utils, "current_omni_platform", platform)
    monkeypatch.setattr(dist, "is_initialized", lambda: initialized)
    monkeypatch.setattr(dist, "get_world_size", lambda *args, **kwargs: world_size)

    assert utils.skip_per_request_empty_cache() is skipped
    utils.empty_cache_between_requests()
    assert platform.emptied == (0 if skipped else 1)
