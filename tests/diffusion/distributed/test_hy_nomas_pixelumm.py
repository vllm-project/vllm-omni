# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest
import torch.multiprocessing as mp

from tests.diffusion.models.hy_nomas.test_pixelumm_parallel import halo_and_hybrid_worker
from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.full_model]


@pytest.mark.parametrize(
    "world_size",
    [
        pytest.param(2, marks=hardware_marks(res={"cuda": ["H100", "B200"]}, num_cards=2)),
        pytest.param(4, marks=hardware_marks(res={"cuda": ["H100", "B200"]}, num_cards=4)),
    ],
)
def test_halo_and_hybrid_nccl_matches_serial_and_recovers(tmp_path: Path, world_size: int) -> None:
    mp.spawn(
        halo_and_hybrid_worker,
        args=(world_size, (tmp_path / "halo-rendezvous").as_uri(), "nccl"),
        nprocs=world_size,
        join=True,
    )
