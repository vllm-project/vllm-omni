# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Cover the device-free CLI and FIA validation of the H3 VAE benchmark."""

import importlib.util
from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _helper():
    path = Path(__file__).resolve().parents[4] / "benchmarks/diffusion/minimax_h3_vae_decode_cli.py"
    spec = importlib.util.spec_from_file_location("minimax_h3_vae_decode_cli_test_target", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _base_args():
    return ["--arm", "test", "--model", "model", "--inputs", "inputs", "--output-dir", "output"]


def test_cli_requires_at_least_one_formal_sample():
    helper = _helper()
    with pytest.raises(SystemExit):
        helper.parse_args([*_base_args(), "--formals", "0"])
    with pytest.raises(SystemExit):
        helper.parse_args([*_base_args(), "--formals", "-1"])
    with pytest.raises(SystemExit):
        helper.parse_args([*_base_args(), "--warmups", "-1"])
    args, options = helper.parse_args([*_base_args(), "--formals", "1"])
    assert args.formals == 1
    assert options == {}


def test_local_rank_selects_device_and_global_rank_is_retained():
    helper = _helper()
    rank, local_rank, world = helper.resolve_ranks({"RANK": "8", "LOCAL_RANK": "0", "WORLD_SIZE": "16"})
    assert (rank, local_rank, world) == (8, 0, 16)
    assert torch.device("npu", local_rank).index == 0
    rank, local_rank, world = helper.resolve_ranks({"RANK": "3", "WORLD_SIZE": "8"})
    assert (rank, local_rank, world) == (3, 3, 8)


@pytest.mark.parametrize(
    ("expected", "before", "after", "allowed", "error"),
    [
        (False, None, None, 0, None),
        (True, None, None, 0, "did not expose"),
        (True, (0, 0), (0, 612), 0, "no FIA calls"),
        (True, (612, 0), (612, 0), 0, "no FIA calls"),
        (True, (0, 0), (612, 0), 0, None),
        (True, (0, 0), (612, 2), 1, "exceeded"),
        (True, (0, 0), (612, 1), 1, None),
        (False, (0, 0), (0, 612), 0, None),
    ],
)
def test_fia_round_validation(expected, before, after, allowed, error):
    helper = _helper()
    result = helper.fia_round_error(expected, before, after, allowed)
    if error is None:
        assert result is None
    else:
        assert error in result
