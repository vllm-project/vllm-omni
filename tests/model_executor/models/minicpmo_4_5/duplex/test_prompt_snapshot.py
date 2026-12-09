# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.duplex_prompt_snapshot import (
    pack_duplex_prompt_ids,
    unpack_duplex_prompt_ids,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_packed_prompt_ids_round_trip_and_wire_order():
    token_ids = [0, 1, 151643, 151643, -1]
    snapshot = pack_duplex_prompt_ids(token_ids)
    assert isinstance(snapshot, bytes)
    assert snapshot[:8] == bytes.fromhex("0000000001000000")
    token_ids.clear()
    assert unpack_duplex_prompt_ids(snapshot) == [0, 1, 151643, 151643, -1]


def test_legacy_prompt_ids_and_out_of_range_tokens():
    legacy = [1, 2**31]
    assert unpack_duplex_prompt_ids(legacy) is legacy
    assert pack_duplex_prompt_ids(legacy) == legacy


def test_incomplete_snapshot_is_rejected():
    with pytest.raises(ValueError, match="Invalid MiniCPM-o duplex prompt token snapshot"):
        unpack_duplex_prompt_ids(b"\x01")
