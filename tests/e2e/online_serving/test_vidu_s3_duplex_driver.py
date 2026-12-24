# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Negative controls for the Vidu S3 duplex live checks."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from tests.e2e.online_serving import run_vidu_s3_duplex as driver

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ["avatar", "editing"])
@pytest.mark.parametrize("changed", [False, True])
async def test_condition_receipt_requires_a_pixel_change(tmp_path, monkeypatch, task, changed):
    async def replay(args, output, control=None):
        output.mkdir(parents=True)
        for i in range(5):
            color = 40 * i if changed and control is None and i >= 2 else 0
            Image.new("RGB", (16, 16), (color, 0, 0)).save(output / f"0-{i:04}.jpg")
        return SimpleNamespace(sent=5, records=[{"chunk": 2, "updates": [{"revision": 2}]}])

    monkeypatch.setattr(driver, "replay", replay)
    args = SimpleNamespace(task=task, stream_chunks=6, check_effect=True, output=tmp_path, model="fake")
    if changed:
        await driver.verify(args)
        report = json.loads((tmp_path / task / "results.json").read_text())
        assert report["pixel_mae"]["prompt"] > 0
    else:
        with pytest.raises(AssertionError, match="no prompt effect|unchanged switch head"):
            await driver.verify(args)


@pytest.mark.asyncio
async def test_render_ack_cannot_overtake_its_delta(tmp_path):
    ack = {"type": driver.ACK, "input_index": 1, "units": [{"decision": "speak"}]}
    ws = AsyncMock()
    ws.recv.return_value = json.dumps(ack)
    session = driver.Session(ws, tmp_path)
    await session.send(driver.APPEND, audio="AAAA")
    with pytest.raises(AssertionError, match="before its delta"):
        await session.receive(driver.DELTA)
