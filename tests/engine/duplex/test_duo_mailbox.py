# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Duo block completion and synchronized media through the duplex mailbox."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tests.engine.duplex.test_session_runner import append_audio, close_harness, open_harness, tts_output
from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin
from vllm_omni.protocol.duplex.av import validate_av_extension

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
@pytest.mark.parametrize("clean_first", [True, False])
async def test_duo_mailbox_retires_only_completed_children(clean_first, monkeypatch):
    h = await open_harness(stage_count=3)
    try:
        await h.run(append_audio())
        parent = h.stage0_request_id()
        session = h.session
        session.bind_request(parent)
        duo = DuoDuplexPlugin(None)
        plane = duo.data_plane
        plane.defer_clean = True
        monkeypatch.setattr(h.runner.plugin, "project_intermediate_output", duo.project_intermediate_output)
        h.runner.plugin.data_plane = plane
        owner = SimpleNamespace(
            inflight={},
            busy=True,
            next_publish=0,
            capacity=asyncio.Semaphore(1),
            schedule=SimpleNamespace(mode="free", defer_clean=True, complete=lambda *_: None),
        )
        plane.bind_state(parent, owner)
        baseline = dict(session.request_resources)
        for block in range(3):
            child = f"{parent}-block-{block}"
            assert not owner.capacity.locked()
            await owner.capacity.acquire()
            owner.inflight[block] = child
            session.reserve_stage_request(1, child, fence=session.fence, forked=True)
            plane.bind_state(
                child,
                SimpleNamespace(
                    owner=owner,
                    parent_request_id=parent,
                    next_block=block,
                    session_id=session.session_id,
                    fence=session.epoch,
                    final=False,
                    current_text="hello",
                ),
            )
            start = (block * 4 * 32000 + 23) // 24
            stop = ((block + 1) * 4 * 32000 + 23) // 24
            meta = dict(session_id=session.session_id, fence=session.epoch, block=block)
            clean = tts_output(child)
            clean.multimodal_output = {
                "metadata": dict(meta, phase="clean_committed", clean_committed=True, commit_nfe=1)
            }
            codec = tts_output(child)
            codec.multimodal_output = {
                "metadata": dict(
                    meta,
                    fps=24,
                    sample_rate=32000,
                    frame_start=block * 4,
                    frame_stop=block * 4 + 4,
                    audio_start_sample=start,
                    audio_stop_sample=stop,
                ),
                "rgb": np.zeros((4, 8, 8, 3), dtype=np.uint8),
                "waveform": np.zeros((2, stop - start), dtype=np.float32),
            }
            events = await h.deliver_and_settle(clean if clean_first else codec, stage_id=1 if clean_first else 2)
            assert child in plane.states and owner.capacity.locked()
            events += await h.deliver_and_settle(codec if clean_first else clean, stage_id=2 if clean_first else 1)
            (delta,) = [e for e in events if e.wire_type == "response.output_audio.delta"]
            wire = json.loads(json.dumps(delta.to_realtime()))
            assert wire["channels"] == 2 and wire["sample_rate_hz"] == 32000
            video = wire["video"]
            assert [f["pts"] for f in video["frames"]] == list(range(block * 4, block * 4 + 4))
            assert (video["audio_start_sample"], video["audio_stop_sample"]) == (start, stop)
            assert video["video_time_base"] == [1, 24]
            assert video["audio_time_base"] == [1, 32000]
            with pytest.raises(ValueError, match="Audio bounds"):
                validate_av_extension(dict(video, audio_stop_sample=stop + 1), 2, 32000)
            assert session.request_resources == baseline
            assert set(plane.states) == set(plane.requests) == {parent}
            assert h.port.cleanups.count(([child], False)) == 1
            assert session.active_request_id == parent
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_audio_only_delta_omits_av_fields():
    h = await open_harness()
    try:
        await h.run(append_audio())
        events = await h.deliver_and_settle(tts_output(h.stage0_request_id()))
        (delta,) = [e for e in events if e.wire_type == "response.output_audio.delta"]
        wire = delta.to_realtime()
        assert "video" not in wire and "channels" not in wire
        assert wire["delta"] == "wav-24000"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_completed_ids_cannot_retire_parent_or_other_fence(monkeypatch):
    h = await open_harness()
    try:
        await h.run(append_audio())
        session = h.session
        parent = h.stage0_request_id()
        session.bind_request(parent)
        session.reserve_stage_request(1, "child", fence=session.fence, forked=True)
        baseline = dict(session.request_resources)

        def project(result, *, context):
            yield {"completed_request_ids": [parent, "child", "foreign"], "text": ""}

        monkeypatch.setattr(h.runner.plugin.data_plane, "project", project)
        await h.runner.model._send_model_output_events(
            {}, output_fence=replace(session.fence, turn_id=session.turn_id + 1)
        )
        assert session.request_resources == baseline
        assert not h.port.cleanups
    finally:
        await close_harness(h)
