# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in strict HF comparison with a native Thinker and a 16 kHz mono PCM16 WAV.

Put the official LLaDA3.0-Live/hf directory on PYTHONPATH and set
LLADA_LIVE_MODEL to the thinker/ directory and LLADA_LIVE_WAV to a recording.
"""

import asyncio
import multiprocessing
import os
import wave
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from transformers import AutoConfig, AutoTokenizer

from tests.helpers.mark import hardware_test
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.model_executor.models.llada3_live.audio import SAMPLES
from vllm_omni.model_executor.models.llada3_live.session import ThinkerSession
from vllm_omni.model_executor.models.llada3_live.stream import stream_thinker

pytestmark = [pytest.mark.slow, pytest.mark.omni]


def _reference(path, frames):
    from llada_live_thinker import LLaDA3LiveForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = LLaDA3LiveForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype="auto", device_map={"": 0}
    ).eval()
    with model.new_duplex_session(tokenizer, mode="ar", capacity=4096) as hf:
        return [hf.step(frame) for frame in frames]


@pytest.mark.skipif(
    not (os.getenv("LLADA_LIVE_MODEL") and os.getenv("LLADA_LIVE_WAV")), reason="needs local audio and weights"
)
@pytest.mark.asyncio
@hardware_test(res={"cuda": "H100"}, num_cards=1)
async def test_llada3_live_greedy():
    from vllm_omni import AsyncOmni

    path = os.environ["LLADA_LIVE_MODEL"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    with wave.open(os.environ["LLADA_LIVE_WAV"], "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        pcm = np.frombuffer(wav.readframes(64 * SAMPLES), dtype="<i2").astype(np.float32) / 32768
    assert len(pcm) >= 10 * SAMPLES
    frames = pcm[: len(pcm) // SAMPLES * SAMPLES].reshape(-1, SAMPLES)
    session = ThinkerSession(config, tokenizer, capacity=4096)
    # Exit the reference process before the engine reserves GPU memory.
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        expected = pool.submit(_reference, path, frames).result(timeout=600)

    async def chunks():
        for frame in frames:
            yield frame, ""

    engine = AsyncOmni(model=path, deploy_config=get_deploy_config_path("llada3_live_thinker_only.yaml"))
    try:
        count = 0
        async with asyncio.timeout(180):
            async for decision in stream_thinker(engine, "llada-parity", session, chunks()):
                ref = expected[count]
                assert decision.state == ref["state"], count
                assert list(decision.speech_ids) == ref["text_token_ids"], count
                assert list(decision.attributes) == ref["attributes"], count
                assert decision.turn_eos == ref["turn_eos"], count
                assert len(session.tokens) == ref["cache_tokens"], count
                # Compare even private/control IDs without printing task contents.
                if session.tokens[-len(ref["token_ids"]) :] != ref["token_ids"]:
                    pytest.fail(f"Raw token mismatch at chunk {count}")
                count += 1
        assert count == len(frames)
    finally:
        engine.shutdown()


@pytest.mark.skipif(not os.getenv("LLADA_LIVE_SPEECH_ROOT"), reason="requires local thinker/ and talker/ checkpoints")
@pytest.mark.asyncio
@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.parametrize("batch", [False, True])
async def test_llada3_live_speech_interrupt(batch):
    """Keep the same resident Thinker across interruption and the following reply."""
    from pathlib import Path

    from vllm_omni.engine.duplex.events import AudioDelta, ErrorEvent, ResponseDone
    from vllm_omni.entrypoints.duplex_omni import DuplexOmni

    def read(name):
        with wave.open(str(Path(__file__).resolve().parents[2] / "assets/minicpmo_4_5" / f"{name}_16k.wav")) as source:
            return source.readframes(source.getnframes())

    size = SAMPLES * 2
    data = read("response_required") + bytes(size * 8) + read("text_stream_number") + bytes(size * 17)
    root = Path(os.environ["LLADA_LIVE_SPEECH_ROOT"])
    profile = "llada3_live_speech_batch.yaml" if batch else "llada3_live_speech.yaml"
    engine = DuplexOmni(model=str(root / "thinker"), deploy_config=get_deploy_config_path(profile))

    async def check_session(data, *, interrupt):
        async with (
            asyncio.timeout(120),
            await engine.open_session({"modalities": ["audio", "text"], "response_format": "pcm"}) as session,
        ):

            async def send():
                for start in range(0, len(data) - size + 1, size):
                    await session.append_audio(data[start : start + size], format="pcm16", sample_rate_hz=16000)
                    await asyncio.sleep(0.4)

            sender = asyncio.create_task(send())
            cancelled = None
            acknowledged = False
            resumed = set()
            completed = set()
            try:
                async for event in session.events():
                    if isinstance(event, ErrorEvent):
                        pytest.fail(str(event))
                    if isinstance(event, ResponseDone) and cancelled and event.response_id == cancelled:
                        assert event.status == "cancelled"
                        acknowledged = True
                    if isinstance(event, ResponseDone) and event.response_id in resumed:
                        assert event.status == "completed"
                        completed.add(event.response_id)
                        if len(completed) == 2:
                            break
                    if isinstance(event, AudioDelta):
                        assert event.sample_rate_hz == 24000 and event.audio and event.response_id
                        assert len(event.audio) % 3840 == 0
                        assert event.response_id not in completed
                        if acknowledged:
                            assert event.response_id != cancelled
                        if np.max(np.abs(np.frombuffer(event.audio, dtype="<i2").astype(np.int32))) <= 50:
                            continue
                        if interrupt and cancelled is None:
                            cancelled = event.response_id
                            await session.barge_in()
                        elif not interrupt or acknowledged:
                            resumed.add(event.response_id)
                assert acknowledged == interrupt and len(completed) == 2
            finally:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)

    try:
        # A cold worker must emit both replies before testing barge-in.
        await check_session(data, interrupt=False)
        interrupted = check_session(data + read("response_required") + bytes(size * 12), interrupt=True)
        if batch:
            await asyncio.gather(interrupted, check_session(data, interrupt=False))
        else:
            await interrupted
    finally:
        engine.shutdown()


@pytest.mark.skipif(not os.getenv("LLADA_LIVE_SPEECH_ROOT"), reason="requires local talker/ checkpoint")
@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_llada3_live_talker_graph_replay():
    """Reuse one pair of graphs across unequal histories and a repeated turn."""
    from pathlib import Path

    import torch

    from vllm_omni.model_executor.models.llada3_live.speech_decode import SpeechDecoder

    model = SpeechDecoder(Path(os.environ["LLADA_LIVE_SPEECH_ROOT"]) / "talker", torch.device("cuda", 0))
    cases = [
        ("chinese", "", ["你好。", "今天怎么样？"]),
        ("english", "", ["Hello ", "there."]),
        ("chinese", "喜悦", ["你好！"]),
    ]

    def audio(case):
        lang, style, fragments = case
        return np.stack(list(model.synthesize_stream(fragments, language=lang, instruct=style)))

    expected = [audio(case) for case in cases]
    model._prefixes.clear()
    model.capture_graphs = True
    for i in (0, 1, 2, 0):
        np.testing.assert_array_equal(audio(cases[i]), expected[i])
        assert set(model._graphs) == {(model.backbone, 1), (model.acoustic, 1)}


@pytest.mark.skipif(
    not os.getenv("LLADA_LIVE_MODEL") or not os.getenv("LLADA_LIVE_WAV"),
    reason="requires a local Thinker checkpoint and PCM16 recording",
)
@pytest.mark.skipif(os.getenv("VLLM_BATCH_INVARIANT") != "1", reason="requires upstream batch invariance")
@pytest.mark.asyncio
@hardware_test(res={"cuda": "H100"}, num_cards=1)
async def test_llada3_live_batch_consistency(tmp_path):
    """Compare every greedy token, including control IDs, as other streams join and leave."""
    import yaml

    from vllm_omni import AsyncOmni
    from vllm_omni.config.stage_config import resolve_deploy_yaml

    path = os.environ["LLADA_LIVE_MODEL"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    with wave.open(os.environ["LLADA_LIVE_WAV"], "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        pcm = np.frombuffer(wav.readframes(64 * SAMPLES), dtype="<i2").astype(np.float32) / 32768
    frames = pcm[: len(pcm) // SAMPLES * SAMPLES].reshape(-1, SAMPLES)
    assert len(frames) >= 10

    # Use the actual speech profile's Stage 0 without the waveform decoder.
    deploy = resolve_deploy_yaml(get_deploy_config_path("llada3_live_speech_paged_8.yaml"))
    deploy.pop("session_mode")
    deploy.pop("duplex_session")
    deploy.update(pipeline="llada3_live", stages=deploy["stages"][:1])
    profile = tmp_path / "thinker.yaml"
    profile.write_text(yaml.safe_dump(deploy))
    engine = AsyncOmni(model=path, deploy_config=str(profile))

    async def run(width, index):
        session = ThinkerSession(config, tokenizer, capacity=4096)
        count = len(frames) - index % 3

        async def chunks():
            for frame in frames[:count]:
                yield frame, ""

        rows = []
        async for decision in stream_thinker(engine, f"batch-{width}-{index}", session, chunks()):
            rows.append((decision, tuple(session.tokens)))
        assert len(rows) == count
        return rows

    try:
        async with asyncio.timeout(240):
            reference = await run(1, 0)
            for width in (4, 8):
                results = await asyncio.gather(*(run(width, i) for i in range(width)))
                for index, rows in enumerate(results):
                    for block, row in enumerate(rows):
                        if row != reference[block]:
                            pytest.fail(f"Divergence at concurrency {width}, row {index}, block {block}")
    finally:
        engine.shutdown()
