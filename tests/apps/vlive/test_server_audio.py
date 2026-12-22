# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Gateway prefix timing with synthetic PCM packets."""

import pytest

from apps.vlive.backends.single_model.session.audio_input import PREFIX_QUIET, Utterance
from apps.vlive.core.audio.pcm import END_QUIET, MIN_VOICE, PACKET_BYTES, SAMPLES

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_turn_timing():
    quiet = (240).to_bytes(2, "little") * SAMPLES
    voice = (241).to_bytes(2, "little") * SAMPLES
    turn = Utterance()
    limit = PACKET_BYTES * 30
    assert not turn.consume(quiet, False, limit)
    for _ in range(MIN_VOICE):
        assert turn.consume(voice, True, limit)
    assert turn.confirmed and turn.audio.startswith(quiet)
    for i in range(1, END_QUIET + 1):
        assert turn.consume(quiet, False, limit)
        assert turn.needs_prefix(False, False, False, MIN_VOICE) == (i == PREFIX_QUIET)
        assert turn.ended == (i == END_QUIET)
    assert not turn.consume(quiet, False, limit)


def test_silero_endpoint_is_not_a_second_silence_window():
    from apps.vlive.core.audio.speech import Activity

    turn = Utterance()
    packet = bytes(PACKET_BYTES)
    turn.consume(packet, True, 65536, Activity(True, True, False, 1))
    assert turn.confirmed
    for _ in range(END_QUIET + 3):
        turn.consume(packet, False, 65536, Activity(False, False, False, 1))
        assert not turn.ended
    turn.consume(packet, False, 65536, Activity(False, False, True, 1))
    assert turn.ended


def test_omni_silero_packet_grid_and_reset():
    from apps.vlive.backends.single_model.session.audio_input import SileroInput

    vad = pytest.importorskip("vllm_omni.engine.duplex.vad")

    def stream():
        # Three 32 ms frames confirm speech. A 20 ms packet alone never fills a frame.
        config = vad.SileroVADConfig(silence_duration_ms=320)
        return SileroInput(vad.SileroStreamingVAD(config, frame_scorer=lambda frame: float(frame.mean() > 0)))

    loud = b"\x00\x03" * SAMPLES
    silence = bytes(PACKET_BYTES)
    audio = [loud] * 8 + [silence] * 16 + [loud] * 8
    single = stream()
    scores = [single.score(p, i)[0] for i, p in enumerate(audio)]
    assert scores == stream().score(b"".join(audio), 0)
    assert [i for i, s in enumerate(scores, 1) if s.started] == [5, 29]
    assert [i for i, s in enumerate(scores, 1) if s.stopped] == [24]
    assert all(s.active for s in scores[4:8])
    assert scores[23].grant_packet == 8
    single.score(loud, 32)
    assert single.detector.scratch_bytes > 0
    single.reset()
    assert single.detector.scratch_bytes == 0 and not single.detector.speech_active
    assert not single.score(silence, 33)[0].grant_packet


@pytest.mark.parametrize("bad", [None, "s", "svx", "svs", "vqe", "s..", "see", ["s", "q", "e"]])
def test_vad_batch_rejected_atomically(bad):
    from apps.vlive.core.audio.speech import ClientTurns

    stream = ClientTurns()
    with pytest.raises(ValueError):
        stream.decode(bad, 0, 3)
    assert not stream.speaking
    assert stream.decode("..s", 0, 3)[-1].started
    events = stream.decode("vvqes", 3, 5)
    assert events[3].stopped and events[4].started
