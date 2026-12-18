# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""E2E online tests for Reverb-TTS through /v1/audio/speech.

Cases with plain text send prepare_text false, so they also run without the optional Verbalis extra.
"""

import importlib.util
import io
import os
import wave

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import pytest

from tests.helpers.assertions import assert_wav_pcm_close
from tests.helpers.mark import hardware_test
from tests.helpers.media import get_asset_path
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

pytestmark = [pytest.mark.full_model, pytest.mark.slow, pytest.mark.tts]

MODEL = "software-mansion/Reverb-TTS"
TEST_PARAMS = [
    OmniServerParams(
        model=MODEL,
        stage_config_path=get_deploy_config_path("reverb_tts.yaml"),
        server_args=["--disable-log-stats", "--max-num-seqs", "8", "--request-batch-max-wait-ms", "50"],
    )
]
_HAS_VERBALIS = importlib.util.find_spec("verbalis") is not None
_PLAIN = {"extra_params": {"prepare_text": False}}
_MIN_AUDIO_BYTES = 5000
REF_AUDIO_URL = get_asset_path("qwen3_tts/clone_2.wav", as_data_url=True)
REF_TEXT = "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."


def _request(text: str, **fields) -> dict:
    return {
        "model": MODEL,
        "input": text,
        "response_format": "wav",
        "seed": 42,
        "timeout": 180.0,
        "min_audio_bytes": _MIN_AUDIO_BYTES,
        **fields,
    }


def _frames(audio_bytes: bytes) -> int:
    with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
        assert (wav_file.getnchannels(), wav_file.getsampwidth(), wav_file.getframerate()) == (1, 2, 24000)
        return wav_file.getnframes()


@pytest.mark.parametrize("omni_server", TEST_PARAMS, indirect=True)
class TestReverbTTS:
    @hardware_test(res={"cuda": "L4"}, num_cards=1)
    @pytest.mark.parametrize(
        ("voice", "language", "text"),
        [
            ("en_female_narrator", "en", "The weather is nice today, perfect for a walk in the park."),
            ("de_female_standard", "de", "Heute scheint die Sonne, perfekt für einen Spaziergang im Park."),
        ],
    )
    def test_preset_voice(self, omni_server, online_client, voice, language, text) -> None:
        online_client.send_audio_speech_request(
            _request(text, voice=voice, language=language, transcript_language=language, **_PLAIN)
        )

    @pytest.mark.skipif(not _HAS_VERBALIS, reason="Text preparation needs vllm-omni[reverb]")
    @hardware_test(res={"cuda": "L4"}, num_cards=1)
    def test_numbers_are_spoken_as_words(self, omni_server, online_client) -> None:
        online_client.send_audio_speech_request(
            _request(
                "The train leaves at 7 and the trip takes 2 hours.",
                voice="en_male_narrator_1",
                transcript_expected_text="The train leaves at seven and the trip takes two hours.",
                transcript_language="en",
            )
        )

    @hardware_test(res={"cuda": "L4"}, num_cards=1)
    def test_voice_clone(self, omni_server, online_client) -> None:
        online_client.send_audio_speech_request(
            _request(
                "Hello, this is a cloned voice speaking.",
                ref_audio=REF_AUDIO_URL,
                ref_text=REF_TEXT,
                language="en",
                transcript_language="en",
                **_PLAIN,
            )
        )

    @hardware_test(res={"cuda": "L4"}, num_cards=1)
    def test_concurrent_requests(self, omni_server, online_client) -> None:
        """Short and long requests served together keep their own lengths.

        The four requests may land in different batches. Padding changes the bf16 reduction
        order and, through silence trimming, the length, so the two copies of a request need
        only agree within 15% while every short one stays shorter than every long one.
        """
        configs = [
            _request("Good morning.", voice="en_female_narrator", language="en", **_PLAIN),
            _request(
                "Good morning. The weather is nice today, perfect for a long walk in the park.",
                voice="en_female_narrator",
                language="en",
                **_PLAIN,
            ),
        ] * 2
        frames = [_frames(response.audio_bytes) for response in online_client.send_audio_speech_request(configs)]
        short, long = frames[0::2], frames[1::2]
        assert max(short) < min(long), frames
        for copies in (short, long):
            assert abs(copies[0] - copies[1]) <= 0.15 * max(copies), frames

    @hardware_test(res={"cuda": "L4"}, num_cards=1)
    def test_seed_is_deterministic(self, omni_server, online_client) -> None:
        config = _request("The weather is nice today.", voice="en_female_narrator", language="en", **_PLAIN)
        first = online_client.send_audio_speech_request(config)[0]
        second = online_client.send_audio_speech_request(config)[0]
        other = online_client.send_audio_speech_request({**config, "seed": 43})[0]
        assert_wav_pcm_close(first.audio_bytes, second.audio_bytes, atol=1)
        assert first.audio_bytes != other.audio_bytes
