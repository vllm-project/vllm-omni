# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""End-to-end online tests for higgs-audio v3 against /v1/audio/speech.

Mirrors the higgs_audio_v2 test layout. Covers the plain-text-in / audio-out
happy path, a small concurrent burst (Stage 0 prefix caching has to coexist
with batching), the voice-clone path via ``ref_audio`` + ``ref_text``, the
upstream ``references[]`` cookbook alias added by
``normalize_references_alias`` in ``protocol/audio.py``, and the few
validator rejections that should remain 4xx.
"""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
os.environ.setdefault("VLLM_MOE_USE_DEEP_GEMM", "0")

import pytest
from vllm.platforms import current_platform

from tests.helpers.assertions import SuccessRateGate, collect_at_success_rate
from tests.helpers.client import OmniResponse
from tests.helpers.mark import hardware_test
from tests.helpers.media import get_asset_path
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

MODEL = "bosonai/higgs-audio-v3-tts-4b"
STAGE_CONFIG = get_deploy_config_path("higgs_multimodal_qwen3.yaml")
SERVER_ARGS = ["--trust-remote-code", "--disable-log-stats"]
SERVER_ENV = {"VLLM_USE_DEEP_GEMM": "0", "VLLM_MOE_USE_DEEP_GEMM": "0"}

# Both profiles use V2. The H200-tuned profile is CUDA-only; add it only on
# CUDA because fail-closed non-CUDA CI collection counts skipif parameters
# before pytest can skip them. The default retains the existing non-CUDA eager
# settings through platform overrides.
TEST_PARAMS = [
    pytest.param(
        OmniServerParams(
            model=MODEL,
            stage_config_path=STAGE_CONFIG,
            server_args=SERVER_ARGS,
            env_dict=SERVER_ENV,
        ),
        id="higgs_audio_v3_plain_text",
    )
]
if current_platform.is_cuda():
    TEST_PARAMS.append(
        pytest.param(
            OmniServerParams(
                model=MODEL,
                stage_config_path=get_deploy_config_path("higgs_multimodal_qwen3_mrv2_h200.yaml"),
                server_args=SERVER_ARGS,
                env_dict=SERVER_ENV,
            ),
            id="higgs_audio_v3_mrv2_h200",
        )
    )

# The explicit CUDA profiles must boot the same MRV2 audio path as the
# auto-discovered default; a valid request also checks codec payload delivery.
CUDA_PROFILE_PARAMS = [
    pytest.param(
        OmniServerParams(
            model=MODEL,
            stage_config_path=get_deploy_config_path(f"higgs_multimodal_qwen3_{profile}.yaml"),
            server_args=SERVER_ARGS,
            env_dict=SERVER_ENV,
        ),
        id=f"higgs_audio_v3_{profile}",
        marks=pytest.mark.skipif(not current_platform.is_cuda(), reason="Profile requires CUDA FlashInfer"),
    )
    for profile in ("high_throughput", "low_latency")
]

DEFAULT_SPEECH_TIMEOUT_S = 180.0
# Floor for ~0.5 s of 24 kHz mono PCM_16: 24000 * 0.5 * 2 bytes ~= 24 KiB.
# A WAV header adds 44 bytes; conservative floor catches truncated /
# silence-only outputs without flagging short legitimate clips.
_MIN_AUDIO_BYTES = 20_000
_SINGLE_STREAM_HNR_DB = -2.0 if current_platform.is_rocm() else 0.0

# Per-request seeds for the HNR gate in test_plain_text_pcm_streaming. The set
# includes both low- and typical-HNR seeds; the gate is the pass count, not any
# individual result.
_HNR_GATE_SEEDS = (42, 1, 2, 3)

# Reuse the shared TTS reference clip (clean ~5 s 24 kHz mono human speech)
# vendored under tests/assets/qwen3_tts/. Keeps a single WAV across TTS
# tests rather than duplicating asset bytes.
_REF_AUDIO_URL = get_asset_path("qwen3_tts/clone_2.wav", as_data_url=True)
_REF_TEXT = "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."


@pytest.mark.parametrize("omni_server", TEST_PARAMS, indirect=True)
class TestHiggsAudioV3OnlineHappyPath:
    """Plain-text -> audio happy paths against the live HTTP server."""

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_plain_text_wav(self, omni_server, online_client) -> None:
        """Single non-streaming WAV request - canonical TTS happy path."""
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": "Hello world.",
                "stream": False,
                "response_format": "wav",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
                # whisper-small mishears this short clip ~0.5% of the time; on a
                # failed match re-verify with this stronger ASR before failing so
                # the gate is not flaky. Local-only key (not forwarded to server).
                "transcript_escalation_model": "large-v3",
            }
        )

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_plain_text_with_max_new_tokens(self, omni_server, online_client) -> None:
        """``max_new_tokens`` is one of the few extra fields the v3 validator accepts."""
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": "Innovation distinguishes between a leader and a follower.",
                "stream": False,
                "response_format": "wav",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
                "max_new_tokens": 1024,
                "min_audio_bytes": _MIN_AUDIO_BYTES,
            }
        )

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_concurrent_plain_text(self, omni_server, online_client) -> None:
        """Three concurrent non-streaming requests - guards per-slot audio state and Stage-0 PC under batching."""
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": "it was the night before my birthday",
                "stream": False,
                "response_format": "wav",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
                # A concurrent sample can be misheard by whisper-small. As in
                # the single-request case, confirm a failed match with the
                # stronger ASR model before treating the generated speech as
                # a semantic regression.
                "transcript_escalation_model": "large-v3",
            },
            request_num=3,
        )

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_plain_text_pcm_streaming(self, omni_server, online_client) -> None:
        """Streaming PCM via talker2code2wav_async_chunk + the connector's codec_streaming path.

        The deploy YAML pins ``async_chunk: true`` and ``codec_streaming: true`` so chunks
        flow Stage 0 -> Stage 1 per AR loop. The Stage-1 codec honors
        ``meta.left_context_size`` and ``meta.right_holdback_size`` so per-chunk codec
        windows stitch into a coherent PCM stream. The byte-count gate is the same as
        the sync paths; per-chunk audio content is verified offline against Whisper.

        NOTE: per-rendition HNR is a sampled metric rather than a per-path
        constant. With the stage-0 sampling defaults, renditions of this sentence
        measured anywhere from -2.4 dB to +2.6 dB on both runners and averaged
        about +1.5 dB, so a single unseeded request at a fixed floor fails
        whenever it draws a noisy rendition. The gate therefore sends four
        requests with pinned seeds and requires three of them to clear
        the platform HNR floor (0.0 dB on CUDA, -2.0 dB on ROCm): one noisy
        rendition no longer flakes CI, while a
        codec or runner regression that sinks every rendition still fails all
        four. The pinned seeds only bound CI variance; the pass count is the
        gate. Requests are sent one at a time because the V1 sampler produces a
        different rendition for the same seed when requests share a batch,
        while MRV2 reproduces its renditions either way.
        """
        seed_iter = iter(_HNR_GATE_SEEDS)

        def sample() -> OmniResponse:
            return online_client.send_audio_speech_request(
                {
                    "model": omni_server.model,
                    "input": "The quick brown fox jumps over the lazy dog.",
                    "stream": True,
                    "stream_format": "audio",
                    "response_format": "pcm",
                    "timeout": DEFAULT_SPEECH_TIMEOUT_S,
                    "min_hnr_db": _SINGLE_STREAM_HNR_DB,
                    "seed": next(seed_iter),
                }
            )[0]

        collect_at_success_rate(
            sample, SuccessRateGate(min_successes=3, concurrency=1), request_num=len(_HNR_GATE_SEEDS)
        )

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_pcm_streaming_client_abort(self, omni_server, online_client) -> None:
        """A client aborting mid-stream must not wedge the server.

        Exiting the streaming context mid-iteration closes the connection
        (client-side cancel). Guards MRV2 owned-audio-output cleanup and
        connector request recycling. A follow-up request proves the server survived.
        """
        long_text = (
            "This sentence is intentionally long so the stream has plenty of chunks to outlive the reader. " * 20
        )
        with online_client.client.audio.speech.with_streaming_response.create(
            model=omni_server.model,
            input=long_text,
            voice=None,
            response_format="pcm",
            extra_body={"stream_format": "audio"},
            timeout=DEFAULT_SPEECH_TIMEOUT_S,
        ) as resp:
            chunks = resp.iter_bytes()
            first = next(chunks)
            assert first, "stream produced no audio before abort"
        # Context exit closed the stream mid-generation; the server must
        # recycle the request and keep serving.
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": "Server still healthy after abort.",
                "stream": False,
                "response_format": "wav",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
                "min_audio_bytes": _MIN_AUDIO_BYTES,
            }
        )

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_long_input_text(self, omni_server, online_client) -> None:
        """A long prompt near the stage-0 context budget must synthesize fully.

        Guards the MRV2 decode-state capacity paths (_ensure_slot_capacity /
        _ensure_decode_state_capacity) across many steps under one long sequence.
        """
        long_input = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. " * 90
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": long_input,
                "stream": False,
                "response_format": "wav",
                "timeout": 300.0,
                # Normalize the generation cap below the Stage-0 max_tokens
                # cap every profile ships (2048). The byte floor stays
                # generous under real weights: audio-eos timing is
                # weight-dependent, so only require ~10 s of synthesized
                # audio to prove the long input enters the long-sequence
                # path rather than producing an empty/trivial response.
                "max_new_tokens": 1900,
                "transcript_expected_text": None,
                "min_audio_bytes": 500_000,
            }
        )

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_concurrent_pcm_streaming(self, omni_server, online_client) -> None:
        """Three concurrent streaming requests - guards per-request frame cursors
        in ``talker2code2wav_async_chunk`` and per-slot delay-pattern state under batched AR.

        NOTE: ``min_hnr_db=-2.0`` is looser than the single-request streaming test
        because batched AR adds per-request codec quality variance (DAC boundary
        artifacts compounded across the 3-way batch); -2.0 dB gives ~1.6 dB margin
        over the measured worst-of-3 on L4 (-0.42 dB) while still well above the
        catastrophic-failure region.
        """
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": "She sells seashells by the seashore.",
                "stream": True,
                "stream_format": "audio",
                "response_format": "pcm",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
                "min_hnr_db": -2.0,
            },
            request_num=3,
        )


@pytest.mark.slow
@pytest.mark.tts
@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.parametrize("omni_server", CUDA_PROFILE_PARAMS, indirect=True)
@pytest.mark.parametrize("stream", [False, True], ids=["wav", "concurrent_pcm"])
def test_mrv2_profile_audio(omni_server, online_client, stream) -> None:
    """Explicit profiles boot MRV2 and deliver audio through both stages."""
    online_client.send_audio_speech_request(
        {
            "model": omni_server.model,
            "input": "She sells seashells by the seashore.",
            "stream": stream,
            "stream_format": "audio",
            "response_format": "pcm" if stream else "wav",
            "timeout": DEFAULT_SPEECH_TIMEOUT_S,
            "min_audio_bytes": _MIN_AUDIO_BYTES,
            # Match the concurrent-streaming codec quality gate above.
            "min_hnr_db": -2.0,
        },
        request_num=3 if stream else 1,
    )


@pytest.mark.parametrize("omni_server", TEST_PARAMS, indirect=True)
class TestHiggsAudioV3OnlineInlineControlTokens:
    """Inline control-token surface from the bosonai cookbook.

    The model exposes four categories of ``<|category:value|>`` tokens
    (emotion, style, prosody, sfx). Delivery tokens (emotion / style /
    prosody speed-pitch-expressive) go at the START of input; positional
    tokens (pause, sfx) go inline. SFX tokens must pair with their written
    onomatopoeia.

    These tests check the serving surface and spoken text. They do not assert
    whether the requested control changes audio quality.
    """

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_inline_emotion_and_expressive(self, omni_server, online_client) -> None:
        """Delivery tokens (emotion + expressive_high) at the start of input."""
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": ("<|emotion:amusement|><|prosody:expressive_high|>Wait, that was actually hilarious."),
                "stream": False,
                "response_format": "wav",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
                "min_audio_bytes": _MIN_AUDIO_BYTES,
                "transcript_expected_text": "Wait, that was actually hilarious.",
            }
        )

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_inline_style_whispering(self, omni_server, online_client) -> None:
        """Style token at the start - ``whispering``."""
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": "<|style:whispering|>It is just between you and me, alright?",
                "stream": False,
                "response_format": "wav",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
                "min_audio_bytes": _MIN_AUDIO_BYTES,
                "transcript_expected_text": "It is just between you and me, alright?",
                # A real CI run transcribed this clip as "This is just between you and
                # me, alright?" (similarity=0.896, just under the 0.9 gate; see
                # https://github.com/vllm-project/vllm-omni/issues/7236) -- whispering
                # softens the initial consonant enough for whisper-small to mishear
                # "It" as "This". Re-verify with a stronger ASR before failing, same
                # as test_plain_text_wav.
                "transcript_escalation_model": "large-v3",
            }
        )

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_inline_prosody_speed_and_pitch(self, omni_server, online_client) -> None:
        """Two prosody tokens at the start - slow speed plus low pitch."""
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": (
                    "<|prosody:speed_slow|><|prosody:pitch_low|>The radar shows a storm approaching from the east."
                ),
                "stream": False,
                "response_format": "wav",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
                "min_audio_bytes": _MIN_AUDIO_BYTES,
                "transcript_expected_text": "The radar shows a storm approaching from the east.",
            }
        )

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_inline_pause_mid_text(self, omni_server, online_client) -> None:
        """Positional pause token placed inline between two clauses."""
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": "Hold on a moment <|prosody:pause|> let me think about it.",
                "stream": False,
                "response_format": "wav",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
                "min_audio_bytes": _MIN_AUDIO_BYTES,
                "transcript_expected_text": "Hold on a moment. Let me think about it.",
            }
        )

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_inline_sfx_with_onomatopoeia(self, omni_server, online_client) -> None:
        """SFX token paired with its written onomatopoeia (``<|sfx:laughter|>Hehe``).

        The model correctly vocalizes the onomatopoeia (e.g. "hehe" / "hee hee"),
        which the ``transcript_expected_text`` below deliberately omits since ASR
        renders laughter inconsistently across runs. The default 0.9 similarity
        gate has no margin for that legitimate extra content: a real CI run of
        this exact input/output pair scored 0.839 (see
        https://github.com/vllm-project/vllm-omni/issues/7236). 0.75 keeps
        ~0.09 margin under that observed value while still catching a genuinely
        wrong transcript.
        """
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": (
                    "<|emotion:amusement|>I cannot believe that just happened. "
                    "<|sfx:laughter|>Hehe, I am still recovering from it."
                ),
                "stream": False,
                "response_format": "wav",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
                "min_audio_bytes": _MIN_AUDIO_BYTES,
                "transcript_expected_text": "I cannot believe that just happened. I am still recovering from it.",
                "transcript_similarity_threshold": 0.75,
            }
        )


@pytest.mark.parametrize("omni_server", TEST_PARAMS, indirect=True)
class TestHiggsAudioV3OnlineVoiceClone:
    """Voice clone via the two payload shapes the model serves."""

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_voice_clone_ref_audio_ref_text(self, omni_server, online_client) -> None:
        """Canonical vllm-omni voice clone via ``ref_audio`` + ``ref_text``."""
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": "Hello world.",
                "ref_audio": _REF_AUDIO_URL,
                "ref_text": _REF_TEXT,
                "stream": False,
                "response_format": "wav",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
            }
        )

    @pytest.mark.slow
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_voice_clone_references_alias(self, omni_server, online_client) -> None:
        """BosonAI cookbook payload: ``references=[{audio_path, text}]``.

        ``normalize_references_alias`` (``protocol/audio.py``) is supposed to
        translate the cookbook field into ``ref_audio`` / ``ref_text``; without
        it the request would silently fall through to zero-shot synthesis.
        """
        online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": "Hello world.",
                "references": [{"audio_path": _REF_AUDIO_URL, "text": _REF_TEXT}],
                "stream": False,
                "response_format": "wav",
                "timeout": DEFAULT_SPEECH_TIMEOUT_S,
            }
        )


@pytest.mark.slow
@pytest.mark.tts
@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize(
    "omni_server",
    [
        OmniServerParams(
            model=MODEL,
            stage_config_path=STAGE_CONFIG,
            server_args=[*SERVER_ARGS, "--no-async-chunk"],
            env_dict=SERVER_ENV,
        )
    ],
    indirect=True,
)
def test_full_response_v1_preserves_audio(omni_server, online_client) -> None:
    """Non-chunk V1 must retain codec rows through the terminal talker step."""
    online_client.send_audio_speech_request(
        {
            "model": omni_server.model,
            "input": "The quick brown fox jumps over the lazy dog.",
            "stream": False,
            "response_format": "wav",
            "min_audio_bytes": _MIN_AUDIO_BYTES,
            "timeout": DEFAULT_SPEECH_TIMEOUT_S,
        },
        request_num=3,
    )
