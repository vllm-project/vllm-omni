# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
import io
import os
import wave
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import requests
import soundfile
import torch
from huggingface_hub import snapshot_download

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServer

pytestmark = [pytest.mark.full_model, pytest.mark.slow, pytest.mark.tts]

MODEL = "meituan-longcat/LongCat-AudioDiT2-AR-2.5B"
REVISION = "7bf00c25a1e2904e8ab36a2f0d768a0dc0d702e1"
SERVED_MODEL = "longcat-audiodit2-ar-2.5b"
CHINESE = "雨停以后，我们沿着河边散步。"
REF_TEXT = "小偷却一点也不气馁，继续在抽屉里翻找。"


@pytest.fixture(scope="module", params=["dmdr", "nft"])
def checkpoint(request: pytest.FixtureRequest) -> Path:
    root = os.environ.get("LONGCAT_MODEL_ROOT")
    if root is None:
        pytest.importorskip("longcat_audiodit", reason="Install the pinned LongCat runtime from the A3 recipe")
        root = snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=[f"{request.param}/*", "assets/prompt.wav"],
        )
    checkpoint = Path(root) / request.param
    assert (checkpoint / "config.json").is_file(), checkpoint
    return checkpoint


@pytest.fixture(scope="module")
def longcat_server(checkpoint: Path) -> Iterator[OmniServer]:
    with OmniServer(
        str(checkpoint),
        ["--served-model-name", SERVED_MODEL],
        env_dict={"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    ) as server:
        yield server


def _post(server: OmniServer, **fields: object) -> requests.Response:
    return requests.post(
        f"http://{server.host}:{server.port}/v1/audio/speech",
        json={"model": SERVED_MODEL, "response_format": "wav", **fields},
        timeout=480,
    )


def _assert_wav(response: requests.Response) -> None:
    assert response.status_code == 200, response.text[:512]
    assert response.headers["Content-Type"].split(";")[0] == "audio/wav"
    with wave.open(io.BytesIO(response.content), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (24000, 1, 2)
        assert 2400 <= audio.getnframes() < 240000
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    assert np.any(samples != 0)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_tied_embeddings_and_rotary_buffers_after_real_checkpoint_load(checkpoint: Path) -> None:
    from longcat_audiodit.core.modules import Qwen2RotaryEmbedding

    from vllm_omni.diffusion.models.longcat_audiodit2.pipeline_longcat_audiodit2 import load_longcat_checkpoint

    model, _ = load_longcat_checkpoint(checkpoint, torch.device("cpu"))
    assert model.text_encoder.encoder.embed_tokens.weight is model.text_encoder.shared.weight
    rotary = model.generator.transformer.rotary_embed
    expected = Qwen2RotaryEmbedding(rotary.dim, rotary.max_position_embeddings, rotary.base, device="cpu")
    for name in ("inv_freq", "cos_cached", "sin_cached"):
        torch.testing.assert_close(getattr(rotary, name), getattr(expected, name), atol=0, rtol=0, msg=name)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_explicit_seed_is_deterministic(longcat_server: OmniServer) -> None:
    first = _post(longcat_server, input=CHINESE, seed=1024)
    second = _post(longcat_server, input=CHINESE, seed=1024)
    _assert_wav(first)
    _assert_wav(second)
    assert first.content == second.content


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_english_speech_without_seed(longcat_server: OmniServer) -> None:
    _assert_wav(_post(longcat_server, input="The station is just across the bridge."))


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_unsupported_controls_return_bad_request(longcat_server: OmniServer) -> None:
    for fields in (
        {"speaker_embedding": [0.2, 0.8]},
        {"extra_params": {"num_inference_steps": 4}},
        {"extra_params": {"guidance_scale": 0.0}},
    ):
        assert _post(longcat_server, input=CHINESE, **fields).status_code == 400


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_concurrent_seeds_match_serial_outputs(longcat_server: OmniServer) -> None:
    def render(seed: int) -> bytes:
        response = _post(longcat_server, input=CHINESE, seed=seed)
        _assert_wav(response)
        return response.content

    seeds = (0, 1024)
    serial = [render(seed) for seed in seeds]
    assert serial[0] != serial[1]
    with ThreadPoolExecutor(max_workers=2) as clients:
        assert list(clients.map(render, seeds)) == serial


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_voice_cloning_requires_paired_reference(longcat_server: OmniServer, checkpoint: Path) -> None:
    text = "这是一段测试音频。"
    encoded = base64.b64encode((checkpoint.parent / "assets" / "prompt.wav").read_bytes()).decode("ascii")
    audio = f"data:audio/wav;base64,{encoded}"
    plain = _post(longcat_server, input=text, seed=1024)
    cloned = _post(longcat_server, input=text, ref_audio=audio, ref_text=REF_TEXT, seed=1024)
    _assert_wav(plain)
    _assert_wav(cloned)
    assert cloned.content != plain.content
    assert _post(longcat_server, input=text, ref_audio=audio).status_code == 400
    assert _post(longcat_server, input=text, ref_text=REF_TEXT).status_code == 400


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_voice_cloning_resamples_16khz_reference(longcat_server: OmniServer, checkpoint: Path) -> None:
    from torchaudio.functional import resample

    samples, source_rate = soundfile.read(checkpoint.parent / "assets" / "prompt.wav", dtype="float32")
    samples_16khz = resample(torch.from_numpy(samples.T), source_rate, 16000).numpy().T
    reference = io.BytesIO()
    soundfile.write(reference, samples_16khz, 16000, format="WAV", subtype="PCM_16")
    encoded = base64.b64encode(reference.getvalue()).decode("ascii")
    audio = f"data:audio/wav;base64,{encoded}"
    _assert_wav(_post(longcat_server, input=CHINESE, ref_audio=audio, ref_text=REF_TEXT, seed=1024))
