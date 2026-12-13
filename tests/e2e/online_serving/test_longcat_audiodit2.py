# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
import io
import os
import wave
from collections.abc import Iterator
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
CHINESE = "\u96e8\u505c\u4ee5\u540e\uff0c\u6211\u4eec\u6cbf\u7740\u6cb3\u8fb9\u6563\u6b65\u3002"
REF_TEXT = (
    "\u5c0f\u5077\u5374\u4e00\u70b9\u4e5f\u4e0d\u6c14\u9981\uff0c\u7ee7\u7eed\u5728\u62bd\u5c49\u91cc\u7ffb\u627e\u3002"
)


@pytest.fixture(scope="module", params=["dmdr", "nft"])
def checkpoint(request: pytest.FixtureRequest) -> Path:
    pytest.importorskip("longcat_audiodit", reason="Install the pinned LongCat runtime from the A3 recipe")
    root = os.environ.get("LONGCAT_MODEL_ROOT")
    if root is None:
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


def _post(server: OmniServer, **fields: str) -> requests.Response:
    return requests.post(
        f"http://{server.host}:{server.port}/v1/audio/speech",
        json={"model": SERVED_MODEL, "seed": 1024, "response_format": "wav", **fields},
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
def test_bilingual_speech_and_determinism(longcat_server: OmniServer) -> None:
    first = _post(longcat_server, input=CHINESE)
    second = _post(longcat_server, input=CHINESE)
    _assert_wav(first)
    _assert_wav(second)
    assert first.content == second.content
    _assert_wav(_post(longcat_server, input="The station is just across the bridge."))


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_voice_cloning_requires_paired_reference(longcat_server: OmniServer, checkpoint: Path) -> None:
    text = "\u8fd9\u662f\u4e00\u6bb5\u6d4b\u8bd5\u97f3\u9891\u3002"
    encoded = base64.b64encode((checkpoint.parent / "assets" / "prompt.wav").read_bytes()).decode("ascii")
    audio = f"data:audio/wav;base64,{encoded}"
    _assert_wav(_post(longcat_server, input=text, ref_audio=audio, ref_text=REF_TEXT))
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
    _assert_wav(_post(longcat_server, input=CHINESE, ref_audio=audio, ref_text=REF_TEXT))
