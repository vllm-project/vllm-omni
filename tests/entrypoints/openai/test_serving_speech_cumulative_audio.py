import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _load_generate_audio_chunks():
    path = (
        Path(__file__).resolve().parents[3]
        / "vllm_omni"
        / "entrypoints"
        / "openai"
        / "serving_speech.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "OmniOpenAIServingSpeech":
            for item in node.body:
                if isinstance(item, ast.AsyncFunctionDef) and item.name == "_generate_audio_chunks":
                    fn_node = item
                    break
    assert fn_node is not None
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)

    class _EngineDeadError(Exception):
        pass

    ns = {
        "os": __import__("os"),
        "math": __import__("math"),
        "time": __import__("time"),
        "asyncio": asyncio,
        "anyio": __import__("anyio"),
        "np": np,
        "AsyncGenerator": __import__("typing").AsyncGenerator,
        "Any": __import__("typing").Any,
        "cast": lambda _tp, val: val,
        "logger": SimpleNamespace(
            warning_once=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            info=lambda *a, **k: None,
            debug=lambda *a, **k: None,
            exception=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
        "CreateAudio": lambda **kw: SimpleNamespace(**kw),
        "_coerce_sample_rate": lambda sr: int(sr) if sr is not None and np.size(sr) > 0 else None,
        "_infer_audio_num_channels": lambda arr: 1,
        "_DEFAULT_TTS_SAMPLE_RATE": 24000,
        "TTSGenerationError": RuntimeError,
        "_audio_duration_seconds": lambda resp: None,
        "_encoded_audio_format": lambda *a, **k: {},
        "_AUDEX_NO_AUDIO_GUARD_MODEL_TYPES": (),
        "EngineDeadError": _EngineDeadError,
        "StreamingAudioResampler": object,
        "SpeechOutputTokenCounter": object,
        "Request": object,
    }
    exec(compile(mod, str(path), "exec"), ns)  # noqa: S102
    return ns["_generate_audio_chunks"]


@pytest.mark.parametrize(
    ("middle_audio", "middle_sr"),
    [
        pytest.param(np.array([], dtype=np.float32), np.array([]), id="empty-chunk"),
        pytest.param(np.array([1.0, 2.0], dtype=np.float32), 24000, id="shorter-nonempty-snapshot"),
    ],
)
def test_cumulative_audio_skips_sparse_empty_steps_without_resetting_emitted_samples(
    middle_audio,
    middle_sr,
):
    _generate_audio_chunks = _load_generate_audio_chunks()

    async def _run():
        async def fake_gen():
            yield SimpleNamespace(audio=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), sr=24000)
            yield SimpleNamespace(audio=middle_audio, sr=middle_sr)
            yield SimpleNamespace(
                audio=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32),
                sr=24000,
            )

        def extract_audio_output(res):
            return {"audio": res.audio, "sr": res.sr}, "audio"

        fake_self = SimpleNamespace(
            _tts_model_type=None,
            _get_tts_adapter=lambda: None,
            _extract_audio_output=extract_audio_output,
            _extract_sample_rate=lambda out: (
                int(out["sr"]) if np.size(out["sr"]) > 0 else None,
                int(out["sr"]) if np.size(out["sr"]) > 0 else None,
            ),
            _is_timestamps_output=lambda res: False,
            create_audio=lambda obj: SimpleNamespace(audio_data=obj.audio_tensor.astype(np.float32).tobytes()),
            _log_request=lambda *a, **k: None,
            _observe_speech_audio_ttfp=lambda **kw: (None, None, False),
        )

        emitted = []
        async for chunk in _generate_audio_chunks(
            fake_self,
            generator=fake_gen(),
            response_format="pcm",
            request_id="req-1",
            cumulative_audio=True,
        ):
            emitted.append(np.frombuffer(chunk, dtype=np.float32))
        return np.concatenate(emitted)

    result = asyncio.run(_run())
    np.testing.assert_allclose(result, np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32))
