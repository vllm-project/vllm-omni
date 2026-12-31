# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import base64
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig, load_deploy_config
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_4_5_code2wav as code2wav
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import plugin as module
from vllm_omni.transformers_utils import repo_utils

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _plugin():
    return module.MiniCPMO45DuplexPlugin(lambda *args: None)


def _stub_tokenizer(monkeypatch):
    tokenizer = SimpleNamespace(
        all_special_ids=[90],
        unk_token_id=-1,
        eos_token_id=99,
        encode=lambda text, add_special_tokens=False: [ord(char) for char in text],
        convert_tokens_to_ids=lambda token: {"<|listen|>": 91}.get(token, -1),
    )
    monkeypatch.setattr(module, "_load_tokenizer", lambda config: tokenizer)


@pytest.mark.asyncio
@pytest.mark.parametrize(("extra_body", "mode"), [({}, "basic"), ({"sliding_window_mode": "off"}, "off")])
async def test_window_defaults_to_basic_and_can_be_disabled(monkeypatch, extra_body, mode):
    _stub_tokenizer(monkeypatch)
    config = DuplexSessionConfig(modalities=("text",), extra_body=dict(extra_body))
    runtime = await _plugin().prepare_runtime_config(config, model_config=None)
    window = runtime["duplex_window_config"]
    assert window["sliding_window_mode"] == mode
    assert (window["basic_window_high_tokens"], window["basic_window_low_tokens"]) == (8000, 6000)


@pytest.mark.asyncio
async def test_window_configuration_is_prepared_by_plugin(monkeypatch):
    _stub_tokenizer(monkeypatch)
    config = DuplexSessionConfig(
        modalities=("text",),
        extra_body={
            "sliding_window_mode": "basic",
            "basic_window_high_tokens": 120,
            "basic_window_low_tokens": 80,
        },
    )
    runtime = await _plugin().prepare_runtime_config(config, model_config=None)
    assert runtime["duplex_window_config"]["sliding_window_mode"] == "basic"
    assert "sliding_window_mode" not in config.extra_body
    assert runtime["duplex_window_prefix_tokens"] > 0
    assert runtime["duplex_window_suffix_token_ids"]
    assert runtime["duplex_window_previous_marker_token_ids"]


@pytest.mark.asyncio
async def test_invalid_window_configuration_is_rejected():
    config = DuplexSessionConfig(
        modalities=("text",),
        extra_body={
            "basic_window_high_tokens": 80,
            "basic_window_low_tokens": 80,
        },
    )
    with pytest.raises(module.MiniCPMO45ClientRuntimeConfigError) as exc:
        await _plugin().prepare_runtime_config(config, model_config=None)
    assert exc.value.code == "invalid_sliding_window_config"


def test_window_update_cannot_change_created_configuration():
    config = DuplexSessionConfig(extra_body={"sliding_window_mode": "basic"})
    with pytest.raises(module.MiniCPMO45ClientRuntimeConfigError) as exc:
        _plugin().runtime_config_for_update(config, {"duplex_window_config": {"sliding_window_mode": "off"}})
    assert exc.value.code == "sliding_window_update_unsupported"


def test_window_internal_configuration_is_server_owned():
    with pytest.raises(module.MiniCPMO45ClientRuntimeConfigError):
        _plugin().validate_client_extra_body({"duplex_window_config": {}})


@pytest.mark.asyncio
async def test_audio_session_uses_the_model_bundled_reference_audio(monkeypatch, tmp_path: Path):
    model_dir = tmp_path / "model"
    ref_path = model_dir / "assets" / "HT_ref_audio.wav"
    ref_path.parent.mkdir(parents=True)
    ref_path.touch()

    calls: list[tuple[str, str | None]] = []
    read_calls: list[str] = []

    def snapshot_download(model_ref: str, *, revision: str | None = None, allow_patterns=None) -> str:
        calls.append((model_ref, revision))
        return str(model_dir)

    monkeypatch.setattr(repo_utils, "hf_api", lambda: SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setattr(module, "_load_tokenizer", lambda _model_config: None)

    def read_reference_wav(path: str):
        read_calls.append(path)
        return np.stack((np.ones(1600, dtype=np.float32), np.full(1600, 3.0, dtype=np.float32))), 16_000

    monkeypatch.setattr(code2wav, "_read_reference_wav", read_reference_wav)

    plugin = _plugin()
    model_config = SimpleNamespace(model="openbmb/MiniCPM-o-4_5", revision="main")
    resolver = code2wav._resolve_model_dir
    loader = module._load_default_ref_audio
    resolver.cache_clear()
    loader.cache_clear()
    try:
        runtime = await plugin.prepare_runtime_config(DuplexSessionConfig(), model_config=model_config)
        second_runtime = await plugin.prepare_runtime_config(DuplexSessionConfig(), model_config=model_config)
    finally:
        resolver.cache_clear()
        loader.cache_clear()

    assert calls == [("openbmb/MiniCPM-o-4_5", "main")]
    assert read_calls == [str(ref_path)]
    assert runtime["duplex_default_reference"] is True
    assert runtime["ref_audio_sample_rate_hz"] == 16_000
    audio = np.frombuffer(base64.b64decode(runtime["ref_audio_data"]), dtype=np.float32)
    assert audio.tolist() == [2.0] * 1600
    assert second_runtime["ref_audio_data"] == runtime["ref_audio_data"]


@pytest.mark.asyncio
async def test_missing_model_reference_audio_is_retried_when_asset_appears(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    model_config = SimpleNamespace(model=str(model_dir))
    resolver = code2wav._resolve_model_dir
    loader = module._load_default_ref_audio
    resolver.cache_clear()
    loader.cache_clear()
    try:
        missing = await module.resolve_default_ref_audio(model_config)

        ref_path = Path(code2wav.default_prompt_wav(str(model_dir)))
        ref_path.parent.mkdir(parents=True)
        sf.write(ref_path, np.full(1600, 0.25, dtype=np.float32), 16_000, subtype="PCM_16")
        loaded = await module.resolve_default_ref_audio(model_config)
    finally:
        resolver.cache_clear()
        loader.cache_clear()

    assert missing is None
    assert loaded is not None
    assert loaded[1] == 16_000
    np.testing.assert_allclose(loaded[0], 0.25, atol=1e-4)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [FileNotFoundError("offline and not cached"), OSError("snapshot read failed")],
)
async def test_model_reference_audio_resolution_errors_return_none(monkeypatch, error: OSError):
    def load_default_ref_audio(_model_ref: str, _revision: str | None) -> tuple[np.ndarray, int]:
        raise error

    monkeypatch.setattr(module, "_load_default_ref_audio", load_default_ref_audio)

    result = await module.resolve_default_ref_audio(SimpleNamespace(model="openbmb/MiniCPM-o-4_5"))

    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize("sample_count", [1599, 1600, 96256])
async def test_explicit_reference_audio_uses_media_connector_and_skips_model_default(
    monkeypatch, tmp_path: Path, sample_count: int
):
    ref_path = tmp_path / "reference.wav"
    sf.write(ref_path, np.full(sample_count, 0.25, dtype=np.float32), 16_000, subtype="PCM_16")

    async def fail_default(_model_config):
        raise AssertionError("the model default must not replace an explicit ref_audio")

    monkeypatch.setattr(module, "resolve_default_ref_audio", fail_default)
    monkeypatch.setattr(module, "_load_tokenizer", lambda _model_config: None)

    config = DuplexSessionConfig(ref_audio=ref_path.as_uri())
    model_config = SimpleNamespace(
        allowed_local_media_path=str(tmp_path),
        allowed_media_domains=None,
    )
    runtime = await _plugin().prepare_runtime_config(config, model_config=model_config)

    assert "duplex_default_reference" not in runtime
    assert runtime["ref_audio_sample_rate_hz"] == 16_000
    audio = np.frombuffer(base64.b64decode(runtime["ref_audio_data"]), dtype=np.float32)
    assert audio.shape == (sample_count,)
    np.testing.assert_allclose(audio, 0.25, atol=1e-4)


@pytest.mark.asyncio
async def test_text_only_session_does_not_resolve_model_default(monkeypatch):
    async def fail_default(_model_config):
        raise AssertionError("text-only sessions must not load the model default reference audio")

    monkeypatch.setattr(module, "resolve_default_ref_audio", fail_default)
    monkeypatch.setattr(module, "_load_tokenizer", lambda _model_config: None)

    runtime = await _plugin().prepare_runtime_config(
        DuplexSessionConfig(modalities=("text",)),
        model_config=SimpleNamespace(model="openbmb/MiniCPM-o-4_5"),
    )

    assert "ref_audio_data" not in runtime


@pytest.mark.asyncio
async def test_resolve_ref_audio_reads_local_file_uri_with_media_connector(tmp_path: Path):
    ref_path = tmp_path / "reference.wav"
    sf.write(ref_path, np.full(1600, 0.25, dtype=np.float32), 16_000, subtype="PCM_16")

    waveform, sample_rate = await module.resolve_ref_audio(
        ref_path.as_uri(),
        model_config=SimpleNamespace(
            allowed_local_media_path=str(tmp_path),
            allowed_media_domains=None,
        ),
    )

    assert sample_rate == 16_000
    assert np.asarray(waveform).size == 1600
    np.testing.assert_allclose(np.asarray(waveform).reshape(-1), 0.25, atol=1e-4)


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("seq,samples,expected", [(1, 32000, 16), (1, 48000, 28), (2, 16000, 13)])
def test_first_and_final_append_reserve_exact_window_input(seq, samples, expected, final):
    prompt = module.build_duplex_data_plane_prompt(
        request_id="window-request",
        fence=DuplexFence("sid", turn_id=1),
        session_config={},
        runtime_config={"duplex_first_append_context_tokens": 5},
        seq=seq,
        turn_seq=seq,
        payload={
            "audio": base64.b64encode(bytes(samples * 4)).decode(),
            "format": "pcm_f32le",
            "sample_rate_hz": 16000,
        },
        final=final,
    )
    assert len(prompt["prompt_token_ids"]) == expected


@pytest.mark.parametrize("seq", [1, 2, 3])
def test_final_exact_chunk_append_reserves_one_unit_not_two(seq):
    """A final append whose audio is already an exact number of chunks must
    reserve exactly what Stage0 feeds: one unit per chunk (``<unit>`` plus its
    audio) and the closure pair for every unit after the first. Serving pads
    the final residual itself, so the old extra 12-slot silent-unit
    reservation only put 12 pad positions ahead of the audio in the KV."""

    def _budget(*, seq, final):
        prompt = module.build_duplex_data_plane_prompt(
            request_id="final-request",
            fence=DuplexFence("sid", turn_id=1),
            session_config={},
            runtime_config={"duplex_first_append_context_tokens": 0},
            seq=seq,
            turn_seq=seq,
            payload={
                "audio": base64.b64encode(bytes(16000 * 4)).decode(),
                "format": "pcm_f32le",
                "sample_rate_hz": 16000,
            },
            final=final,
        )
        return len(prompt["prompt_token_ids"])

    assert _budget(seq=seq, final=True) == _budget(seq=seq, final=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_first", [True, False])
async def test_inline_reference_cancellation_is_session_local(monkeypatch, cancel_first):
    _stub_tokenizer(monkeypatch)
    plugin = _plugin()
    started, release = asyncio.Event(), asyncio.Event()
    uri = "data:audio/wav;base64,YWJj"
    calls = 0

    async def resolve(ref, *, model_config):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return np.ones(16, dtype=np.float32), 16000

    monkeypatch.setattr(module, "resolve_ref_audio", resolve)

    async def prepare():
        return await plugin.prepare_runtime_config(DuplexSessionConfig(ref_audio=uri), model_config=None)

    first = asyncio.create_task(prepare())
    await asyncio.wait_for(started.wait(), timeout=5)
    second = asyncio.create_task(prepare())
    await asyncio.sleep(0)
    cancelled, survivor = (first, second) if cancel_first else (second, first)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    release.set()
    result = await asyncio.wait_for(survivor, timeout=5)
    assert not plugin._data_ref_audio_inflight
    result["duplex_window_suffix_token_ids"].append(-123)
    result["duplex_boundary_token_ids"].clear()
    other = await prepare()
    assert other["ref_audio_data"] == result["ref_audio_data"]
    assert -123 not in other["duplex_window_suffix_token_ids"]
    assert other["duplex_boundary_token_ids"]
    assert not plugin._data_ref_audio_cache
    assert calls == 2


@pytest.mark.asyncio
async def test_reference_retry_and_mutable_uri_bypass(monkeypatch):
    _stub_tokenizer(monkeypatch)
    plugin = _plugin()
    calls = []
    inline = "data:audio/wav;base64,YWJj"

    async def resolve(ref, *, model_config):
        calls.append(ref)
        if len(calls) == 1:
            await asyncio.sleep(0)
            raise ValueError("decode failed")
        return np.full(16, len(calls), dtype=np.float32), 16000

    monkeypatch.setattr(module, "resolve_ref_audio", resolve)

    async def prepare(uri):
        return await plugin.prepare_runtime_config(DuplexSessionConfig(ref_audio=uri), model_config=None)

    errors = await asyncio.gather(prepare(inline), prepare(inline), return_exceptions=True)
    assert all(isinstance(error, ValueError) for error in errors)
    assert not plugin._data_ref_audio_inflight and not plugin._data_ref_audio_cache
    first_inline, second_inline = await asyncio.gather(prepare(inline), prepare(inline))
    assert first_inline["ref_audio_data"] == second_inline["ref_audio_data"]
    assert not plugin._data_ref_audio_inflight and not plugin._data_ref_audio_cache
    for uri in ("http://example.org/a.wav", "file:///a.wav"):
        first, second = await asyncio.gather(prepare(uri), prepare(uri))
        assert first["ref_audio_data"] != second["ref_audio_data"]
    assert not plugin._data_ref_audio_cache
    assert len(calls) == 6


def test_vision_tile_cache_handles_preserved_mtime_and_transient_read_failure(tmp_path, monkeypatch):
    from transformers.image_processing_base import ImageProcessingMixin

    config = SimpleNamespace(model=str(tmp_path))
    path = tmp_path / "preprocessor_config.json"
    path.write_text('{"scale_resolution":448}')
    original = path.stat()
    with monkeypatch.context() as patch:

        def unavailable(*args, **kwargs):
            raise OSError("temporary read error")

        patch.setattr(ImageProcessingMixin, "get_image_processor_dict", unavailable)
        assert module._model_vision_tile_pixels(config) is None
    assert module._model_vision_tile_pixels(config) == 448**2
    replacement = tmp_path / "new.json"
    replacement.write_text('{"scale_resolution":336}')
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(path)
    assert module._model_vision_tile_pixels(config) == 336**2


@pytest.mark.asyncio
async def test_inline_reference_released_when_last_waiter_cancels(monkeypatch):
    started, stopped = asyncio.Event(), asyncio.Event()

    async def resolve(ref, *, model_config):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(module, "resolve_ref_audio", resolve)
    plugin = _plugin()
    uri = "data:audio/wav;base64,YWJj"
    task = asyncio.create_task(plugin.prepare_runtime_config(DuplexSessionConfig(ref_audio=uri), model_config=None))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(stopped.wait(), timeout=5)
    assert not plugin._data_ref_audio_inflight and not plugin._data_ref_audio_cache


@pytest.mark.asyncio
async def test_inline_reference_context_follows_tokenizer_and_instructions(monkeypatch):
    _stub_tokenizer(monkeypatch)
    plugin = _plugin()
    uri = "data:audio/wav;base64,YWJj"

    async def resolve(ref, *, model_config):
        return np.ones(16, dtype=np.float32), 16000

    monkeypatch.setattr(module, "resolve_ref_audio", resolve)

    async def prepare(instructions):
        config = DuplexSessionConfig(ref_audio=uri, instructions=instructions)
        return await plugin.prepare_runtime_config(config, model_config=None)

    original = await prepare("a")
    other = await prepare("abcd")
    assert original["duplex_first_append_context_tokens"] != other["duplex_first_append_context_tokens"]
    _stub_tokenizer(monkeypatch)
    plugin._tokenizers.clear()
    updated = await plugin._tokenizer_for(None)
    updated.all_special_ids = [123456]
    replaced = await prepare("a")
    assert 123456 in replaced["duplex_window_special_token_ids"]
    assert 123456 not in original["duplex_window_special_token_ids"]


@pytest.mark.asyncio
async def test_prepare_runtime_config_wires_duplex_context_caching(monkeypatch):
    _stub_tokenizer(monkeypatch)
    plugin = _plugin()
    config = DuplexSessionConfig(modalities=("text",))

    # 1. Default before configure_server is disabled
    rt_default = await plugin.prepare_runtime_config(config, model_config=SimpleNamespace())
    assert rt_default["duplex_context_caching"] is False

    # 2. Server-side duplex_session.model_custom_options enables/disables caching
    plugin.configure_server(DuplexSessionRuntimeConfig(model_custom_options={"duplex_context_caching": True}))
    rt_on = await plugin.prepare_runtime_config(config, model_config=SimpleNamespace())
    assert rt_on["duplex_context_caching"] is True

    # 3. Deploy YAML default configures false and ignores unvalidated model_config/hf_config fields
    deploy_cfg = load_deploy_config(get_deploy_config_path("minicpmo_4_5.yaml"))
    plugin.configure_server(deploy_cfg.duplex_session)
    rt_deploy_default = await plugin.prepare_runtime_config(
        config,
        model_config=SimpleNamespace(
            duplex_context_caching=True,
            hf_config=SimpleNamespace(duplex_context_caching=True),
            stage_connector_config={"extra": {"duplex_context_caching": True}},
        ),
    )
    assert rt_deploy_default["duplex_context_caching"] is False

    # 4. Client extra_body cannot override the server-owned flag
    with pytest.raises(module.MiniCPMO45ClientRuntimeConfigError):
        plugin.validate_client_extra_body({"duplex_context_caching": True})


@pytest.mark.parametrize(
    "options",
    [
        {"duplex_context_caching": "true"},
        {"unknown_option": True},
    ],
)
def test_configure_server_rejects_invalid_model_custom_options(options):
    with pytest.raises(module.MiniCPMO45ClientRuntimeConfigError) as exc:
        _plugin().configure_server(DuplexSessionRuntimeConfig(model_custom_options=options))
    assert exc.value.code == "invalid_model_custom_options"
