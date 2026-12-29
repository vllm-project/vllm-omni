# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import base64
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_duplex_ws_selection():
    from vllm_omni.entrypoints.openai.api_server import _configure_duplex_ws

    options: dict[str, object] = {}
    _configure_duplex_ws(options)
    assert options["ws_per_message_deflate"] is False
    assert options.get("ws") in (None, "websockets-sansio")
    for explicit in (None, "auto", "wsproto"):
        options = {"ws": explicit}
        _configure_duplex_ws(options)
        assert options["ws"] == explicit


def test_minicpmo55_options_cache_isolation():
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import (
        _apply_options,
        _options_cache_key,
        _parse_options_bundle,
    )

    cfg = DuplexSessionConfig(model="m", temperature=0.0, extra_body={"sliding_window_mode": "off"})
    opts1, full1, samp1 = _parse_options_bundle(cfg, {"slot_protocol": True})
    rt1 = _apply_options({"duplex_window_config": {}}, opts1, full_dump=full1, sampling_dump=samp1)
    rt1["duplex_stage_sampling_params"]["0"]["temperature"] = 99.0
    full1["temperature"] = 23.0
    samp1.clear()
    opts2, full2, samp2 = _parse_options_bundle(cfg, {"slot_protocol": True})
    rt2 = _apply_options({"duplex_window_config": {}}, opts2, full_dump=full2, sampling_dump=samp2)
    assert rt2["duplex_stage_sampling_params"]["0"]["temperature"] == full2["temperature"] == 0.0
    assert _options_cache_key({"top_k": True}) != _options_cache_key({"top_k": 1})
    assert _options_cache_key({"top_k": []}) is None
    opts3, _, _ = _parse_options_bundle(cfg, {"slot_protocol": False})
    assert not opts3.slot_protocol
    negzero = DuplexSessionConfig(model="m", temperature=-0.0)
    assert math.copysign(1, _parse_options_bundle(negzero, {"slot_protocol": True})[0].temperature) < 0
    with pytest.raises(DuplexRuntimeConfigError):
        _parse_options_bundle(DuplexSessionConfig(temperature=float("nan")), {})


@pytest.mark.asyncio
async def test_minicpmo55_bundled_zh_ref_cache_invalidation(tmp_path: Path):
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import MiniCPMO55DuplexPlugin

    assets = tmp_path / "assets"
    assets.mkdir()
    zh = assets / "ref_audio_zh.wav"
    zh.write_bytes(b"RIFF1111")

    plugin = MiniCPMO55DuplexPlugin(lambda *a, **k: b"")

    async def fake_super(self, config, *, model_config=None):
        return {"ref_seen": config.ref_audio, "duplex_window_config": {}}

    monkey = pytest.MonkeyPatch()
    monkey.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin.MiniCPMO45DuplexPlugin.prepare_runtime_config",
        fake_super,
    )
    try:
        mc = SimpleNamespace(model=str(tmp_path), hf_config=SimpleNamespace(downsample_mode="16x"))
        cfg = DuplexSessionConfig(model=str(tmp_path), modalities=("audio", "text"))
        r1 = await plugin.prepare_runtime_config(cfg, model_config=mc)
        r2 = await plugin.prepare_runtime_config(cfg, model_config=mc)
        assert r1["ref_seen"] == r2["ref_seen"]
        assert r1["ref_seen"].endswith(base64.b64encode(b"RIFF1111").decode("ascii"))

        # Update file size/content on disk -> cache MUST refresh!
        zh.write_bytes(b"RIFF22223333")
        r3 = await plugin.prepare_runtime_config(cfg, model_config=mc)
        assert r3["ref_seen"].endswith(base64.b64encode(b"RIFF22223333").decode("ascii"))
        old_stat = zh.stat()
        replacement = assets / "replacement.wav"
        replacement.write_bytes(b"RIFF44445555")
        os.utime(replacement, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
        replacement.replace(zh)
        results = await asyncio.gather(*(plugin.prepare_runtime_config(cfg, model_config=mc) for _ in range(4)))
        assert all(r["ref_seen"].endswith(base64.b64encode(b"RIFF44445555").decode("ascii")) for r in results)
        ht = assets / "HT_ref_audio.wav"
        ht.write_bytes(b"RIFF")
        assert (await plugin.prepare_runtime_config(cfg, model_config=mc))["ref_seen"] is None
        assert not plugin._bundled_zh_ref_cache
        ht.unlink()
        assert (await plugin.prepare_runtime_config(cfg, model_config=mc))["ref_seen"] == results[0]["ref_seen"]
        zh.unlink()
        assert (await plugin.prepare_runtime_config(cfg, model_config=mc))["ref_seen"] is None
        assert not plugin._bundled_zh_ref_cache
    finally:
        monkey.undo()
