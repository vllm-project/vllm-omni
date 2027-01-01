# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import base64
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
