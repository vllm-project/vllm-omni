# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import runpy
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.mark.parametrize(
    ("request_body", "expected"),
    [
        ({}, (832, 480)),
        ({"size": "320x192"}, (320, 192)),
        ({"size": "320x192", "width": 512}, (512, 192)),
        ({"size": "320x192", "height": 256}, (320, 256)),
        ({"size": "320x192", "width": 512, "height": 256}, (512, 256)),
        ({"width": 512}, (512, 480)),
    ],
)
def test_video_http_request_dimensions(request_body, expected):
    example = runpy.run_path(str(_EXAMPLES / "online_serving/text_to_video/run_server_with_cache_video.py"))
    assert example["_video_dimensions"](request_body) == expected


@pytest.mark.parametrize(
    "script",
    [
        "offline_inference/text_to_image/text_to_image.py",
        "offline_inference/text_to_video/text_to_video.py",
        "online_serving/text_to_image/run_server_with_cache.py",
        "online_serving/text_to_video/run_server_with_cache_video.py",
    ],
)
@pytest.mark.parametrize("explicit", [False, True], ids=["defaults", "overrides"])
def test_cache_cli_config(script, explicit, tmp_path, monkeypatch):
    import vllm_omni
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    class EngineConfiguredError(Exception):
        pass

    captured = {}

    def capture_engine(**kwargs):
        captured.update(kwargs)
        raise EngineConfiguredError

    script_path = _EXAMPLES / script
    argv = [str(script_path), "--model", str(tmp_path), "--cache-backend", "inter_request"]
    if explicit:
        argv += ["--max-stored-steps", "3", "--max-entries", "7", "--max-memory-gb", "0.5"]
        argv += ["--persistent-cache-dir", str(tmp_path / "snapshots")]
    monkeypatch.setattr(sys, "argv", argv)
    main = runpy.run_path(str(script_path))["main"]
    # Stop at the real example's engine boundary. No checkpoint is loaded.
    monkeypatch.setattr(vllm_omni, "Omni", capture_engine)
    if "offline_inference" in script:
        monkeypatch.setitem(main.__globals__, "Omni", capture_engine)
        monkeypatch.setattr(main.__globals__["current_omni_platform"], "device_type", "cpu")
        if "text_to_image" in script:
            monkeypatch.setitem(main.__globals__, "is_nextstep_model", lambda name: False)
        else:
            argv += ["--model-class-name", "Wan22Pipeline"]
    with pytest.raises(EngineConfiguredError):
        main()
    config = DiffusionCacheConfig.from_dict(captured["cache_config"])
    defaults = DiffusionCacheConfig()
    assert config.inter_request_max_entries == (7 if explicit else defaults.inter_request_max_entries)
    assert config.inter_request_max_memory_gb == (0.5 if explicit else defaults.inter_request_max_memory_gb)
    assert config.inter_request_persistent_cache_dir == (str(tmp_path / "snapshots") if explicit else None)
    assert config.inter_request_max_stored_steps == (3 if explicit else 0)
    assert not config.inter_request_lmcache_disk_dir
