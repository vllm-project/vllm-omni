# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.mark.parametrize("example", ["text_to_image", "text_to_video"])
@pytest.mark.parametrize(
    ("flags", "use_inter_request", "lora_backend"),
    [
        ([], False, None),
        (["--cache-backend", "cache_dit"], False, None),
        (["--enable-inter-request-cache"], True, None),
        (["--enable-inter-request-cache", "--cache-backend", "cache_dit"], True, None),
        (["--no-enable-inter-request-cache", "--cache-backend", "cache_dit"], False, None),
        (["--cache-backend", "inter_request"], True, None),
        (["--cache-backend", "inter_request+cache_dit"], True, None),
        (["--cache-backend", "cache_dit+inter_request"], True, None),
        (["--cache-backend", "inter_request"], True, "peft"),
        (["--cache-backend", "inter_request"], True, "distill"),
        (["--deploy-config", "deploy.yaml"], True, None),
        (["--deploy-config", "deploy.yaml", "--enable-inter-request-cache"], True, None),
        (["--deploy-config", "deploy.yaml", "--enable-inter-request-cache", "--max-entries", "100"], True, None),
        (["--deploy-config", "deploy.yaml", "--no-enable-inter-request-cache"], False, None),
    ],
)
def test_offline_cache_seed(example, flags, use_inter_request, lora_backend, tmp_path, monkeypatch):
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.diffusion.cache.inter_request.cache_store import build_cache_key_from_request
    from vllm_omni.diffusion.request import OmniDiffusionRequest

    class ReachedGenerateError(Exception):
        pass

    script = _EXAMPLES / "offline_inference" / example / f"{example}.py"
    argv = [str(script), "--model", str(tmp_path), "--seed", "0", *flags]
    if "--deploy-config" in flags:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "deploy.yaml").write_text(
            "stages:\n  - stage_id: 0\n    enable_inter_request_cache: true\n"
            "    cache_config: {inter_request_max_entries: 11}\n"
        )
    if lora_backend:
        argv += ["--lora-backend", lora_backend, "--lora-path", "adapter", "--lora-scale", "0.5"]
    main = runpy.run_path(str(script))["main"]
    if example == "text_to_image":
        monkeypatch.setitem(main.__globals__, "is_nextstep_model", lambda name: False)
    else:
        argv += ["--model-class-name", "WanPipeline"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(main.__globals__["current_omni_platform"], "device_type", "cpu")
    omni = Mock(engine=None, default_sampling_params_list=[])
    omni.generate.side_effect = ReachedGenerateError

    def create_omni(model, deploy_config=None, **kwargs):
        if deploy_config:
            assert "cache_backend" not in kwargs
            config = StageConfigFactory.create_typed_default_diffusion(model, kwargs, deploy_config_path=deploy_config)
            stage = config.stage_by_id(0)
            assert stage.diffusion_config.enable_inter_request_cache is use_inter_request
            assert stage.diffusion_config.cache_config.inter_request_max_entries == (
                100 if "--max-entries" in flags else 11
            )
            omni.stage_configs = [object(), stage]  # Skip a non-diffusion stage.
        return omni

    factory = Mock(side_effect=create_omni)
    monkeypatch.setitem(main.__globals__, "Omni", factory)
    with pytest.raises(ReachedGenerateError):
        main()

    args, kwargs = omni.generate.call_args
    params = kwargs["sampling_params_list"][0] if example == "text_to_image" else args[1]
    if lora_backend == "peft":
        assert params.lora_request.lora_path == "adapter"
        assert params.lora_scale == 0.5
        assert "lora_request" not in params.extra_args
    if lora_backend:
        assert factory.call_args.kwargs["lora_scale"] == 0.5
    if use_inter_request:
        assert params.seed == 0
        assert params.generator is None
        request = OmniDiffusionRequest(prompt=args[0], sampling_params=params, request_id="offline")
        key = build_cache_key_from_request(request, pipeline=None)
        assert key is not None and key.seed == 0
        assert bool(key.lora_digest) == (lora_backend == "peft")
    else:
        assert params.seed == (0 if example == "text_to_image" else None)
        assert params.generator.initial_seed() == 0
        assert params.generator.device.type == "cpu"


@pytest.mark.parametrize(
    ("script", "model"),
    [
        ("text_to_image/run_server_with_cache.py", "Qwen/Qwen-Image"),
        ("text_to_video/run_server_with_cache_video.py", "Wan-AI/Wan2.2-T2V-A14B-Diffusers"),
    ],
)
@pytest.mark.parametrize(("is_npu", "tp", "executor"), [(False, 1, None), (True, 1, "mp"), (True, 2, None)])
def test_local_cache_diagnostics(script, model, is_npu, tp, executor, monkeypatch, capsys):
    import vllm_omni
    from vllm_omni.platforms import current_omni_platform

    path = _EXAMPLES / "online_serving" / script
    main = runpy.run_path(str(path))["main"]
    monkeypatch.setattr(sys, "argv", [str(path), "--help"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    assert f"vllm serve {model} --omni --enable-inter-request-cache" in capsys.readouterr().out

    factory, server = Mock(), Mock()
    monkeypatch.setattr(vllm_omni, "Omni", factory)
    monkeypatch.setitem(main.__globals__, "HTTPServer", server)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: is_npu)
    monkeypatch.setattr(sys, "argv", [str(path), "--tensor-parallel-size", str(tp)])
    main()
    assert factory.call_args.kwargs["model"] == model
    assert factory.call_args.kwargs["enable_inter_request_cache"] is True
    assert factory.call_args.kwargs.get("distributed_executor_backend") == executor
    assert server.call_args.args[0][0] == "127.0.0.1"


def test_image_diagnostics_only_use_configured_snapshot(tmp_path, monkeypatch):
    example = runpy.run_path(str(_EXAMPLES / "online_serving/text_to_image/run_server_with_cache.py"))
    handler = object.__new__(example["CacheAwareHandler"])
    handler._send_json = Mock()
    monkeypatch.delenv("INTER_REQUEST_SIM_STATS_PATH", raising=False)
    with monkeypatch.context() as patches:
        open_file = Mock()
        patches.setitem(handler.do_GET.__globals__, "open", open_file)
        handler.path = "/similarity_stats"
        handler.do_GET()
        assert handler._send_json.call_args.args[0] == 404
        handler.path = "/reset_similarity_stats"
        handler.do_POST()
        assert handler._send_json.call_args.args[0] == 404
        open_file.assert_not_called()

    snapshot = tmp_path / "stats.json"
    monkeypatch.setenv("INTER_REQUEST_SIM_STATS_PATH", str(snapshot))
    stats = {"final_sim": {"total_comparisons": 31}}
    snapshot.write_text(json.dumps(stats))
    handler.path = "/similarity_stats"
    handler.do_GET()
    handler._send_json.assert_called_with(200, stats)
    handler.path = "/reset_similarity_stats"
    handler.do_POST()
    assert json.loads(snapshot.read_text())["final_sim"]["total_comparisons"] == 0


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
@pytest.mark.parametrize(
    ("backend", "enabled"),
    [
        (None, True),
        (None, False),
        ("cache_dit", True),
        ("cache_dit", None),
        ("inter_request", None),
        ("inter_request+cache_dit", None),
        ("cache_dit+inter_request", None),
    ],
)
@pytest.mark.parametrize("explicit", [False, True], ids=["defaults", "overrides"])
def test_cache_cli_config(script, backend, enabled, explicit, tmp_path, monkeypatch):
    import vllm_omni
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    class EngineConfiguredError(Exception):
        pass

    captured = {}

    def capture_engine(**kwargs):
        captured.update(kwargs)
        raise EngineConfiguredError

    script_path = _EXAMPLES / script
    argv = [str(script_path), "--model", str(tmp_path)]
    if backend:
        argv += ["--cache-backend", backend]
    if enabled is not None:
        argv += ["--enable-inter-request-cache" if enabled else "--no-enable-inter-request-cache"]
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
            argv += ["--model-class-name", "WanPipeline"]
    with pytest.raises(EngineConfiguredError):
        main()
    assert captured["cache_backend"] == backend
    if enabled is None:
        assert "enable_inter_request_cache" not in captured
    else:
        assert captured["enable_inter_request_cache"] is enabled
    settings = captured["cache_config"] or {}
    if backend and "cache_dit" in backend:
        assert settings["max_warmup_steps"] == 4
        assert settings["residual_diff_threshold"] == 0.24
        if "offline_inference/text_to_video" in script:
            assert settings.get("max_cached_steps") == (20 if backend == "cache_dit" and not enabled else None)
    if enabled is False or (backend == "cache_dit" and enabled is None):
        assert not any(key.startswith("inter_request_") for key in settings)
        return
    config = DiffusionCacheConfig.from_dict(settings)
    defaults = DiffusionCacheConfig()
    assert config.inter_request_max_entries == (7 if explicit else defaults.inter_request_max_entries)
    assert config.inter_request_max_memory_gb == (0.5 if explicit else defaults.inter_request_max_memory_gb)
    assert config.inter_request_persistent_cache_dir == (str(tmp_path / "snapshots") if explicit else None)
    assert config.inter_request_max_stored_steps == (3 if explicit else 0)
    assert not config.inter_request_lmcache_disk_dir
