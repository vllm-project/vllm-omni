# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.models.magi2.compiler_adapter import (
    EagerMagi2CompilerAdapter,
    Magi2PipelineCompilerState,
    PreviewMagi2CompilerAdapter,
    make_magi2_compiler_adapter,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_released_pipeline_uses_shared_eager_adapter():
    pipeline = type("Magi2VideoPipeline", (), {})()
    adapter = make_magi2_compiler_adapter(pipeline)

    assert isinstance(adapter, EagerMagi2CompilerAdapter)
    assert adapter.state == Magi2PipelineCompilerState(
        pipeline_name="Magi2VideoPipeline",
        backend="torch",
        offload_enabled=False,
        compiled=False,
        mode="eager",
    )
    adapter.setup()
    adapter.invalidate_graphs()


def test_released_pipeline_rejects_unsupported_compiler_config():
    pipeline = type("Magi2VideoPipeline", (), {})()
    config = SimpleNamespace(additional_config={"diffusion": {"compilation": {"backend": "magi"}}})
    adapter = make_magi2_compiler_adapter(pipeline, od_config=config)

    with pytest.raises(ValueError, match="currently supports the shared eager compiler adapter"):
        adapter.setup()


def test_released_pipeline_applies_legacy_environment_fallback(monkeypatch: pytest.MonkeyPatch):
    pipeline = type("Magi2VideoPipeline", (), {})()
    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "magi")
    adapter = make_magi2_compiler_adapter(pipeline)

    with pytest.raises(ValueError, match="Resolved backend='magi'"):
        adapter.setup()


def test_released_pipeline_resolves_stage_engine_extras_config():
    pipeline = type("Magi2VideoPipeline", (), {})()
    config = SimpleNamespace(
        stage={"engine_extras": {"additional_config": {"diffusion": {"compilation": {"backend": "magi"}}}}}
    )
    adapter = make_magi2_compiler_adapter(pipeline, od_config=config)

    with pytest.raises(ValueError, match="currently supports the shared eager compiler adapter"):
        adapter.setup()


def test_preview_adapter_delegates_magi_backend(monkeypatch):
    transformer = object()
    pipeline = type("Magi2Pipeline", (), {"transformer": transformer, "device_str": "musa:0"})()
    config = SimpleNamespace(diffusion_compile_dynamic=False)
    adapter = PreviewMagi2CompilerAdapter(pipeline, od_config=config)
    settings = SimpleNamespace(backend="magi", cpu_offload=True)
    calls = {}

    def resolve(od_config):
        calls["resolve"] = od_config
        return settings

    def compile_transformer(transformer_arg, **kwargs):
        calls["compile"] = (transformer_arg, kwargs)
        return True

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.magi2.magi_compile_integration.resolve_magi2_compiler_settings",
        resolve,
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.magi2.magi_compile_integration.maybe_compile_magi2_transformer",
        compile_transformer,
    )

    adapter.setup()

    assert calls["resolve"] is config
    assert calls["compile"][0] is transformer
    assert calls["compile"][1]["target_device"] == "musa:0"
    assert calls["compile"][1]["dynamic"] is False
    assert adapter.state.mode == "magi"
    assert adapter.state.offload_enabled is True


def test_preview_adapter_preserves_torch_regional_path(monkeypatch):
    class Transformer:
        def compile_regions(self, **kwargs):
            self.compile_kwargs = kwargs

    transformer = Transformer()
    pipeline = type("Magi2Pipeline", (), {"transformer": transformer, "device_str": "musa:0"})()
    config = SimpleNamespace(diffusion_compile_dynamic=True)
    adapter = PreviewMagi2CompilerAdapter(pipeline, od_config=config)
    settings = SimpleNamespace(backend="torch", cpu_offload=False)

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.magi2.magi_compile_integration.resolve_magi2_compiler_settings",
        lambda od_config: settings,
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.magi2.magi_compile_integration.maybe_compile_magi2_transformer",
        lambda transformer, **kwargs: False,
    )

    adapter.setup()

    assert transformer.compile_kwargs == {
        "fullgraph": True,
        "dynamic": True,
        "options": {"emulate_precision_casts": True},
    }
    assert adapter.state.mode == "regional"
    assert adapter.state.compiled is True


def test_preview_adapter_compiles_transformer_once_on_first_use(monkeypatch):
    transformer = object()
    other_module = object()
    pipeline = type("Magi2Pipeline", (), {"transformer": transformer})()
    adapter = PreviewMagi2CompilerAdapter(pipeline)
    calls = {"setup": 0}

    def setup():
        calls["setup"] += 1
        adapter.state = Magi2PipelineCompilerState(
            pipeline_name="Magi2Pipeline",
            backend="magi",
            offload_enabled=False,
            compiled=True,
            mode="magi",
        )

    monkeypatch.setattr(adapter, "setup", setup)

    assert adapter.compile_module(other_module, name="other", config=None) is other_module
    assert calls["setup"] == 0
    assert adapter.compile_module(transformer, name="transformer", config=None) is transformer
    assert calls["setup"] == 1
    assert adapter.compile_module(transformer, name="transformer", config=None) is transformer
    assert calls["setup"] == 1


def test_unknown_pipeline_defaults_to_eager_adapter():
    pipeline = type("OtherDiffusionPipeline", (), {})()
    adapter = make_magi2_compiler_adapter(pipeline)

    assert isinstance(adapter, EagerMagi2CompilerAdapter)
    assert adapter.state.mode == "eager"


def test_preview_pipeline_subclass_uses_preview_adapter():
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import Magi2Pipeline

    class PreviewSubclass(Magi2Pipeline):
        pass

    pipeline = object.__new__(PreviewSubclass)
    adapter = make_magi2_compiler_adapter(pipeline)

    assert isinstance(adapter, PreviewMagi2CompilerAdapter)
