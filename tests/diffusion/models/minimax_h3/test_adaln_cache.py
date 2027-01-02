# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import copy
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3
from vllm_omni.diffusion.models.minimax_h3.adaln_cache import (
    FORMAT_VERSION,
    MODES,
    MiniMaxH3AdalnCache,
    MiniMaxH3RuntimeAdalnCache,
    build_cache,
    canonical_json,
    input_names,
    schedule_contract,
    tensor_digest,
    timestep_plans,
)
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4Config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def tp1(monkeypatch):
    import vllm.distributed

    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 1)


def _contract(mode="t2va", **updates):
    values = dict(
        mode=mode, num_steps=4, base_schedule=(0.999, 0.749, 0.5, 0.25, 0.0), flow_shift=12.0, audio_flow_shift=3.0
    )
    return schedule_contract(**(values | updates))


def _fixture(tmp_path, mode="t2va", adapter=None, *, base_model=False):
    arch = h3.MiniMaxH3DiTArchConfig(
        num_layers=2, hidden_size=8, timestep_input_dim=4, time_embed_hidden_size=8, time_embed_dim=4
    )
    generator = torch.Generator().manual_seed(4)
    weights = {}
    for name, shape in {
        "time_embedder.proj_in.weight": (8, 4),
        "time_embedder.proj_in.bias": (8,),
        "time_embedder.proj_out.weight": (4, 8),
        "time_embedder.proj_out.bias": (4,),
    }.items():
        weights[name] = torch.randn(shape, generator=generator)
    for name in sorted(input_names(arch.num_layers)):
        if name.startswith("time_embedder."):
            continue
        width = (2 if name.startswith("final_layer.") else 18) * arch.hidden_size
        shape = (width, arch.time_embed_dim) if name.endswith("weight") else (width,)
        weights[name] = torch.randn(shape, generator=generator).to(torch.bfloat16)
    variant = "ref2va" if mode.startswith("ref2va") else "fl2va"
    payload, manifest = build_cache(
        arch,
        weights.items(),
        contract=_contract(mode, **({"num_steps": 50, "base_schedule": None} if base_model else {})),
        model_variant=variant,
        adapter_sha256=adapter,
        device=torch.device("cpu"),
    )
    path = tmp_path / "adaln.safetensors"
    _save(path, payload, manifest)
    return arch, weights, payload, manifest, path


def _save(path, payload, manifest):
    save_file(payload, str(path), metadata={"format_version": FORMAT_VERSION, "manifest": canonical_json(manifest)})


def _ready(arch, weights, path, variant="fl2va", adapter=None):
    cache = MiniMaxH3AdalnCache(arch, path=str(path), model_variant=variant)
    cache.bind_adapter(adapter)
    for name, weight in weights.items():
        cache.verify_weight(name, weight)
    cache.finish_loading(torch.device("cpu"))
    return cache


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("base_model", [False, True], ids=["explicit-ladder", "base-h3-50"])
def test_builder_projection_parity_all_tasks(tmp_path, mode, base_model):
    arch, weights, payload, manifest, path = _fixture(tmp_path, mode, base_model=base_model)
    cache = _ready(arch, weights, path, manifest["model_variant"])
    for i, plan in enumerate(timestep_plans(manifest["schedule"])):
        blocks, final = cache.lookup(plan)
        embedding = payload["time_embeddings"][i, : len(plan)]
        activated = torch.nn.functional.silu(embedding).to(torch.bfloat16)
        for block_index, pieces in enumerate(blocks):
            prefix = f"blocks.{block_index}.adaln_proj.linear"
            expected = torch.nn.functional.linear(activated, weights[prefix + ".weight"], weights[prefix + ".bias"])
            actual = torch.stack(pieces, dim=1).reshape(len(plan), -1)
            assert torch.equal(actual, expected)
        prefix = "final_layer.adaln_proj.linear"
        expected = torch.nn.functional.linear(activated, weights[prefix + ".weight"], weights[prefix + ".bias"])
        assert torch.equal(torch.stack(final, dim=1).reshape(len(plan), -1), expected)
    assert not cache.state_dict()


@pytest.mark.parametrize("change", ["variant", "architecture", "weights", "payload", "plans", "nan", "version"])
def test_reject_invalid_sidecar(tmp_path, change):
    arch, weights, payload, manifest, path = _fixture(tmp_path)
    payload = {key: value.clone() for key, value in payload.items()}
    manifest = copy.deepcopy(manifest)
    if change == "variant":
        manifest["model_variant"] = "ref2va"
    elif change == "architecture":
        manifest["architecture"]["hidden_size"] += 1
    elif change == "weights":
        manifest["weights"].pop(next(iter(weights)))
    elif change == "payload":
        payload["block_params"][0, 0, 0, 0] += 1
    elif change == "plans":
        payload["plan_timesteps"][0, 0] += 0.01
        manifest["payload"]["plan_timesteps"] = tensor_digest(payload["plan_timesteps"])
    elif change == "nan":
        payload["final_params"][0, 0, 0] = float("nan")
        manifest["payload"]["final_params"] = tensor_digest(payload["final_params"])
    _save(path, payload, manifest)
    if change == "version":
        save_file(payload, str(path), metadata={"format_version": "3"})
    with pytest.raises(ValueError):
        MiniMaxH3AdalnCache(arch, path=str(path), model_variant="fl2va")


def test_weight_adapter_schedule_and_uncovered_timestep_checks(tmp_path):
    arch, weights, _, manifest, path = _fixture(tmp_path, adapter="a" * 64)
    cache = MiniMaxH3AdalnCache(arch, path=str(path), model_variant="fl2va")
    with pytest.raises(ValueError, match="adapter mismatch"):
        cache.bind_adapter(None)
    cache.bind_adapter("a" * 64)
    with pytest.raises(ValueError, match="Missing"):
        cache.finish_loading(torch.device("cpu"))
    name = next(iter(weights))
    with pytest.raises(ValueError, match="effective weight mismatch"):
        cache.verify_weight(name, weights[name] + 1)
    for name, weight in weights.items():
        cache.verify_weight(name, weight)
    cache.finish_loading(torch.device("cpu"))
    for update in (
        {"flow_shift": 10.0},
        {"audio_flow_shift": 4.0},
        {"mode": "fl2va"},
        {"base_schedule": [0.99, 0.74, 0.5, 0.25, 0]},
    ):
        with pytest.raises(ValueError):
            cache.check_request(**(manifest["schedule"] | update))
    with pytest.raises(ValueError, match="does not cover"):
        cache.lookup(torch.tensor([0.123]))


def test_adapter_switch_invalidates_runtime_cache(mocker):
    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    cache = mocker.Mock()
    pipeline.transformer = SimpleNamespace(adaln_cache=cache)
    from vllm.lora.request import LoRARequest

    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    sampling = OmniDiffusionSamplingParams(lora_request=LoRARequest("one", 1, "one"), lora_scale=1.0)
    pipeline._prepare_adaln_adapter(sampling)
    pipeline._prepare_adaln_adapter(sampling)
    assert cache.clear.call_count == 1
    sampling.lora_scale = 0.5
    pipeline._prepare_adaln_adapter(sampling)
    sampling.lora_request = None
    pipeline._prepare_adaln_adapter(sampling)
    assert cache.clear.call_count == 3


def test_bad_sidecar_never_drops_runtime_weights(tmp_path):
    arch, weights, _, _, path = _fixture(tmp_path)
    candidate = MiniMaxH3AdalnCache(arch, path=str(path), model_variant="fl2va")
    component = SimpleNamespace(_adaln_sidecar_candidate=candidate)
    changed = list(weights.items())
    changed[0] = changed[0][0], changed[0][1] + 1
    result = list(MiniMaxH3Pipeline._verify_adaln_weights(component, iter(changed)))
    assert len(result) == len(changed)
    assert all(tensor is source for (_, tensor), (_, source) in zip(result, changed))
    assert component._adaln_sidecar_candidate is None


@pytest.mark.parametrize("tp_size", [1, 2])
def test_native_constructor_enables_cache_by_default(monkeypatch, tp_size):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import (
        _FakeAttention,
        _FakeLinear,
        _small_od_config,
    )

    for name in ("ColumnParallelLinear", "RowParallelLinear"):
        monkeypatch.setattr(h3, name, _FakeLinear)
    for name in ("ColumnParallelLinear", "RowParallelLinear", "MergedColumnParallelLinear", "QKVParallelLinear"):
        monkeypatch.setattr(blocks, name, _FakeLinear)
    monkeypatch.setattr(blocks, "build_attention", _FakeAttention)
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)
    config = _small_od_config()
    model = h3.MiniMaxH3DiTModel(config, diffusers_weights=False)
    assert model.adaln_cache.max_bytes > 0
    assert model.blocks[0].adaln_proj._adaln_cache is model.adaln_cache
    assert model.final_layer.adaln_proj._adaln_cache is model.adaln_cache
    assert "blocks.0.adaln_proj.linear.weight" in dict(model.named_parameters())
    config.cache_config = {"minimax_h3_adaln_cache": False}
    disabled = h3.MiniMaxH3DiTModel(config, diffusers_weights=False)
    assert disabled.adaln_cache.max_bytes == 0


@pytest.fixture
def offload_model_config(monkeypatch):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import (
        _FakeAttention,
        _FakeLinear,
        _small_od_config,
    )

    for name in ("ColumnParallelLinear", "RowParallelLinear"):
        monkeypatch.setattr(h3, name, _FakeLinear)
    for name in ("ColumnParallelLinear", "RowParallelLinear", "MergedColumnParallelLinear", "QKVParallelLinear"):
        monkeypatch.setattr(blocks, name, _FakeLinear)
    monkeypatch.setattr(blocks, "build_attention", _FakeAttention)
    # These constructor-only placement tests do not need vendor activation kernels.
    monkeypatch.setattr(blocks, "SiluAndMul", torch.nn.Identity)
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 3)
    monkeypatch.setattr(h3.current_omni_platform, "get_device_capability", lambda device_id: (12, 0))
    config = _small_od_config()
    config.enforce_eager = True
    config.cache_config = {"minimax_h3_adaln_offload": True}
    return config


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, True),
        ({"diffusion_offload_config": {"mode": "layer", "components": ["text_encoder"]}}, True),
        ({"diffusion_offload_config": {"mode": "layer", "components": ["dit", "text_encoder"]}}, False),
        (
            {
                "diffusion_offload_config": {
                    "mode": "layer",
                    "components": ["dit"],
                    "layer_options": {"dit": {"weight_transfer": "allgather"}},
                }
            },
            False,
        ),
        ({"additional_config": {"minimax_h3_file_backed_offload": True}}, False),
        ({"use_hsdp": True}, False),
    ],
    ids=["resident", "text-only", "dit-and-text", "dit-allgather", "file-backed", "hsdp"],
)
def test_input_exchange_requires_resident_dit(offload_model_config, monkeypatch, options, expected):
    from unittest.mock import Mock

    from vllm_omni.diffusion.data import DiffusionParallelConfig

    config = offload_model_config
    config.model_class_name = "MiniMaxH3Pipeline"
    config.cache_config = {}
    config.lora_path = None
    config.additional_config = options.get("additional_config", {})
    config.diffusion_offload_config = options.get("diffusion_offload_config")
    config.parallel_config = DiffusionParallelConfig(ulysses_degree=2, data_parallel_size=1)
    config.parallel_config.use_hsdp = options.get("use_hsdp", False)
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(h3.current_omni_platform, "is_npu", lambda: True)
    device = Mock()
    device.get_device_name.return_value = "Ascend910_9392"
    monkeypatch.setattr(torch, "npu", device, raising=False)
    model = h3.MiniMaxH3DiTModel(config, quant_config=SimpleNamespace(get_name=lambda: "int8"))
    assert model._use_input_exchange is expected
    assert device.current_device.called is expected


@pytest.fixture
def image_dlo_adaln_config(offload_model_config, monkeypatch):
    config = offload_model_config
    config.model_class_name = "MiniMaxH3ImagePipeline"
    config.tf_model_config["audio_enabled"] = False
    config.diffusion_offload_config = {
        "mode": "layer",
        "components": ["dit"],
        "layer_options": {"dit": {"resident_layers": 1}},
    }
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 2)
    return config


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_image_dlo_cpu_adaln_requires_explicit_opt_in(
    image_dlo_adaln_config,
    explicit,
    tp_size,
    monkeypatch,
):
    config = image_dlo_adaln_config
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: tp_size)
    config.cache_config = {"minimax_h3_adaln_offload": True} if explicit else {}
    with torch.device("meta"):
        model = h3.MiniMaxH3DiTModel(config)
    assert model.adaln_cache.offload_weights is explicit
    paths = model.independently_managed_offload_paths()
    expected = {"blocks.0.adaln_proj", "final_layer.adaln_proj"}
    assert paths == (expected if explicit else set())
    for path in paths:
        parameters = model.get_submodule(path).parameters()
        assert all(p.device.type == "cpu" for p in parameters)


@pytest.mark.parametrize("setting", ["hwr", "cache_disabled", "video", "tp4", "npu"])
def test_image_dlo_cpu_adaln_rejects_unqualified_compositions(
    image_dlo_adaln_config,
    monkeypatch,
    setting,
):
    config = image_dlo_adaln_config
    if setting == "hwr":
        config.host_weight_runtime_mode = "preferred"
    elif setting == "cache_disabled":
        config.cache_config["minimax_h3_adaln_cache"] = False
    elif setting == "video":
        config.model_class_name = "MiniMaxH3Pipeline"
    elif setting == "npu":
        monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)
        monkeypatch.setattr(h3.current_omni_platform, "is_npu", lambda: True)
    else:
        monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 4)
    with pytest.raises(ValueError):
        h3.MiniMaxH3DiTModel(config)


def test_image_adaln_prefill_stages_only_missing_projections_once(mocker):
    class Linear(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=4 * 144 * torch.bfloat16.itemsize, offload_weights=True)
    arch = h3.MiniMaxH3DiTArchConfig(hidden_size=8, time_embed_dim=4)
    mocker.patch.object(blocks, "ColumnParallelLinear", return_value=Linear(4, 144, dtype=torch.bfloat16))
    projection = h3.MiniMaxH3AdalnProj(
        arch, 144, None, expand_ratio=6, modality_num=3, prefix="blocks.0.adaln_proj", adaln_cache=cache
    )
    weight = projection.linear.weight.data

    def load():
        projection.linear.weight.data = weight.clone()

    def offload():
        projection.linear.weight.data = weight

    stager = mocker.Mock()
    stager.load.side_effect = load
    stager.offload.side_effect = offload
    projection._weight_stager = stager
    mocker.patch.object(projection, "_prepare_weight_stager")
    calls = mocker.spy(projection.linear, "forward")
    embeddings = (torch.arange(4.0).reshape(1, 4), torch.arange(8.0).reshape(2, 4))
    inputs = {tensor_digest(embedding): embedding for embedding in embeddings}

    with torch.no_grad():
        expected = [projection.linear(torch.nn.functional.silu(x).to(torch.bfloat16))[0] for x in embeddings]
        calls.reset_mock()
        projection.prefill_projections(inputs)
        stager.load.assert_called_once()
        stager.offload.assert_called_once()
        assert [tuple(call.args[0].shape) for call in calls.call_args_list] == [(1, 4), (2, 4)]
        assert projection.linear.weight.data_ptr() == weight.data_ptr()

        for embedding, result in zip(embeddings, expected, strict=True):
            cache.prepare(embedding)
            assert torch.equal(projection._project(embedding), result)
        projection.prefill_projections(inputs)
        stager.load.assert_called_once()
        assert calls.call_count == 2

        new_embedding = embeddings[0] + 1
        oversized = embeddings[1] + 1
        projection.prefill_projections(
            inputs | {tensor_digest(oversized): oversized, tensor_digest(new_embedding): new_embedding}
        )
        assert stager.load.call_count == stager.offload.call_count == 2
        assert calls.call_count == 3
        assert torch.equal(calls.call_args.args[0], torch.nn.functional.silu(new_embedding).to(torch.bfloat16))

        projection.prefill_projections({tensor_digest(oversized): oversized})
        assert stager.load.call_count == stager.offload.call_count == 2
        assert calls.call_count == 3

        projection.linear.weight.add_(1)
        projection.prefill_projections(inputs | {tensor_digest(new_embedding): new_embedding})
        assert stager.load.call_count == stager.offload.call_count == 3
        assert calls.call_count == 6
        assert cache._bytes == cache.max_bytes


@torch.no_grad()
def test_image_adaln_reuses_prepared_embeddings_and_exact_digests(mocker):
    model = h3.MiniMaxH3DiTModel.__new__(h3.MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.adaln_cache = MiniMaxH3RuntimeAdalnCache()
    model.time_embedder = torch.nn.Identity()
    model.blocks = torch.nn.ModuleList()
    projection = mocker.Mock()
    model.final_layer = SimpleNamespace(adaln_proj=projection)
    model.eval()

    short = torch.arange(4.0).reshape(1, 4)
    long = torch.arange(8.0).reshape(2, 4)
    embeddings = (short, long, short)
    steps = model.prefill_adaln_projections(embeddings)
    expected = [tensor_digest(embedding) for embedding in embeddings]
    assert [step.digest for step in steps] == expected
    assert all(step.embedding is embedding for step, embedding in zip(steps, embeddings, strict=True))
    projection.prefill_projections.assert_called_once_with({expected[0]: short, expected[1]: long})

    rehash = mocker.patch("vllm_omni.diffusion.cache.exact_projection_cache.tensor_digest")
    for step in steps:
        model.adaln_cache.prepare(step.embedding, key=step.digest)
        assert model.adaln_cache._key == step.digest
        assert model.adaln_cache._input() is step.embedding
    rehash.assert_not_called()

    handle = model.time_embedder.register_forward_pre_hook(lambda *_: None)
    try:
        assert model.prefill_adaln_projections(embeddings) == ()
    finally:
        handle.remove()


@pytest.mark.parametrize(("tp_size", "compiling"), [(1, True), (2, False)], ids=["compiling", "tp2"])
def test_image_adaln_prefill_skips_unsupported_execution(mocker, tp_size, compiling):
    mocker.patch("vllm.distributed.get_tensor_model_parallel_world_size", return_value=tp_size)
    mocker.patch("torch.compiler.is_compiling", return_value=compiling)
    cache = MiniMaxH3RuntimeAdalnCache()
    linear = torch.nn.Linear(4, 8, dtype=torch.bfloat16)
    embedding = torch.zeros(1, 4)
    compute = mocker.Mock()

    with torch.no_grad():
        cache.prefill_projection(
            "test.linear",
            linear,
            {tensor_digest(embedding): embedding},
            compute,
            output_bytes_per_row=8 * torch.bfloat16.itemsize,
        )
    compute.assert_not_called()


def test_compiled_h3_projection_keeps_cache_and_tensor_graphs(monkeypatch, mocker):
    class Linear(torch.nn.Linear):
        def __init__(self, in_features, out_features, *, params_dtype, bias=True, **kwargs):
            super().__init__(in_features, out_features, bias=bias, dtype=params_dtype)

        def forward(self, x):
            return super().forward(x), None

    monkeypatch.setattr(blocks, "ColumnParallelLinear", Linear)
    arch = h3.MiniMaxH3DiTArchConfig(hidden_size=8, time_embed_dim=4)
    cache = MiniMaxH3RuntimeAdalnCache()
    proj = h3.MiniMaxH3AdalnProj(
        arch,
        18 * arch.hidden_size,
        None,
        expand_ratio=6,
        modality_num=3,
        prefix="blocks.0.adaln_proj",
        adaln_cache=cache,
    )
    calls = mocker.spy(proj.linear, "forward")
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    def run(embedding):
        # Include prepare in the compiled function to exercise full-model as
        # well as regional compilation's projection boundary.
        cache.prepare(embedding)
        return proj(embedding)[0].sin() + 1

    compiled = torch.compile(run, backend=backend, dynamic=True)
    embedding = torch.randn(2, arch.time_embed_dim)
    with torch.no_grad():
        expected = run(embedding)
        cache.clear()
        calls.reset_mock()
        first = compiled(embedding)
        graph_count = len(graphs)
        second = compiled(embedding.clone())
        assert graph_count > 0 and len(graphs) == graph_count
        assert calls.call_count == 1 and cache.hits == 1
        assert torch.equal(first, expected) and torch.equal(second, expected)
        proj.linear.weight.add_(0.125)
        changed = compiled(embedding)
        assert calls.call_count == 2
        cache.clear()
        assert torch.equal(changed, run(embedding))


@pytest.mark.parametrize("enforce_eager", [False, True], ids=["compiled", "eager"])
@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
@pytest.mark.parametrize("config_type", [dict, SimpleNamespace], ids=["mapping", "attributes"])
def test_adaln_offload_allocates_only_projection_weights_on_host(
    offload_model_config, explicit, config_type, enforce_eager
):
    offload_model_config.enforce_eager = enforce_eager
    offload_model_config.cache_config = config_type(**({"minimax_h3_adaln_offload": True} if explicit else {}))
    # A non-CPU construction context reproduces how the loader allocates the
    # model, without requiring a large checkpoint or a GPU in this CPU test.
    with torch.device("meta"):
        model = h3.MiniMaxH3DiTModel(offload_model_config)
    for name, parameter in model.named_parameters():
        assert parameter.device.type == ("cpu" if ".adaln_proj.linear." in name else "meta")
    assert model.adaln_cache.offload_weights
    assert model.adaln_cache.max_bytes > 0


@pytest.mark.parametrize("config_type", [dict, SimpleNamespace], ids=["mapping", "attributes"])
def test_adaln_offload_can_be_disabled_without_disabling_cache(offload_model_config, config_type):
    offload_model_config.cache_config = config_type(minimax_h3_adaln_offload=False)
    with torch.device("meta"):
        model = h3.MiniMaxH3DiTModel(offload_model_config)
    assert all(p.device.type == "meta" for p in model.parameters())
    assert not model.adaln_cache.offload_weights
    assert model.adaln_cache.max_bytes > 0


@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
@pytest.mark.parametrize("setting", ["module", "layer", "file_backed", "hsdp", "quantized", "non_cuda"])
def test_adaln_offload_preserves_incompatible_modes(offload_model_config, monkeypatch, setting, explicit):
    config = offload_model_config
    config.cache_config = {"minimax_h3_adaln_offload": True} if explicit else {}
    quant = None
    if setting in {"module", "layer"}:
        config.diffusion_offload_config = {"mode": setting, "components": ["dit"]}
    elif setting == "file_backed":
        config.additional_config = {"minimax_h3_file_backed_offload": True}
    elif setting == "hsdp":
        config.parallel_config.use_hsdp = True
    elif setting == "non_cuda":
        monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)
        monkeypatch.setattr(h3.current_omni_platform, "is_npu", lambda: False)
    else:
        quant = DiffusionMXFP4Config(mxfp4_recipe="mxfp4_c7")
    if explicit:
        with pytest.raises(ValueError, match="[Aa]da[Ll][Nn]|adaln"):
            h3.MiniMaxH3DiTModel(config, quant_config=quant)
    else:
        model = h3.MiniMaxH3DiTModel(config, quant_config=quant)
        assert not model.adaln_cache.offload_weights
        assert model.adaln_cache.max_bytes > 0


@pytest.mark.parametrize("value", ["true", None, 1])
def test_adaln_offload_requires_boolean(offload_model_config, value):
    offload_model_config.cache_config["minimax_h3_adaln_offload"] = value
    with pytest.raises(ValueError, match="minimax_h3_adaln_offload must be a boolean"):
        h3.MiniMaxH3DiTModel(offload_model_config)


def test_adaln_offload_keeps_text_encoder_offload_independent(offload_model_config):
    offload_model_config.cache_config = {}
    offload_model_config.diffusion_offload_config = {"mode": "module", "components": ["text_encoder"]}
    model = h3.MiniMaxH3DiTModel(offload_model_config)
    assert model.adaln_cache.offload_weights


@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (10, 0), (12, 0), (12, 1), None])
@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
def test_adaln_offload_default_is_limited_to_worker_sm120(offload_model_config, monkeypatch, capability, explicit):
    seen = []

    def get_capability(device_id):
        seen.append(device_id)
        return capability

    monkeypatch.setattr(h3.current_omni_platform, "get_device_capability", get_capability)
    offload_model_config.cache_config = {"minimax_h3_adaln_offload": True} if explicit else {}
    with torch.device("meta"):
        model = h3.MiniMaxH3DiTModel(offload_model_config)
    expected = explicit or capability == (12, 0)
    assert model.adaln_cache.offload_weights is expected
    assert seen == [3]
    assert model.blocks[0].adaln_proj.linear.weight.device.type == ("cpu" if expected else "meta")
    assert model.adaln_cache.max_bytes > 0


def test_disabling_adaln_cache_keeps_weights_resident_by_default(offload_model_config):
    offload_model_config.cache_config = {"minimax_h3_adaln_cache": False}
    model = h3.MiniMaxH3DiTModel(offload_model_config)
    assert not model.adaln_cache.offload_weights
    assert model.adaln_cache.max_bytes == 0


@pytest.mark.parametrize("config_type", [dict, SimpleNamespace], ids=["mapping", "attributes"])
@pytest.mark.parametrize("pipeline", ["MiniMaxH3ImagePipeline", "MiniMaxH3Pipeline", None])
def test_npu_adaln_offload_default_is_image_only(offload_model_config, monkeypatch, mocker, config_type, pipeline):
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(h3.current_omni_platform, "is_npu", lambda: True)
    capability = mocker.patch.object(h3.current_omni_platform, "get_device_capability")
    offload_model_config.model_class_name = pipeline
    offload_model_config.cache_config = config_type()
    with torch.device("meta"):
        model = h3.MiniMaxH3DiTModel(offload_model_config)
    enabled = pipeline == "MiniMaxH3ImagePipeline"
    assert model.adaln_cache.offload_weights is enabled
    assert model.blocks[0].adaln_proj.linear.weight.device.type == ("cpu" if enabled else "meta")
    capability.assert_not_called()


@pytest.mark.parametrize("setting", ["disabled", "cache_disabled", "module", "layer", "hsdp", "quantized"])
def test_npu_adaln_default_preserves_opt_out_and_incompatible_modes(offload_model_config, monkeypatch, setting):
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(h3.current_omni_platform, "is_npu", lambda: True)
    config = offload_model_config
    config.model_class_name = "MiniMaxH3ImagePipeline"
    config.cache_config = {}
    if setting == "disabled":
        config.cache_config["minimax_h3_adaln_offload"] = False
    elif setting == "cache_disabled":
        config.cache_config["minimax_h3_adaln_cache"] = False
    elif setting in {"module", "layer"}:
        config.diffusion_offload_config = {"mode": setting, "components": ["dit"]}
    elif setting == "file_backed":
        config.additional_config = {"minimax_h3_file_backed_offload": True}
    elif setting == "hsdp":
        config.parallel_config.use_hsdp = True
    quant = DiffusionMXFP4Config(mxfp4_recipe="mxfp4_c7") if setting == "quantized" else None
    with torch.device("meta"):
        model = h3.MiniMaxH3DiTModel(config, quant_config=quant)
    assert not model.adaln_cache.offload_weights


def test_optional_sidecar_seeds_runtime_projection(tmp_path, mocker):
    arch, weights, payload, _, path = _fixture(tmp_path)
    sidecar = _ready(arch, weights, path)
    runtime = MiniMaxH3RuntimeAdalnCache()
    name = "blocks.0.adaln_proj.linear"
    linear = torch.nn.Linear(arch.time_embed_dim, 18 * arch.hidden_size, dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.copy_(weights[name + ".weight"])
        linear.bias.copy_(weights[name + ".bias"])
        runtime.seed(sidecar, {name: linear})
        x = payload["time_embeddings"][1, :2].clone()
        runtime.prepare(x)
        compute = mocker.Mock(side_effect=lambda: linear(torch.nn.functional.silu(x).to(torch.bfloat16)))
        result = runtime.project(name, linear, x, compute)
        assert compute.call_count == 0
        assert torch.equal(result, compute())
        linear.weight.add_(1)
        runtime.project(name, linear, x, compute)
        assert compute.call_count == 2


def test_failed_seed_does_not_attach_sidecar(tmp_path):
    arch, weights, _, _, path = _fixture(tmp_path)
    sidecar = _ready(arch, weights, path)
    runtime = MiniMaxH3RuntimeAdalnCache()
    linear = torch.nn.Linear(arch.time_embed_dim, 18 * arch.hidden_size, dtype=torch.bfloat16)
    with torch.inference_mode():
        unversioned = torch.nn.Linear(arch.time_embed_dim, 2 * arch.hidden_size, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="Inference tensors do not track version counter"):
        runtime.seed(sidecar, {"blocks.0.adaln_proj.linear": linear, "final_layer.adaln_proj.linear": unversioned})

    assert runtime.sidecar is None
    assert runtime._sidecar_signatures == {}


@pytest.mark.parametrize("mode", MODES)
def test_sidecar_prepare_uses_one_fingerprint_without_tensor_scan(tmp_path, mocker, mode):
    import vllm_omni.diffusion.cache.exact_projection_cache as cache_module

    arch, weights, payload, manifest, path = _fixture(tmp_path, mode=mode, base_model=True)
    sidecar = _ready(arch, weights, path, manifest["model_variant"])
    runtime = MiniMaxH3RuntimeAdalnCache()
    name = "final_layer.adaln_proj.linear"
    linear = torch.nn.Linear(arch.time_embed_dim, 2 * arch.hidden_size, dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.copy_(weights[name + ".weight"])
        linear.bias.copy_(weights[name + ".bias"])
        runtime.seed(sidecar, {name: linear})
        count = int(payload["plan_lengths"][-1])
        embedding = payload["time_embeddings"][-1, :count].clone()
        expected = linear(torch.nn.functional.silu(embedding).to(torch.bfloat16))
        comparisons = mocker.spy(torch, "equal")
        fingerprint = mocker.spy(cache_module, "tensor_digest")
        compute = mocker.Mock(side_effect=AssertionError("matching sidecar must seed the projection"))

        runtime.prepare(embedding)
        actual = runtime.project(name, linear, embedding, compute)

        comparisons.assert_not_called()
        fingerprint.assert_called_once()
        assert torch.equal(actual, expected)
        compute.assert_not_called()


def test_sidecar_rechecks_numerical_environment_at_projection(tmp_path, mocker):
    arch, weights, payload, _, path = _fixture(tmp_path)
    sidecar = _ready(arch, weights, path)
    runtime = MiniMaxH3RuntimeAdalnCache()
    name = "final_layer.adaln_proj.linear"
    linear = torch.nn.Linear(arch.time_embed_dim, 2 * arch.hidden_size, dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.copy_(weights[name + ".weight"])
        linear.bias.copy_(weights[name + ".bias"])
        runtime.seed(sidecar, {name: linear})
        count = int(payload["plan_lengths"][-1])
        embedding = payload["time_embeddings"][-1, :count].clone()
        runtime.prepare(embedding)
        compute = mocker.Mock(side_effect=lambda: linear(torch.nn.functional.silu(embedding).to(torch.bfloat16)))
        precision = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("high" if precision == "highest" else "highest")
            actual = runtime.project(name, linear, embedding, compute)
            compute.assert_called_once()
            assert torch.equal(actual, compute())
        finally:
            torch.set_float32_matmul_precision(precision)


def test_builder_rejects_missing_or_duplicate_weights(tmp_path):
    arch, weights, _, manifest, _ = _fixture(tmp_path)
    for source in (list(weights.items())[:-1], [*weights.items(), next(iter(weights.items()))]):
        with pytest.raises(ValueError):
            build_cache(
                arch,
                source,
                contract=manifest["schedule"],
                model_variant="fl2va",
                adapter_sha256=None,
                device=torch.device("cpu"),
            )


def test_native_checkpoint_builder_cli(tmp_path, monkeypatch):
    from tools.minimax_h3.build_adaln_cache import main

    arch, weights, _, _, _ = _fixture(tmp_path)
    root = tmp_path / "transformer"
    root.mkdir()
    (root / "config.json").write_text(canonical_json(asdict(arch)))
    save_file(weights, str(root / "model.safetensors"))
    output = tmp_path / "cli.safetensors"
    argv = [
        "build_adaln_cache",
        "--transformer-path",
        str(root),
        "--output",
        str(output),
        "--model-variant",
        "fl2va",
        "--num-inference-steps",
        "4",
        "--device",
        "cpu",
    ]
    monkeypatch.setattr("sys.argv", argv)
    main()
    _ready(arch, weights, output)
    with pytest.raises(ValueError, match="overwrite"):
        main()


@pytest.mark.parametrize("base_model", [False, True], ids=["fasth3-four", "base-h3-50"])
def test_runtime_projection_matches_sidecar_using_actual_h3_forwards(tmp_path, monkeypatch, mocker, base_model):
    class Linear(torch.nn.Linear):
        def __init__(self, in_features, out_features, *, params_dtype, bias=True, **kwargs):
            super().__init__(in_features, out_features, bias=bias, dtype=params_dtype)

        def forward(self, x):
            return super().forward(x), None

    monkeypatch.setattr(h3, "ColumnParallelLinear", Linear)
    monkeypatch.setattr(h3, "RowParallelLinear", Linear)
    monkeypatch.setattr(blocks, "ColumnParallelLinear", Linear)
    arch, weights, payload, manifest, _ = _fixture(tmp_path, base_model=base_model)
    embedder = h3.MiniMaxH3TimeEmbedder(arch, prefix="time_embedder")
    runtime = MiniMaxH3RuntimeAdalnCache()
    proj = h3.MiniMaxH3AdalnProj(
        arch,
        18 * arch.hidden_size,
        None,
        expand_ratio=6,
        modality_num=3,
        prefix="blocks.0.adaln_proj",
        adaln_cache=runtime,
    )
    embedder.load_state_dict(
        {
            name.removeprefix("time_embedder."): value
            for name, value in weights.items()
            if name.startswith("time_embedder.")
        }
    )
    proj.load_state_dict(
        {
            name.removeprefix("blocks.0.adaln_proj."): value
            for name, value in weights.items()
            if name.startswith("blocks.0.adaln_proj.")
        }
    )
    calls = mocker.spy(proj.linear, "forward")
    with torch.no_grad():
        for _ in range(2):
            for i, plan in enumerate(timestep_plans(manifest["schedule"])):
                embedding = embedder(plan)
                assert torch.equal(embedding, payload["time_embeddings"][i, : len(plan)])
                runtime.prepare(embedding)
                actual = torch.stack(proj(embedding), dim=1).reshape(len(plan), -1)
                assert torch.equal(actual, payload["block_params"][i, : len(plan), 0])
    plan_count = len(timestep_plans(manifest["schedule"]))
    assert calls.call_count == plan_count and runtime.hits == plan_count


@pytest.mark.parametrize("enforce_eager", [False, True], ids=["compiled", "eager"])
@pytest.mark.parametrize(
    "key,mode",
    [("minimax_h3_adaln_cache_path", "t2va"), ("minimax_h3_ref_adaln_cache_path", "ref2va-mixed")],
)
def test_optional_sidecar_supports_eager_and_compiled_execution(tmp_path, mocker, enforce_eager, key, mode):
    import vllm_omni.diffusion.models.minimax_h3.adaln_cache as cache_module

    arch, _, _, manifest, path = _fixture(tmp_path, mode=mode)
    open_sidecar = mocker.spy(cache_module, "safe_open")
    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.od_config = SimpleNamespace(cache_config={key: str(path)}, enforce_eager=enforce_eager)
    transformer = SimpleNamespace(arch=arch, adaln_cache=MiniMaxH3RuntimeAdalnCache())

    pipeline._configure_adaln_sidecar(transformer, key, manifest["model_variant"], None, eligible=True)

    open_sidecar.assert_called_once()
    assert isinstance(transformer._adaln_sidecar_candidate, MiniMaxH3AdalnCache)
    assert transformer._adaln_sidecar_candidate.path == str(path)
    assert transformer.adaln_cache.max_bytes > 0


def test_corrupt_optional_sidecar_falls_back_without_rejecting_model(tmp_path):
    path = tmp_path / "truncated.safetensors"
    path.write_bytes(b"truncated")
    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.od_config = SimpleNamespace(cache_config={"cache": str(path)}, enforce_eager=True)
    transformer = SimpleNamespace(arch=h3.MiniMaxH3DiTArchConfig(), adaln_cache=MiniMaxH3RuntimeAdalnCache())
    pipeline._configure_adaln_sidecar(transformer, "cache", "fl2va", None, eligible=True)
    assert not hasattr(transformer, "_adaln_sidecar_candidate")


def test_prepare_host_key_skips_the_embedding_hash(mocker):
    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=1 << 20)
    digest = mocker.patch(
        "vllm_omni.diffusion.cache.exact_projection_cache.tensor_digest",
        side_effect=AssertionError("hashed the embedding"),
    )
    with torch.no_grad():
        cache.prepare(torch.zeros(2, 4), key="t0|1")
    assert cache._key == "t0|1"
    digest.assert_not_called()


def test_host_key_separates_timesteps_and_reuses_a_repeat(mocker):
    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=1 << 20)
    module = torch.nn.Linear(4, 2)
    embedding = torch.zeros(2, 4)
    compute = mocker.Mock(side_effect=lambda: torch.ones(2, 2))
    with torch.no_grad():
        for key in ("t0", "t1", "t0"):
            cache.prepare(embedding, key=key)
            cache.project("p", module, embedding, compute)
    assert compute.call_count == 2
    assert cache.hits == 1


def test_cache_hit_does_not_stage_offloaded_weights(monkeypatch, mocker):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import _FakeLinear

    monkeypatch.setattr(blocks, "ColumnParallelLinear", _FakeLinear)
    arch = h3.MiniMaxH3DiTArchConfig(hidden_size=8, time_embed_dim=4)
    out_features = 18 * arch.hidden_size
    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=1 << 20, offload_weights=True)
    proj = h3.MiniMaxH3AdalnProj(
        arch,
        out_features,
        None,
        expand_ratio=6,
        modality_num=3,
        prefix="blocks.0.adaln_proj",
        adaln_cache=cache,
    )
    embedding = torch.randn(2, arch.time_embed_dim)
    with torch.no_grad():
        cache.prepare(embedding)
    value = torch.arange(2 * out_features, dtype=torch.float32).view(2, out_features)
    entry = (cache._key, proj._cache_name, cache._numerical_settings(embedding.device.type))
    cache._entries[entry] = (cache._signature(proj.linear), value, value.numel() * value.element_size())
    cache._bytes = value.numel() * value.element_size()
    proj._weight_stager = mocker.Mock()
    stage = mocker.patch.object(proj, "_prepare_weight_stager", side_effect=AssertionError("staged on a cache hit"))

    with torch.no_grad():
        chunks = proj(embedding)
    assert cache.hits == 1
    stage.assert_not_called()
    assert torch.equal(chunks[0], value.view(6, 6 * arch.hidden_size)[:, : arch.hidden_size])


def test_first_stager_build_does_not_cost_a_second_projection(mocker):
    """The stager rebinds the weights, so it must exist before the entry is stored."""

    class Linear(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    arch = h3.MiniMaxH3DiTArchConfig(hidden_size=8, time_embed_dim=4)
    out_features = 18 * arch.hidden_size
    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=1 << 20, offload_weights=True)
    linear = Linear(arch.time_embed_dim, out_features, dtype=torch.bfloat16)
    mocker.patch.object(blocks, "ColumnParallelLinear", return_value=linear)
    proj = h3.MiniMaxH3AdalnProj(
        arch,
        out_features,
        None,
        expand_ratio=6,
        modality_num=3,
        prefix="blocks.0.adaln_proj",
        adaln_cache=cache,
    )

    def build_stager(device):
        if proj._weight_stager is None:
            linear.weight.data = linear.weight.data.clone()
            proj._weight_stager = mocker.Mock()

    mocker.patch.object(proj, "_prepare_weight_stager", side_effect=build_stager)
    calls = mocker.spy(linear, "forward")
    embedding = torch.randn(2, arch.time_embed_dim)

    with torch.no_grad():
        for _ in range(2):
            cache.prepare(embedding)
            proj(embedding)

    assert calls.call_count == 1
    assert (cache.misses, cache.hits) == (1, 1)


def test_adaln_cache_size_is_configurable(offload_model_config):
    offload_model_config.cache_config = {"minimax_h3_adaln_cache_mb": 512}
    with torch.device("meta"):
        model = h3.MiniMaxH3DiTModel(offload_model_config)
    assert model.adaln_cache.max_bytes == 512 * 1024**2


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_adaln_cache_size_must_be_a_nonnegative_int(offload_model_config, value):
    offload_model_config.cache_config = {"minimax_h3_adaln_cache_mb": value}
    with pytest.raises(ValueError, match="minimax_h3_adaln_cache_mb"):
        with torch.device("meta"):
            h3.MiniMaxH3DiTModel(offload_model_config)


def test_denoise_branch_names_the_timestep_values_for_the_cache():
    from vllm_omni.diffusion.models.minimax_h3.denoise_loop import MiniMaxH3DenoiseBranch

    branch = object.__new__(MiniMaxH3DenoiseBranch)
    branch.locked_audio_rows = None
    branch.device = torch.device("cpu")
    branch.timestep_groups_present = (0, 1, 2, 3, 4)
    branch.timestep_group_dev = torch.tensor([0, 0, 1, 2, 3])
    branch._upload = lambda host: host
    unique, inverse = branch.unique_step_timesteps(
        t_video=0.25,
        t_audio=0.5,
        imgvid_cond_timestep=0.999,
        audio_ref_cond_timestep=1.0,
    )
    assert getattr(unique, "_h3_host_key") == repr(torch.tensor([0.25, 0.5, 0.999, 1.0], dtype=torch.float32).tolist())
    assert inverse.tolist() == [0, 0, 0, 2, 1]


@torch.inference_mode()
def test_compiled_host_key_falls_back_for_unversioned_weights():
    model = object.__new__(h3.MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.adaln_cache = MiniMaxH3RuntimeAdalnCache(max_bytes=1 << 20, offload_weights=False)
    model.time_embedder = torch.nn.Linear(4, 4)
    unique = torch.zeros(2)
    unique._h3_host_key = ("host",)
    embedding = torch.zeros(2, 4)

    def uses_host_key(unique, embedding):
        return embedding.new_tensor(model._adaln_cache_key(unique, embedding) is not None)

    assert not uses_host_key(unique, embedding).item()
    assert not torch.compile(uses_host_key, backend="eager")(unique, embedding).item()


def test_host_key_falls_back_to_the_digest_under_time_embedder_hooks():
    """A hook can change t_emb without changing the timesteps or the weights."""
    model = object.__new__(h3.MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.adaln_cache = MiniMaxH3RuntimeAdalnCache(max_bytes=1 << 20, offload_weights=False)
    model.time_embedder = torch.nn.Linear(4, 4)
    unique = torch.zeros(2)
    unique._h3_host_key = ("host",)
    t_emb = torch.zeros(2, 4)

    key = model._adaln_cache_key(unique, t_emb)
    assert key is not None and key[0] == ("host",)

    handle = model.time_embedder.register_forward_pre_hook(lambda *_: None)
    try:
        assert model._adaln_cache_key(unique, t_emb) is None
    finally:
        handle.remove()


def test_host_key_falls_back_under_a_lora_wrapped_time_embedder_child():
    """LoRA state on a child module is invisible to the top-level signature."""
    from vllm.lora.layers import BaseLayerWithLoRA

    class _LoRA(BaseLayerWithLoRA):
        def __init__(self, base_layer):
            torch.nn.Module.__init__(self)
            self.base_layer = base_layer

    model = object.__new__(h3.MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.adaln_cache = MiniMaxH3RuntimeAdalnCache(max_bytes=1 << 20, offload_weights=False)
    model.time_embedder = torch.nn.Sequential(torch.nn.Linear(4, 4))
    unique = torch.zeros(2)
    unique._h3_host_key = ("host",)
    t_emb = torch.zeros(2, 4)

    assert model._adaln_cache_key(unique, t_emb) is not None

    model.time_embedder[0] = _LoRA(model.time_embedder[0])
    assert model._adaln_cache_key(unique, t_emb) is None


@pytest.mark.parametrize("config_type", [dict, SimpleNamespace], ids=["mapping", "attributes"])
def test_zero_cache_budget_disables_the_automatic_adaln_offload(offload_model_config, config_type):
    """Offload exists to feed the cache; a zero budget must not keep it on."""
    offload_model_config.cache_config = config_type(minimax_h3_adaln_cache_mb=0)
    with torch.device("meta"):
        model = h3.MiniMaxH3DiTModel(offload_model_config)
    assert not model.adaln_cache.offload_weights
    assert model.adaln_cache.max_bytes == 0


def test_prepare_keeps_the_digest_keyword_as_an_alias():
    """Callers written against the digest spelling keep working."""
    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=1 << 20, offload_weights=False)
    embedding = torch.zeros(2, 4)

    with torch.no_grad():
        cache.prepare(embedding, digest="digest-only")
        assert cache._key == "digest-only"

        cache.prepare(embedding, key="key-only")
        assert cache._key == "key-only"

        cache.prepare(embedding, key="key-wins", digest="digest-loses")
        assert cache._key == "key-wins"


@pytest.mark.parametrize(
    ("mode", "expected_device", "expected_dtype"),
    [
        ("device_same_dtype", "cpu", torch.bfloat16),
        ("device_dtype_cast", "cpu", torch.float32),
        ("meta", "meta", torch.bfloat16),
        ("cpu_dtype_cast", "cpu", torch.float32),
        ("cpu_same_dtype", "cpu", torch.bfloat16),
        ("empty_tensor", "cpu", torch.bfloat16),
    ],
)
def test_adaln_offload_keep_on_host_skips_full_device_move(monkeypatch, mode, expected_device, expected_dtype):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import _FakeLinear

    class _DeviceProbe:
        is_meta = False

        def __init__(self, dtype: torch.dtype) -> None:
            self.device = torch.device("cuda", 0)
            self.dtype = dtype

    monkeypatch.setattr(blocks, "ColumnParallelLinear", _FakeLinear)
    arch = h3.MiniMaxH3DiTArchConfig(hidden_size=8, time_embed_dim=4)
    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=1 << 20, offload_weights=True)
    proj = h3.MiniMaxH3AdalnProj(
        arch,
        18 * arch.hidden_size,
        None,
        expand_ratio=6,
        modality_num=3,
        prefix="blocks.0.adaln_proj",
        adaln_cache=cache,
    )
    weight_shape = (0, 4) if mode == "empty_tensor" else (18 * arch.hidden_size, 4)
    with torch.no_grad():
        proj.linear.weight = torch.nn.Parameter(torch.randn(weight_shape, dtype=torch.bfloat16))
    original_ptr = proj.linear.weight.data_ptr()
    seen_shapes: list[tuple[int, ...]] = []

    def fn(tensor: torch.Tensor):
        seen_shapes.append(tuple(tensor.shape))
        if mode == "device_same_dtype":
            assert tensor.numel() == 0
            return _DeviceProbe(tensor.dtype)
        if mode == "device_dtype_cast":
            assert tensor.numel() == 0
            return _DeviceProbe(torch.float32)
        if mode == "meta":
            return tensor.to("meta")
        if mode in {"cpu_same_dtype", "empty_tensor"}:
            return tensor
        return tensor.to(dtype=torch.float32)

    proj._apply(fn)
    assert proj.linear.weight.device.type == expected_device
    assert proj.linear.weight.dtype == expected_dtype
    if mode == "device_same_dtype":
        assert proj.linear.weight.data_ptr() == original_ptr
        assert seen_shapes and all(shape in {(0, 0), (0,)} for shape in seen_shapes)
    elif mode == "device_dtype_cast":
        assert seen_shapes and all(shape in {(0, 0), (0,)} for shape in seen_shapes)
    elif mode == "empty_tensor":
        assert tuple(proj.linear.weight.shape) == (0, 4)


def test_shared_adaln_stager_reuses_one_buffer_and_preserves_cache_signature(mocker):
    class Linear(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=1 << 20, offload_weights=True)
    device = torch.device("cpu")
    large_a = Linear(4, 144, dtype=torch.bfloat16)
    large_b = Linear(4, 144, dtype=torch.bfloat16)
    small = Linear(4, 16, dtype=torch.bfloat16)
    stagers = [blocks._SharedAdalnWeightStager(mod, device, cache) for mod in (large_a, large_b, small)]
    masters = [(mod.weight.data_ptr(), mod.weight._version, mod.weight.clone()) for mod in (large_a, large_b, small)]
    x = torch.randn(2, 4, dtype=torch.bfloat16)

    with torch.no_grad():
        expected = [mod(x)[0] for mod in (large_a, large_b, small)]
        stagers[0].load()
        assert stagers[0].loaded
        weight_buf = cache._staging_buffers["weight"]
        bias_buf = cache._staging_buffers["bias"]
        assert torch.equal(large_a(x)[0], expected[0])
        stagers[0].offload()
        assert not stagers[0].loaded

        stagers[1].load()
        assert cache._staging_buffers["weight"] is weight_buf
        assert cache._staging_buffers["bias"] is bias_buf
        assert torch.equal(large_b(x)[0], expected[1])
        stagers[1].offload()

        stagers[2].load()
        assert cache._staging_buffers["weight"] is weight_buf
        assert cache._staging_buffers["bias"] is bias_buf
        assert torch.equal(small(x)[0], expected[2])
        stagers[2].offload()

        for mod, (ptr, version, ref) in zip((large_a, large_b, small), masters, strict=True):
            assert mod.weight.data_ptr() == ptr
            assert mod.weight._version == version
            assert torch.equal(mod.weight, ref)

        large_a.weight.add_(0.25)
        updated_expected = large_a(x)[0]
        with torch.inference_mode():
            stagers[0].load()
            assert torch.equal(large_a(x)[0], updated_expected)
            stagers[0].offload()
        assert large_a.weight.data_ptr() == masters[0][0]
        assert not large_a.weight.is_inference()

        with torch.inference_mode():
            inf_mod = Linear(4, 16, dtype=torch.bfloat16)
            inf_ptr = inf_mod.weight.data_ptr()
            inf_ref = inf_mod(x)[0]
            inf_stager = blocks._SharedAdalnWeightStager(inf_mod, device, cache)
            inf_stager.load()
            assert torch.equal(inf_mod(x)[0], inf_ref)
            inf_stager.offload()
            assert inf_mod.weight.data_ptr() == inf_ptr
            assert inf_mod.weight.is_inference()

        original_stage = cache.stage_tensor
        oom_attempts = 0

        def stage_oom_once(slot, src, dev, **kwargs):
            nonlocal oom_attempts
            if slot == "weight" and oom_attempts == 0:
                oom_attempts += 1
                raise torch.OutOfMemoryError("transient oom")
            return original_stage(slot, src, dev, **kwargs)

        mocker.patch.object(cache, "stage_tensor", side_effect=stage_oom_once)
        stagers[0].load()
        assert oom_attempts == 1
        assert stagers[0].loaded
        stagers[0].offload()

        mocker.patch.object(
            cache,
            "stage_tensor",
            side_effect=lambda slot, src, dev, **kwargs: (
                (_ for _ in ()).throw(RuntimeError("oom"))
                if slot == "bias"
                else original_stage(slot, src, dev, **kwargs)
            ),
        )
        with pytest.raises(RuntimeError, match="oom"):
            stagers[0].load()
        assert not stagers[0].loaded
        assert large_a.weight.data_ptr() == masters[0][0]
        assert not cache._staging_buffers


@pytest.mark.parametrize(
    ("platform", "tp_size", "quant_kind", "allowed"),
    [
        ("npu", 1, "int8", True),
        ("npu", 2, "int8", False),
        ("npu", 2, "none", False),
        ("npu", 1, "int8_file_backed", False),
        ("cuda", 1, "fp8_ignored", True),
        ("cuda", 1, "fp8_final_only", True),
        ("cuda", 1, "fp8", False),
    ],
)
def test_adaln_offload_quantized_requires_unquantized_adaln_layers(
    offload_model_config, monkeypatch, platform, tp_size, quant_kind, allowed
):
    from vllm_omni.quantization.fp8_config import DiffusionFp8Config
    from vllm_omni.quantization.int8_config import DiffusionInt8Config

    config = offload_model_config
    config.model_class_name = "MiniMaxH3Pipeline"
    config.tf_model_config["hidden_size"] = 5376
    config.tf_model_config["adaln_out_features"] = 18 * 5376
    config.tf_model_config["final_adaln_out_features"] = 2 * 5376
    config.tf_model_config["num_attention_heads"] = 42
    config.tf_model_config["attention_head_dim"] = 128
    config.cache_config = {"minimax_h3_adaln_offload": True}
    if platform == "npu":
        config.diffusion_offload_config = {
            "mode": "layer",
            "components": ["dit"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}},
        }
    if quant_kind == "int8_file_backed":
        config.additional_config = {"minimax_h3_file_backed_offload": True}
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: platform == "cuda")
    monkeypatch.setattr(h3.current_omni_platform, "is_npu", lambda: platform == "npu")
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(blocks, "get_tensor_model_parallel_world_size", lambda: tp_size, raising=False)
    monkeypatch.setattr("vllm.distributed.get_tensor_model_parallel_world_size", lambda: tp_size)
    if quant_kind in {"int8", "int8_file_backed"}:
        quant = DiffusionInt8Config()
    elif quant_kind == "fp8_ignored":
        quant = DiffusionFp8Config(ignored_layers=["blocks.0.adaln_proj.linear"])
    elif quant_kind == "fp8_final_only":
        quant = DiffusionFp8Config(ignored_layers=["final_layer.adaln_proj.linear"])
    elif quant_kind == "none":
        quant = None
    else:
        quant = DiffusionFp8Config()

    if allowed:
        with torch.device("meta"):
            model = h3.MiniMaxH3DiTModel(config, quant_config=quant)
        assert model.adaln_cache.offload_weights
        final_only = quant_kind == "fp8_final_only"
        assert model.blocks[0].adaln_proj._offload_weights is (not final_only)
        assert model.blocks[0].adaln_proj.linear.weight.device.type == ("meta" if final_only else "cpu")
        assert model.final_layer.adaln_proj._offload_weights is final_only
        assert model.final_layer.adaln_proj.linear.weight.device.type == ("cpu" if final_only else "meta")
        if platform == "npu":
            assert model.independently_managed_offload_paths() == {"blocks.0.adaln_proj"}
    else:
        with pytest.raises(ValueError, match="[Aa]da[Ll][Nn]|unquantized"):
            h3.MiniMaxH3DiTModel(config, quant_config=quant)
