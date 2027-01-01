# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for SequentialOffloadBackend."""

import pytest
import torch
from torch import nn

from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.hooks import HookRegistry
from vllm_omni.diffusion.offloader import sequential_backend
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.diffusion.offloader.sequential_backend import (
    ModelLevelOffloadBackend,
    SequentialOffloadHook,
    apply_sequential_offload,
    remove_sequential_offload,
    sequential_offload_component,
    sequential_offload_staging_active,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.fixture
def accelerator_device() -> torch.device:
    """Fixture that provides accelerator device or skips test if unavailable."""
    if current_omni_platform.get_device_count() == 0:
        pytest.skip("Accelerator required for this test")
    return current_omni_platform.get_torch_device(0)


def _create_simple_module() -> nn.Module:
    class SimpleModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 20)

    return SimpleModule()


def _track_pin_memory_calls():
    tracker = {"called": False}
    original = torch.Tensor.pin_memory

    def mock(self):
        tracker["called"] = True
        return original(self)

    return tracker, mock


class _CustomPipeline(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enable_args: dict[str, object] | None = None
        self.disable_called = False

    def enable_omni_model_cpu_offload(self, **kwargs) -> None:
        self.enable_args = kwargs

    def disable_omni_model_cpu_offload(self) -> None:
        self.disable_called = True


def test_model_level_backend_delegates_to_custom_pipeline_offload() -> None:
    pipeline = _CustomPipeline()
    backend = ModelLevelOffloadBackend(
        OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL, pin_cpu_memory=False),
        torch.device("cpu"),
    )

    backend.enable(pipeline)

    assert backend.enabled is True
    assert pipeline.enable_args == {
        "device": torch.device("cpu"),
        "pin_memory": False,
        "use_hsdp": False,
    }

    backend.disable()

    assert backend.enabled is False
    assert pipeline.disable_called is True


def test_model_level_backend_passes_explicit_component_selection() -> None:
    pipeline = _CustomPipeline()
    backend = ModelLevelOffloadBackend(
        OffloadConfig(
            strategy=OffloadStrategy.MODEL_LEVEL,
            components=frozenset({"dit", "text_encoder"}),
        ),
        torch.device("cpu"),
    )

    backend.enable(pipeline)

    assert pipeline.enable_args is not None
    assert pipeline.enable_args["offload_components"] == frozenset({"dit", "text_encoder"})


def test_model_level_backend_rolls_back_partial_custom_enable() -> None:
    class CustomPipeline(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.disable_called = False

        def enable_omni_model_cpu_offload(self, **kwargs) -> None:
            del kwargs
            raise RuntimeError("injected custom enable failure")

        def disable_omni_model_cpu_offload(self) -> None:
            self.disable_called = True

    pipeline = CustomPipeline()
    backend = ModelLevelOffloadBackend(
        OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL),
        torch.device("cpu"),
    )

    with pytest.raises(RuntimeError, match="injected custom enable failure"):
        backend.enable(pipeline)

    assert pipeline.disable_called
    assert not backend.enabled


def test_sequential_offload_rolls_back_partial_hook_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    dit = _create_simple_module()
    encoder = _create_simple_module()
    original_register = HookRegistry.register_hook
    calls = 0

    def fail_second_registration(self, name, hook):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected registration failure")
        return original_register(self, name, hook)

    monkeypatch.setattr(HookRegistry, "register_hook", fail_second_registration)

    with pytest.raises(RuntimeError, match="injected registration failure"):
        apply_sequential_offload(
            dit_modules=[dit],
            encoder_modules=[encoder],
            device=torch.device("cpu"),
        )

    for module in (dit, encoder):
        registry = getattr(module, "_hook_registry", None)
        assert registry is None or registry.get_hook(SequentialOffloadHook._HOOK_NAME) is None


def test_model_level_disable_cleans_remaining_hooks_and_can_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = nn.Module()
    pipeline.transformer = _create_simple_module()
    pipeline.text_encoder = _create_simple_module()
    backend = ModelLevelOffloadBackend(
        OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL, pin_cpu_memory=False),
        torch.device("cpu"),
    )
    backend.enable(pipeline)

    original_remove = HookRegistry.remove_hook
    calls = 0

    def fail_first_removal(self, name):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("injected hook removal failure")
        original_remove(self, name)

    monkeypatch.setattr(HookRegistry, "remove_hook", fail_first_removal)

    with pytest.raises(RuntimeError, match="Failed to remove one or more sequential offload hooks"):
        backend.disable()

    assert backend.enabled
    assert backend._offload_modules == [pipeline.transformer, pipeline.text_encoder]
    assert pipeline.transformer._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME) is not None
    assert pipeline.text_encoder._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME) is None

    backend.disable()

    assert not backend.enabled
    assert not backend._offload_modules
    for module in (pipeline.transformer, pipeline.text_encoder):
        assert module._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME) is None


def test_sequential_offload_filters_cpu_eligible_components() -> None:
    dit = _create_simple_module()
    encoder = _create_simple_module()
    resident_stage = _create_simple_module()

    apply_sequential_offload(
        dit_modules=[dit],
        encoder_modules=[encoder, resident_stage],
        device=torch.device("cpu"),
        offload_dit_modules=[dit],
        offload_encoder_modules=[encoder],
    )

    dit_hook = dit._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    encoder_hook = encoder._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    resident_hook = resident_stage._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    assert dit_hook.offload_targets == [encoder]
    assert encoder_hook.offload_targets == [dit]
    assert encoder_hook.offload_after_context is True
    assert resident_hook.offload_targets == [dit]
    assert resident_hook.offload_after_context is False

    remove_sequential_offload([dit, encoder, resident_stage])


def test_move_params_handles_buffer_only_modules() -> None:
    module = nn.Module()
    module.register_buffer("state", torch.ones(2))

    # An indexed CPU device compares differently while remaining usable on
    # CPU-only test hosts, so the helper must inspect the buffer itself.
    moved = SequentialOffloadHook._move_params(module, torch.device("cpu:1"))

    assert moved
    assert module.state.device.type == "cpu"


def test_model_level_backend_keeps_declared_image_encoder_resident() -> None:
    class MixedEncoderPipeline(nn.Module):
        _offload_plan = OffloadPlan(
            encoder_component_types={
                "text_encoder": "text_encoder",
            }
        )

        def __init__(self) -> None:
            super().__init__()
            self.transformer = _create_simple_module()
            self.text_encoder = _create_simple_module()
            self.image_encoder = _create_simple_module()

    pipeline = MixedEncoderPipeline()
    backend = ModelLevelOffloadBackend(
        OffloadConfig(
            strategy=OffloadStrategy.MODEL_LEVEL,
            components=frozenset({"dit", "text_encoder"}),
        ),
        torch.device("cpu"),
    )

    backend.enable(pipeline)

    text_hook = pipeline.text_encoder._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    image_hook = pipeline.image_encoder._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    assert text_hook.offload_after_context is True
    assert image_hook.offload_after_context is False

    backend.disable()


@pytest.mark.parametrize(
    ("component", "attribute", "message"),
    [
        ("text_encoder", "text_encoder", "requires a DiT/transformer"),
        ("dit", "transformer", "requires an encoder execution stage"),
    ],
)
def test_component_selective_model_offload_requires_swap_counterpart(component, attribute, message) -> None:
    pipeline = nn.Module()
    setattr(pipeline, attribute, _create_simple_module())
    backend = ModelLevelOffloadBackend(
        OffloadConfig(
            strategy=OffloadStrategy.MODEL_LEVEL,
            components=frozenset({component}),
        ),
        torch.device("cpu"),
    )

    with pytest.raises(ValueError, match=message):
        backend.enable(pipeline)


@pytest.mark.parametrize("component", ["dit", "text_encoder", "both"])
@torch.inference_mode()
def test_immutable_offload_reuses_selected_cpu_storage(accelerator_device, component):
    pipeline = nn.Module()
    pipeline.transformer = nn.Linear(4, 4)
    pipeline.text_encoder = nn.Linear(4, 4)
    pipeline._offload_plan = OffloadPlan(immutable_component_paths=frozenset({"transformer", "text_encoder"}))
    selected = frozenset({"dit", "text_encoder"} if component == "both" else {component})
    backend = ModelLevelOffloadBackend(
        OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL, components=selected), accelerator_device
    )
    backend.enable(pipeline)
    x = torch.ones(1, 4, device=accelerator_device)
    try:
        for name, module, other in (
            ("dit", pipeline.transformer, pipeline.text_encoder),
            ("text_encoder", pipeline.text_encoder, pipeline.transformer),
        ):
            stager = SequentialOffloadHook._module_stager(module)
            if name not in selected:
                assert stager is None and module.weight.device == accelerator_device
                continue
            assert stager is not None and not stager.retain_device_storage
            other(x)
            master = module.weight.data_ptr()
            expected = module(x)
            for _ in range(2):
                other(x)
                assert module.weight.device.type == "cpu" and module.weight.data_ptr() == master
                assert not stager._device_storages
                torch.testing.assert_close(module(x), expected)
    finally:
        backend.disable()
    assert SequentialOffloadHook._module_stager(pipeline.transformer) is None
    assert SequentialOffloadHook._module_stager(pipeline.text_encoder) is None


@torch.inference_mode()
def test_undeclared_components_preserve_device_updates(accelerator_device):
    pipeline = nn.Module()
    pipeline.transformer = nn.Linear(4, 4)
    pipeline.text_encoder = nn.Linear(4, 4)
    pipeline.text_encoder.register_buffer("counter", torch.zeros(1))
    pipeline._offload_plan = OffloadPlan(immutable_component_paths=frozenset({"transformer"}))
    backend = ModelLevelOffloadBackend(OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL), accelerator_device)
    backend.enable(pipeline)
    try:
        assert SequentialOffloadHook._module_stager(pipeline.transformer) is not None
        encoder = pipeline.text_encoder
        assert SequentialOffloadHook._module_stager(encoder) is None
        x = torch.ones(1, 4, device=accelerator_device)
        encoder(x)
        encoder.weight.fill_(2)
        encoder.counter.add_(1)
        pipeline.transformer(x)
        assert encoder.weight.device.type == "cpu"
        encoder(x)
        assert torch.all(encoder.weight == 2) and encoder.counter.item() == 1
    finally:
        backend.disable()


@pytest.mark.parametrize(
    ("pin_memory", "pin_available", "hsdp"), [(False, True, False), (True, False, False), (True, True, True)]
)
def test_immutable_offload_falls_back_without_pinning_or_with_hsdp(monkeypatch, pin_memory, pin_available, hsdp):
    from vllm_omni.diffusion.offloader import sequential_backend

    monkeypatch.setattr(sequential_backend, "is_pin_memory_available", lambda: pin_available)
    pipeline = nn.Module()
    pipeline.transformer = nn.Linear(4, 4)
    pipeline.text_encoder = nn.Linear(4, 4)
    pipeline._offload_plan = OffloadPlan(immutable_component_paths=frozenset({"transformer", "text_encoder"}))
    config = OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL, pin_cpu_memory=pin_memory, use_hsdp=hsdp)
    backend = ModelLevelOffloadBackend(config, torch.device("cpu"))
    backend.enable(pipeline)
    try:
        assert SequentialOffloadHook._module_stager(pipeline.transformer) is None
        assert SequentialOffloadHook._module_stager(pipeline.text_encoder) is None
    finally:
        backend.disable()


@pytest.mark.parametrize(
    ("pin_memory", "pin_available", "hsdp", "xpu", "non_blocking"),
    [
        (False, True, False, False, True),
        (True, False, False, False, True),
        (False, True, True, False, False),
        (False, True, False, True, False),
    ],
    ids=["pin-disabled", "pin-unavailable", "hsdp", "xpu"],
)
def test_unpinned_swaps_preserve_transfer_policy(
    monkeypatch, mocker, pin_memory, pin_available, hsdp, xpu, non_blocking
):
    from vllm_omni.diffusion.offloader import sequential_backend

    dit = nn.Linear(4, 4, bias=False, device="meta")
    encoder = nn.Linear(4, 4)
    monkeypatch.setattr(sequential_backend, "is_pin_memory_available", lambda: pin_available)
    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: xpu)
    monkeypatch.setattr(current_omni_platform, "empty_cache", lambda: None)
    transfer = mocker.patch.object(torch.Tensor, "to", return_value=dit.weight.data)
    apply_sequential_offload(
        [dit], [encoder], torch.device("cpu"), pin_memory=pin_memory, use_hsdp=hsdp, offload_initial_dits=True
    )
    try:
        transfer.assert_called_once_with(torch.device("cpu"), non_blocking=non_blocking)
    finally:
        remove_sequential_offload([dit, encoder])


@pytest.mark.parametrize(
    ("fail_at", "error"),
    [(1, torch.OutOfMemoryError("out of memory")), (2, RuntimeError("aclrtMallocHost failed"))],
)
@torch.inference_mode()
def test_immutable_pin_failure_falls_back_for_all_swaps(monkeypatch, accelerator_device, fail_at, error):
    from vllm_omni.diffusion.offloader import sequential_backend

    pipeline = nn.Module()
    pipeline.transformer = nn.Linear(4, 4, bias=False)
    pipeline.text_encoder = nn.Linear(4, 4, bias=False).to(accelerator_device)
    modules = (pipeline.transformer, pipeline.text_encoder)
    pipeline._offload_plan = OffloadPlan(immutable_component_paths=frozenset({"transformer", "text_encoder"}))
    config = OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL)
    backend = ModelLevelOffloadBackend(config, accelerator_device)
    original = [module.weight.data_ptr() for module in modules]
    x = torch.ones(1, 4, device=accelerator_device)
    expected = [x @ module.weight.to(accelerator_device).T for module in modules]
    calls = 0

    def fail_pin(tensor):
        nonlocal calls
        calls += 1
        if calls >= fail_at:
            raise error
        return tensor.clone()

    monkeypatch.setattr(sequential_backend, "is_pin_memory_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "pin_memory", fail_pin)
    backend.enable(pipeline)
    try:
        assert config.pin_cpu_memory
        assert [module.weight.data_ptr() for module in modules] == original
        for module in modules:
            hook = module._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
            assert hook._stager is None and not hook.pin_memory
            assert hook.force_blocking_d2h
        for _ in range(2):
            torch.testing.assert_close(pipeline.transformer(x), expected[0])
            assert pipeline.text_encoder.weight.device.type == "cpu"
            assert not pipeline.text_encoder.weight.is_pinned()
            torch.testing.assert_close(pipeline.text_encoder(x), expected[1])
            assert pipeline.transformer.weight.device.type == "cpu"
            assert not pipeline.transformer.weight.is_pinned()
        assert calls == fail_at
    finally:
        backend.disable()


@pytest.mark.parametrize("persistent", [False, True])
def test_immutable_fallback_propagates_other_failures(monkeypatch, persistent):
    from tests.diffusion.offloader.helpers import patch_offload_runtime
    from vllm_omni.diffusion.offloader import sequential_backend

    patch_offload_runtime(monkeypatch, current_omni_platform)
    monkeypatch.setattr(sequential_backend, "is_pin_memory_available", lambda: True)
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: False)
    dit = nn.Linear(4, 4)
    encoder = nn.Linear(4, 4)
    error = torch.OutOfMemoryError("out of memory") if persistent else RuntimeError("unexpected pin error")

    def fail_pin(tensor):
        raise error

    monkeypatch.setattr(torch.Tensor, "pin_memory", fail_pin)
    with pytest.raises(type(error), match=str(error)):
        apply_sequential_offload(
            [dit], [encoder], torch.device("cpu"), immutable_modules=[dit, encoder], persistent_dit_staging=persistent
        )
    assert SequentialOffloadHook._module_stager(dit) is None


def test_persistent_dit_staging_reuses_fixed_device_storage(accelerator_device) -> None:
    dit = _create_simple_module().to(accelerator_device)
    encoder = _create_simple_module().to(accelerator_device)
    original_weight = dit.linear.weight.detach().clone()

    apply_sequential_offload(
        dit_modules=[dit],
        encoder_modules=[encoder],
        device=accelerator_device,
        pin_memory=False,
        persistent_dit_staging=True,
    )

    dit_hook = dit._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    encoder_hook = encoder._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    assert dit_hook._stager is not None
    assert sequential_offload_staging_active(dit)
    assert encoder_hook._stager is None  # encoders keep plain move semantics

    # Registration snapshots the CPU master and rebinds to it.
    assert dit.linear.weight.device.type == "cpu"

    dit_hook._to_gpu(dit)
    first_ptr = dit.linear.weight.data_ptr()
    assert dit.linear.weight.device == accelerator_device
    torch.testing.assert_close(dit.linear.weight.data, original_weight)
    retained_storage = dit_hook._stager._device_storages[0]
    retained_ptr = retained_storage.data_ptr()

    # Offload via a *different* module's hook (the cross-module swap path).
    # The module parameters move back to the CPU master, but the fixed device
    # storage stays allocated so CUDA-graph-captured weight pointers stay valid.
    encoder_hook._to_cpu(dit)
    assert dit.linear.weight.device.type == "cpu"
    assert dit_hook._stager._device_storages
    assert dit_hook._stager._device_storages[0].data_ptr() == retained_ptr
    dit_hook._to_gpu(dit)
    assert dit.linear.weight.data_ptr() == first_ptr
    torch.testing.assert_close(dit.linear.weight.data, original_weight)

    # A second offload/load cycle through the DiT hook itself stays put too.
    dit_hook._to_cpu(dit)
    dit_hook._to_gpu(dit)
    assert dit.linear.weight.data_ptr() == first_ptr

    remove_sequential_offload([dit, encoder])


def test_default_sequential_offload_releases_device_storage(accelerator_device) -> None:
    """Without persistent staging, offloading keeps plain move semantics."""
    dit = _create_simple_module().to(accelerator_device)
    encoder = _create_simple_module().to(accelerator_device)

    apply_sequential_offload(
        dit_modules=[dit],
        encoder_modules=[encoder],
        device=accelerator_device,
        pin_memory=False,
    )

    dit_hook = dit._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    assert dit_hook._stager is None  # no retained staging: GPU storage is freed on offload

    dit_hook._to_gpu(dit)
    assert dit.linear.weight.device == accelerator_device
    dit_hook._to_cpu(dit)
    assert dit.linear.weight.device.type == "cpu"
    assert all(parameter.device.type == "cpu" for parameter in dit.parameters())

    remove_sequential_offload([dit, encoder])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_model_level_cpu_master_reuses_host_storage(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, device_type: str
) -> None:
    """Exercise plan resolution and cross-module swaps across repeated forwards."""
    use_cuda = device_type == "cuda"
    if use_cuda and (current_omni_platform.get_device_count() == 0 or not current_omni_platform.is_cuda()):
        pytest.skip("CUDA required for real device staging")

    class DiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.eye(2).to(dtype), requires_grad=False)
            self.register_buffer("scale", torch.tensor(0.5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x @ self.weight.to(x.dtype)) * self.scale

    pipeline = nn.Module()
    pipeline.transformer = dit = DiT()
    pipeline.text_encoder = encoder = nn.Identity()
    pipeline._offload_plan = OffloadPlan(immutable_component_paths=frozenset({"transformer"}))
    cpu = torch.device("cpu")
    cuda = torch.device("cuda:0")
    compute_device = cuda if use_cuda else cpu
    x = torch.ones(1, 2, device=compute_device)
    expected = dit(x.cpu()).to(compute_device)
    if not use_cuda:
        patch_offload_runtime(monkeypatch, current_omni_platform, synchronize=True)
        monkeypatch.setattr(current_omni_platform, "get_free_memory", lambda: 0)
        monkeypatch.setattr(sequential_backend, "is_pin_memory_available", lambda: True)
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor.clone())
    backend = ModelLevelOffloadBackend(OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL), compute_device)
    backend.enable(pipeline)

    hook = dit._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    stager = hook._stager
    assert stager is not None
    assert not sequential_offload_staging_active(dit)
    weight = dit.weight
    master_ptr = weight.data_ptr()
    scale_ptr = dit.scale.data_ptr()

    for _ in range(2):
        torch.testing.assert_close(dit(x), expected, rtol=0, atol=0)
        assert stager.loaded
        assert weight.device == dit.scale.device == compute_device
        if not use_cuda:
            assert weight.data_ptr() != master_ptr
            assert dit.scale.data_ptr() != scale_ptr
        # A change to the staged copy must not be copied back into the CPU master.
        dit.scale.fill_(2.0)
        encoder(x)
        assert not stager.loaded
        assert not stager._device_storages
        assert dit.weight is weight
        assert weight.device == dit.scale.device == cpu
        assert weight.is_pinned() == use_cuda
        assert weight.data_ptr() == master_ptr
        assert dit.scale.data_ptr() == scale_ptr
        assert dit.scale.item() == 0.5

    backend.disable()
    assert dit._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME) is None


@pytest.mark.parametrize("resident_mib", [0, 1])
@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_model_level_encoder_cpu_master_preserves_mutable_buffers(
    monkeypatch: pytest.MonkeyPatch, device_type: str, resident_mib: int
) -> None:
    if device_type == "cuda" and (not current_omni_platform.is_cuda() or not current_omni_platform.get_device_count()):
        pytest.skip("CUDA required for real device staging")
    accelerator_device = torch.device(device_type)
    if device_type == "cpu":
        patch_offload_runtime(monkeypatch, current_omni_platform, synchronize=True)
        monkeypatch.setattr(current_omni_platform, "get_free_memory", lambda: 0)
        monkeypatch.setattr(sequential_backend, "is_pin_memory_available", lambda: True)
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor.clone())

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(2.0), requires_grad=False)
            self.register_buffer("counter", torch.tensor(0.0), persistent=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.counter.add_(1)
            return x * self.weight + self.counter

    pipeline = nn.Module()
    pipeline.text_encoder = encoder = Encoder()
    pipeline.transformer = nn.Identity()
    pipeline._offload_plan = OffloadPlan(
        immutable_component_paths=frozenset({"text_encoder"}), mutable_buffer_paths=frozenset({"text_encoder"})
    )
    backend = ModelLevelOffloadBackend(
        OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL, resident_mib_per_module=resident_mib), accelerator_device
    )
    backend.enable(pipeline)

    hook = encoder._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    assert hook._stager is not None
    master_ptr = encoder.weight.data_ptr()
    x = torch.ones((), device=accelerator_device)
    for counter in (1, 2):
        assert encoder(x).item() == 2 + counter
        pipeline.transformer(x)
        assert encoder.weight.device.type == encoder.counter.device.type == "cpu"
        assert encoder.counter.item() == counter
        assert encoder.weight.data_ptr() == master_ptr
        assert not hook._stager._device_storages
        assert len(hook._stager._resident_storages) == bool(resident_mib)

    backend.disable()


@pytest.mark.parametrize(
    ("decode_graphs", "expect_stager"),
    [(True, True), (False, False)],
)
def test_model_level_persistent_staging_gated_on_decode_graph(
    accelerator_device, decode_graphs: bool, expect_stager: bool
) -> None:
    """ModelLevelOffloadBackend only retains DiT staging for decode-graph models."""
    pipeline = nn.Module()
    pipeline.transformer = _create_simple_module()
    if decode_graphs:
        pipeline.transformer.enable_cuda_graph_decode = True
    pipeline.text_encoder = _create_simple_module()
    backend = ModelLevelOffloadBackend(
        OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL, pin_cpu_memory=False),
        accelerator_device,
    )
    backend.enable(pipeline)

    hook = pipeline.transformer._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    expected_stager = expect_stager and accelerator_device.type == "cuda"
    assert (hook._stager is not None) is expected_stager

    backend.disable()


def test_sequential_offload_can_begin_with_dit_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    dit = _create_simple_module()
    encoder = _create_simple_module()
    offloaded: list[nn.Module] = []
    monkeypatch.setattr(
        SequentialOffloadHook,
        "_to_cpu",
        lambda self, module: offloaded.append(module),
    )

    apply_sequential_offload(
        dit_modules=[dit],
        encoder_modules=[encoder],
        device=torch.device("cpu"),
        offload_initial_dits=True,
    )

    assert offloaded == [dit]
    remove_sequential_offload([dit, encoder])


def test_direct_component_activation_failure_still_offloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    component = _create_simple_module()
    apply_sequential_offload(
        dit_modules=[_create_simple_module()],
        encoder_modules=[component],
        device=torch.device("cpu"),
    )
    hook = component._hook_registry.get_hook(SequentialOffloadHook._HOOK_NAME)
    offloaded: list[nn.Module] = []

    def fail_activation(module: nn.Module) -> None:
        raise RuntimeError("activation failed")

    monkeypatch.setattr(hook, "pre_forward", fail_activation)
    monkeypatch.setattr(hook, "_to_cpu", lambda module: offloaded.append(module))

    with pytest.raises(RuntimeError, match="activation failed"):
        with sequential_offload_component(component):
            pass

    assert offloaded == [component]


class TestMoveParamsPinMemory:
    def test_dtensor_skips_pin_memory(self, accelerator_device, monkeypatch: pytest.MonkeyPatch):
        """DTensor should skip pin_memory to avoid RuntimeError."""
        module = _create_simple_module().to(accelerator_device)
        tracker, mock_pin = _track_pin_memory_calls()

        original_isinstance = isinstance

        def fake_isinstance(obj, cls):
            # torchada's Tensor.to() checks tuples such as
            # ``(str, torch.device)``.  Keep the DTensor probe compatible with
            # the normal isinstance contract instead of breaking those calls.
            if type(cls) is tuple:
                return any(fake_isinstance(obj, candidate) for candidate in cls)
            if getattr(cls, "__name__", None) == "DTensor":
                return True
            return original_isinstance(obj, cls)

        monkeypatch.setattr(torch.Tensor, "pin_memory", mock_pin)
        monkeypatch.setattr("builtins.isinstance", fake_isinstance)
        hook = SequentialOffloadHook(
            offload_targets=[],
            device=accelerator_device,
            pin_memory=True,
            use_hsdp=False,
        )
        hook._move_params(
            module,
            torch.device("cpu"),
            non_blocking=False,
            pin_memory=True,
        )
        assert not tracker["called"], "pin_memory should not be called for DTensor"

    def test_regular_tensor_is_pinned(self, accelerator_device):
        """Regular tensors remain pinned regardless of allocation strategy."""
        module = _create_simple_module().to(accelerator_device)

        hook = SequentialOffloadHook(
            offload_targets=[],
            device=accelerator_device,
            pin_memory=True,
            use_hsdp=False,
        )
        hook._move_params(
            module,
            torch.device("cpu"),
            non_blocking=False,
            pin_memory=True,
        )
        assert all(tensor.is_pinned() for tensor in module.parameters())

    def test_pin_memory_skipped_when_disabled(self, accelerator_device, monkeypatch: pytest.MonkeyPatch):
        """pin_memory should not be called when pin_memory=False."""
        module = _create_simple_module().to(accelerator_device)
        tracker, mock_pin = _track_pin_memory_calls()

        monkeypatch.setattr(torch.Tensor, "pin_memory", mock_pin)
        hook = SequentialOffloadHook(
            offload_targets=[],
            device=accelerator_device,
            pin_memory=False,
            use_hsdp=False,
        )
        hook._move_params(
            module,
            torch.device("cpu"),
            non_blocking=False,
            pin_memory=False,
        )
        assert not tracker["called"], "pin_memory should not be called when disabled"

    def test_pin_memory_skipped_for_non_cpu_target(self, accelerator_device, monkeypatch: pytest.MonkeyPatch):
        """pin_memory should not be called for non-CPU targets."""
        module = _create_simple_module().to("cpu")
        tracker, mock_pin = _track_pin_memory_calls()

        monkeypatch.setattr(torch.Tensor, "pin_memory", mock_pin)
        hook = SequentialOffloadHook(
            offload_targets=[],
            device=torch.device("cpu"),
            pin_memory=True,
            use_hsdp=False,
        )
        hook._move_params(module, accelerator_device, non_blocking=False, pin_memory=True)
        assert not tracker["called"], "pin_memory should not be called for non-CPU target"

    def test_host_built_module_is_pinned_on_first_offload(self, accelerator_device):
        """A module constructed on host starts pageable and must be pinned by the first offload."""
        module = _create_simple_module().to("cpu")
        assert not any(p.is_pinned() for p in module.parameters())

        moved = SequentialOffloadHook._move_params(module, torch.device("cpu"), pin_memory=True)

        assert moved
        assert all(t.is_pinned() for t in (*module.parameters(), *module.buffers()))
        assert not SequentialOffloadHook._move_params(module, torch.device("cpu"), pin_memory=True)

    def test_rocm_packs_host_built_module_on_first_offload(self, accelerator_device, monkeypatch: pytest.MonkeyPatch):
        """On ROCm a host-built module is packed into shared pinned slabs on its first offload."""
        monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: True)
        module = nn.Module()
        for index in range(3):
            module.register_buffer(f"state_{index}", torch.full((1_100_000,), index, dtype=torch.uint8))

        assert SequentialOffloadHook._move_params(module, torch.device("cpu"), pin_memory=True)

        buffers = list(module.buffers())
        assert all(buffer.is_pinned() for buffer in buffers)
        assert len({buffer.untyped_storage().data_ptr() for buffer in buffers}) == 1
        assert [buffer[0].item() for buffer in buffers] == [0, 1, 2]
        assert not SequentialOffloadHook._move_params(module, torch.device("cpu"), pin_memory=True)

    @pytest.mark.parametrize("rocm", [False, True], ids=["default", "rocm"])
    def test_host_module_stays_pageable_without_pin_support(self, monkeypatch: pytest.MonkeyPatch, rocm: bool):
        """Hosts without pinned memory must not try to re-pin a host-built module."""
        from vllm_omni.diffusion.offloader import sequential_backend

        module = _create_simple_module().to("cpu")
        tracker, mock_pin = _track_pin_memory_calls()
        monkeypatch.setattr(torch.Tensor, "pin_memory", mock_pin)
        monkeypatch.setattr(sequential_backend, "is_pin_memory_available", lambda: False)
        monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: rocm)

        assert not SequentialOffloadHook._move_params(module, torch.device("cpu"), pin_memory=True)
        assert not tracker["called"]
        assert not any(t.is_pinned() for t in (*module.parameters(), *module.buffers()))
