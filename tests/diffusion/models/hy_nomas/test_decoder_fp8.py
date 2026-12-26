# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import threading
from types import SimpleNamespace

import pytest
import torch
import vllm.envs as vllm_envs
from safetensors.torch import save_file
from vllm.model_executor.kernels import linear as linear_kernels
from vllm.model_executor.kernels.linear.scaled_mm import Fp8BlockScaledMMLinearKernel
from vllm.model_executor.layers.fusion import quant_activation
from vllm.platforms import current_platform

from vllm_omni.diffusion.models.hy_nomas.decoder import (
    PixelUMMArchitecture,
    PixelUMMDecoder,
    _ensure_block_fp8_kernel,
    _strict_fp8_quant_scheme,
)
from vllm_omni.diffusion.models.hy_nomas.decoder_fp8 import validate_fp8_checkpoint

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class DummyBlockKernel(Fp8BlockScaledMMLinearKernel):
    @classmethod
    def is_supported(cls, compute_capability=None):
        return True, None

    def apply_block_scaled_mm(self, a, b, a_scale, b_scale):
        raise NotImplementedError


def _make_fp8_method(kernel, use_marlin=True):
    return SimpleNamespace(
        fp8_linear=kernel,
        use_marlin=use_marlin,
        activation_quant_key="activation",
        weight_quant_key="weight",
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )


@pytest.mark.parametrize("initial", [False, True, None], ids=["false", "true", "missing"])
@pytest.mark.parametrize("failure", [False, True], ids=["success", "exception"])
def test_strict_fp8_quant_scheme_restores_override(monkeypatch, initial, failure):
    if initial is None:
        monkeypatch.delitem(vllm_envs.__dict__, "VLLM_STRICT_QUANT_SCHEME", raising=False)
    else:
        monkeypatch.setitem(vllm_envs.__dict__, "VLLM_STRICT_QUANT_SCHEME", initial)
    before = (
        "VLLM_STRICT_QUANT_SCHEME" in vllm_envs.__dict__,
        vllm_envs.__dict__.get("VLLM_STRICT_QUANT_SCHEME"),
    )

    if failure:
        with pytest.raises(RuntimeError, match="injected"):
            with _strict_fp8_quant_scheme():
                assert vllm_envs.VLLM_STRICT_QUANT_SCHEME is True
                raise RuntimeError("injected")
    else:
        with _strict_fp8_quant_scheme():
            assert vllm_envs.VLLM_STRICT_QUANT_SCHEME is True

    after = (
        "VLLM_STRICT_QUANT_SCHEME" in vllm_envs.__dict__,
        vllm_envs.__dict__.get("VLLM_STRICT_QUANT_SCHEME"),
    )
    assert after == before


def test_strict_fp8_quant_scheme_is_reentrant(monkeypatch):
    monkeypatch.delitem(vllm_envs.__dict__, "VLLM_STRICT_QUANT_SCHEME", raising=False)
    with _strict_fp8_quant_scheme():
        assert vllm_envs.VLLM_STRICT_QUANT_SCHEME is True
        with _strict_fp8_quant_scheme():
            assert vllm_envs.VLLM_STRICT_QUANT_SCHEME is True
        assert vllm_envs.VLLM_STRICT_QUANT_SCHEME is True
    assert "VLLM_STRICT_QUANT_SCHEME" not in vllm_envs.__dict__


def test_ensure_block_fp8_kernel_keeps_block_kernel(monkeypatch):
    module = torch.nn.Linear(128, 128, bias=False)
    existing = object.__new__(DummyBlockKernel)
    method = _make_fp8_method(existing)
    monkeypatch.setattr(linear_kernels, "init_fp8_linear_kernel", lambda **_: pytest.fail("unexpected init"))
    monkeypatch.setattr(quant_activation, "expose_input_quant_key", lambda *_: pytest.fail("unexpected expose"))

    _ensure_block_fp8_kernel(module, method)

    assert method.fp8_linear is existing


def test_ensure_block_fp8_kernel_initializes_block_kernel(monkeypatch):
    module = torch.nn.Linear(128, 128, bias=False)
    method = _make_fp8_method(object())
    replacement = object.__new__(DummyBlockKernel)
    calls = []
    exposed = []

    def fake_init(**kwargs):
        assert vllm_envs.VLLM_STRICT_QUANT_SCHEME is True
        calls.append(kwargs)
        return replacement

    monkeypatch.delitem(vllm_envs.__dict__, "VLLM_STRICT_QUANT_SCHEME", raising=False)
    monkeypatch.setattr(linear_kernels, "init_fp8_linear_kernel", fake_init)
    monkeypatch.setattr(quant_activation, "expose_input_quant_key", lambda *args: exposed.append(args))

    _ensure_block_fp8_kernel(module, method)

    assert calls == [
        {
            "activation_quant_key": "activation",
            "weight_quant_key": "weight",
            "input_dtype": torch.bfloat16,
            "out_dtype": torch.bfloat16,
            "weight_shape": (128, 128),
            "module_name": "SimpleNamespace",
        }
    ]
    assert method.fp8_linear is replacement
    assert method.use_marlin is False
    assert exposed == [(module, replacement)]
    assert "VLLM_STRICT_QUANT_SCHEME" not in vllm_envs.__dict__


@pytest.mark.parametrize("failure", ["raises", "non_block"])
def test_ensure_block_fp8_kernel_rejects_unavailable_kernel(monkeypatch, failure):
    module = torch.nn.Linear(128, 128, bias=False)
    method = _make_fp8_method(object(), use_marlin=True)

    def fake_init(**_):
        assert vllm_envs.VLLM_STRICT_QUANT_SCHEME is True
        if failure == "raises":
            raise ValueError("backend marlin rejected")
        return object()

    monkeypatch.delitem(vllm_envs.__dict__, "VLLM_STRICT_QUANT_SCHEME", raising=False)
    monkeypatch.setattr(linear_kernels, "init_fp8_linear_kernel", fake_init)
    monkeypatch.setattr(quant_activation, "expose_input_quant_key", lambda *_: pytest.fail("unexpected expose"))

    with pytest.raises(ValueError, match="PixelUMM requires block-FP8 compute"):
        _ensure_block_fp8_kernel(module, method)

    assert "VLLM_STRICT_QUANT_SCHEME" not in vllm_envs.__dict__


def test_ensure_block_fp8_kernel_serializes_concurrent_initialization(monkeypatch):
    module_one = torch.nn.Linear(128, 128, bias=False)
    module_two = torch.nn.Linear(128, 128, bias=False)
    method_one = _make_fp8_method(object())
    method_two = _make_fp8_method(object())
    replacement = object.__new__(DummyBlockKernel)
    entered_first = threading.Event()
    allow_first_exit = threading.Event()
    second_ready = threading.Event()
    second_entered = threading.Event()
    counter_lock = threading.Lock()
    active = 0
    max_active = 0
    calls = 0
    errors = {}

    def fake_init(**_):
        nonlocal active, max_active, calls
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
            call_number = calls
            calls += 1
        try:
            assert vllm_envs.VLLM_STRICT_QUANT_SCHEME is True
            if call_number == 0:
                entered_first.set()
                assert allow_first_exit.wait(timeout=5)
                assert vllm_envs.VLLM_STRICT_QUANT_SCHEME is True
                raise ValueError("first initialization failed")
            second_entered.set()
            assert vllm_envs.VLLM_STRICT_QUANT_SCHEME is True
            return replacement
        finally:
            with counter_lock:
                active -= 1

    def first_worker():
        try:
            _ensure_block_fp8_kernel(module_one, method_one)
        except Exception as exc:
            errors["first"] = exc

    def second_worker():
        second_ready.set()
        try:
            _ensure_block_fp8_kernel(module_two, method_two)
        except Exception as exc:
            errors["second"] = exc

    monkeypatch.delitem(vllm_envs.__dict__, "VLLM_STRICT_QUANT_SCHEME", raising=False)
    monkeypatch.setattr(linear_kernels, "init_fp8_linear_kernel", fake_init)
    monkeypatch.setattr(quant_activation, "expose_input_quant_key", lambda *_: None)

    first = threading.Thread(target=first_worker, daemon=True)
    second = threading.Thread(target=second_worker, daemon=True)
    first.start()
    second_started = False
    try:
        assert entered_first.wait(timeout=5)
        second.start()
        second_started = True
        assert second_ready.wait(timeout=5)
        assert not second_entered.wait(timeout=0.05)
    finally:
        allow_first_exit.set()
        first.join(timeout=5)
        if second_started:
            second.join(timeout=5)

    assert not first.is_alive()
    assert not second.is_alive()
    assert max_active == 1
    assert isinstance(errors.get("first"), ValueError)
    assert "no supported block-FP8 kernel" in str(errors["first"])
    assert "second" not in errors
    assert calls == 2
    assert second_entered.is_set()
    assert method_two.fp8_linear is replacement
    assert method_two.use_marlin is False
    assert "VLLM_STRICT_QUANT_SCHEME" not in vllm_envs.__dict__


def test_fp8_requires_native_compute(tmp_path, monkeypatch):
    monkeypatch.setattr(current_platform, "supports_fp8", lambda: False)
    with pytest.raises(ValueError, match="native FP8 hardware"):
        PixelUMMDecoder(fp8_checkpoint=tmp_path / "checkpoint.safetensors")


@pytest.fixture
def checkpoint():
    arch = PixelUMMArchitecture(hidden_size=256, intermediate_size=512, num_layers=1, num_heads=2, num_kv_heads=1)
    projections = {
        "attn.q_proj": (256, 256),
        "attn.o_proj": (256, 256),
        "mlp.gate_proj": (512, 256),
        "mlp.up_proj": (512, 256),
        "mlp.down_proj": (256, 512),
    }
    state = {
        f"decoder.layers.0.attn.{kv}_proj.weight": torch.zeros(128, 256, dtype=torch.bfloat16) for kv in ("k", "v")
    }
    manifest = []
    for name, (n, k) in projections.items():
        prefix = f"decoder.layers.0.{name}"
        manifest.append(prefix + ".weight")
        state[prefix + ".fp8_weight"] = torch.zeros(n, k, dtype=torch.float8_e4m3fn)
        state[prefix + ".fp8_scale"] = torch.ones(n // 128, k // 128, dtype=torch.float32)
    metadata = {
        "format": "pixelumm_fp8_bf16_single_v1",
        "quantized_layers": "5",
        "block_size": "128",
        "scale_dtype": "float32",
        "weight_dtype": "float8_e4m3fn",
        "quantized_source_keys": json.dumps(manifest),
    }
    return arch, state, metadata


@pytest.mark.parametrize("error", [None, "block_size", "manifest", "shape", "dtype", "missing", "bf16_duplicate", "kv"])
def test_serialized_decoder_format(tmp_path, checkpoint, error):
    arch, state, metadata = checkpoint
    prefix = "decoder.layers.0.attn.q_proj."
    if error == "block_size":
        metadata["block_size"] = "64"
    elif error == "manifest":
        names = json.loads(metadata["quantized_source_keys"])
        metadata["quantized_source_keys"] = json.dumps(names + names[:1])
    elif error == "shape":
        state[prefix + "fp8_scale"] = torch.ones(4)
    elif error == "dtype":
        state[prefix + "fp8_scale"] = state[prefix + "fp8_scale"].bfloat16()
    elif error == "missing":
        del state[prefix + "fp8_weight"]
    elif error == "bf16_duplicate":
        state[prefix + "weight"] = torch.ones(256, 256, dtype=torch.bfloat16)
    elif error == "kv":
        state["decoder.layers.0.attn.k_proj.weight"] = torch.ones(128, 256)
    path = tmp_path / "weights.safetensors"
    save_file(state, str(path), metadata=metadata)
    if error:
        with pytest.raises(ValueError, match="PixelUMM FP8"):
            validate_fp8_checkpoint(path, arch)
    else:
        validate_fp8_checkpoint(path, arch)
