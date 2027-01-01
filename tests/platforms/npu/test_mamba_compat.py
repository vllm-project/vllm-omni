# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import builtins
import math
from typing import Any

import pytest

from tests.helpers.mark import hardware_test
from vllm_omni.platforms.npu.mamba_compat import _install_prefill_end_shim

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
@pytest.mark.parametrize("error_type", [ImportError, RuntimeError])
def test_mamba_import_only_ignores_missing_dependencies(monkeypatch, error_type):
    from vllm_omni.platforms.npu import mamba_compat

    original_import = builtins.__import__
    error = error_type("Ascend allocator import failed")

    def import_module(name, *args, **kwargs):
        if name == "vllm_ascend.patch.platform.patch_mamba_manager":
            raise error
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", import_module)
        if error_type is ImportError:
            mamba_compat._install_ascend_mamba_prefill_end_compat()
        else:
            with pytest.raises(RuntimeError) as caught:
                mamba_compat._install_ascend_mamba_prefill_end_compat()
            assert caught.value is error


@pytest.mark.cpu
def test_prefill_end_shim_wraps_only_the_old_signature():
    class _Old:
        def get_num_blocks_to_allocate(self, num_tokens: int) -> int:
            return num_tokens

    class _Named:
        def get_num_blocks_to_allocate(self, num_tokens: int, prefill_end: int = 0) -> int:
            return num_tokens + prefill_end

    class _VarKeyword:
        def get_num_blocks_to_allocate(self, num_tokens: int, **kwargs: Any) -> int:
            return num_tokens + int(kwargs["prefill_end"])

    assert _install_prefill_end_shim(_Old) is True
    # The wrapper accepts the keyword the original method rejects.
    assert getattr(_Old(), "get_num_blocks_to_allocate")(4, prefill_end=7) == 4
    # A second install must not stack another wrapper around the one that already drops the argument.
    assert _install_prefill_end_shim(_Old) is False
    assert getattr(_Old(), "get_num_blocks_to_allocate")(4, prefill_end=7) == 4

    assert _install_prefill_end_shim(_Named) is False
    assert _Named().get_num_blocks_to_allocate(4, prefill_end=7) == 11

    assert _install_prefill_end_shim(_VarKeyword) is False
    assert _VarKeyword().get_num_blocks_to_allocate(4, prefill_end=7) == 11


@pytest.mark.cpu
def test_only_npu_platform_installs_mamba_compat(monkeypatch):
    from vllm_omni.platforms.interface import OmniPlatform
    from vllm_omni.platforms.npu import mamba_compat

    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.platform import NPUOmniPlatform

    calls: list[str] = []

    def _record_prefill() -> None:
        calls.append("prefill")

    def _record_gdn() -> bool:
        calls.append("gdn")
        return True

    monkeypatch.setattr(mamba_compat, "_install_ascend_mamba_prefill_end_compat", _record_prefill)
    monkeypatch.setattr(mamba_compat, "apply_fast_gdn_state_index_patch", _record_gdn)
    OmniPlatform.prepare_stage_engine()
    assert calls == []
    NPUOmniPlatform.prepare_stage_engine()
    assert calls == ["prefill", "gdn"]


@pytest.mark.cpu
def test_npu_platform_init_skips_gdn_state_index_patch(monkeypatch):
    pytest.importorskip("vllm_ascend")
    from vllm_ascend import utils as ascend_utils

    from vllm_omni.platforms.npu import _310p, ascend_warmup_patch, mamba_compat
    from vllm_omni.platforms.npu import platform as npu_platform_mod
    from vllm_omni.platforms.npu.models import (
        minicpmo_4_5_code2wav,
        qwen3_tts,
        qwen3_tts_tokenizer_v2,
    )
    from vllm_omni.platforms.npu.platform import NPUOmniPlatform

    calls: list[str] = []
    monkeypatch.setattr(ascend_utils, "adapt_patch", lambda **kwargs: None)
    monkeypatch.setattr(npu_platform_mod, "apply_contiguous_kv_patch", lambda: None)
    monkeypatch.setattr(minicpmo_4_5_code2wav, "apply_minicpmo_4_5_code2wav_patch", lambda: None)
    monkeypatch.setattr(qwen3_tts, "apply_qwen3_tts_code2wav_patch", lambda: None)
    monkeypatch.setattr(qwen3_tts_tokenizer_v2, "apply_qwen3_tts_tokenizer_v2_patch", lambda: None)
    monkeypatch.setattr(_310p, "apply_patches", lambda: None)
    monkeypatch.setattr(ascend_warmup_patch, "apply_ascend_warmup_patch", lambda: None)

    def _record_gdn() -> bool:
        calls.append("gdn")
        return True

    monkeypatch.setattr(mamba_compat, "apply_fast_gdn_state_index_patch", _record_gdn)

    # Platform construction must not touch GDN/Triton/fla_npu before MindIE-SD loads.
    NPUOmniPlatform()
    assert calls == []


@pytest.mark.cpu
def test_npu_v2_runner_mixin_installs_gdn_state_index_patch(monkeypatch):
    from vllm.v1.worker.gpu import model_runner as gpu_runner

    from tests.platforms.npu.test_npu_bound_kv_transfer_cpu import (
        _install_vllm_ascend_stubs,
        _load_isolated_npu_runner_module,
    )
    from vllm_omni.platforms.npu import mamba_compat

    _install_vllm_ascend_stubs(monkeypatch)
    monkeypatch.setattr(gpu_runner, "init_speculator", gpu_runner.init_speculator)
    npu_omni_model_runner = _load_isolated_npu_runner_module(monkeypatch)

    calls: list[str] = []

    def _record_gdn() -> bool:
        calls.append("gdn")
        return True

    monkeypatch.setattr(mamba_compat, "apply_fast_gdn_state_index_patch", _record_gdn)
    monkeypatch.setattr(npu_omni_model_runner, "_default_ascend_decode_graph_flag", lambda: None)
    monkeypatch.setattr(npu_omni_model_runner, "_install_pcp_partition_stub", lambda: None)
    monkeypatch.setattr(npu_omni_model_runner, "_install_v2_moe_comm_context", lambda: None)

    class _DummyBase:
        def __init__(self) -> None:
            calls.append("base_init")

    runner_cls = type("_DummyRunner", (npu_omni_model_runner.NPUOmniV2RunnerMixin, _DummyBase), {})
    runner_cls()
    assert calls == ["gdn", "base_init"]


def _install_fake_gdn_state_index_modules(monkeypatch, *, include_gdn: bool = True):
    import sys
    from types import ModuleType, SimpleNamespace

    import torch

    orig_calls: list[str] = []

    def orig_gather(state, indices, has_initial_state, *, output_dtype=None):
        orig_calls.append("gather")
        return torch.zeros((indices.numel(), *state.shape[1:]), dtype=output_dtype or state.dtype)

    def orig_scatter(state, indices, source):
        orig_calls.append("scatter")

    fake_state_index = ModuleType("vllm_ascend.ops.triton.mamba.state_index")
    fake_state_index.gather_ssm_states = orig_gather  # type: ignore[attr-defined]
    fake_state_index.scatter_ssm_states_ = orig_scatter  # type: ignore[attr-defined]
    fake_state_index._validate_gather_inputs = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_state_index._validate_scatter_inputs = lambda *a, **kw: None  # type: ignore[attr-defined]

    fake_gdn = ModuleType("vllm_ascend.attention.gdn")
    fake_gdn.gather_ssm_states = orig_gather  # type: ignore[attr-defined]
    fake_gdn.scatter_ssm_states_ = orig_scatter  # type: ignore[attr-defined]

    fake_triton_utils = ModuleType("vllm.triton_utils")
    fake_triton_utils.HAS_TRITON = True  # type: ignore[attr-defined]
    fake_triton_utils.tl = SimpleNamespace(int64=int, constexpr=int)  # type: ignore[attr-defined]
    fake_triton_utils.triton = SimpleNamespace(jit=lambda fn: fn)  # type: ignore[attr-defined]

    def _ensure_pkg(name: str) -> ModuleType:
        existing = sys.modules.get(name)
        if existing is not None:
            return existing
        pkg = ModuleType(name)
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, name, pkg)
        if "." in name:
            parent_name, child = name.rsplit(".", 1)
            parent = _ensure_pkg(parent_name)
            monkeypatch.setattr(parent, child, pkg, raising=False)
        return pkg

    modules: list[tuple[str, ModuleType]] = [
        ("vllm.triton_utils", fake_triton_utils),
        ("vllm_ascend.ops.triton.mamba.state_index", fake_state_index),
    ]
    if include_gdn:
        modules.append(("vllm_ascend.attention.gdn", fake_gdn))
    else:
        monkeypatch.delitem(sys.modules, "vllm_ascend.attention.gdn", raising=False)

    for name, mod in modules:
        parent_name, child = name.rsplit(".", 1)
        parent = _ensure_pkg(parent_name)
        monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setattr(parent, child, mod, raising=False)

    return fake_state_index, fake_gdn, orig_gather, orig_scatter, orig_calls


@pytest.mark.cpu
def test_apply_fast_gdn_state_index_patch_rebinds_and_delegates_non_npu(monkeypatch):
    import torch

    from vllm_omni.platforms.npu.mamba_compat import apply_fast_gdn_state_index_patch

    fake_state_index, fake_gdn, orig_gather, orig_scatter, orig_calls = _install_fake_gdn_state_index_modules(
        monkeypatch, include_gdn=True
    )

    assert apply_fast_gdn_state_index_patch() is True
    assert fake_state_index._omni_fast_state_io_installed is True  # type: ignore[attr-defined]
    assert fake_state_index._omni_orig_gather_ssm_states is orig_gather  # type: ignore[attr-defined]
    assert fake_state_index._omni_orig_scatter_ssm_states_ is orig_scatter  # type: ignore[attr-defined]
    assert fake_gdn.gather_ssm_states is fake_state_index.gather_ssm_states  # type: ignore[attr-defined]
    assert fake_gdn.scatter_ssm_states_ is fake_state_index.scatter_ssm_states_  # type: ignore[attr-defined]

    # Second call is a no-op and preserves the already-installed wrappers.
    installed_gather = fake_state_index.gather_ssm_states  # type: ignore[attr-defined]
    assert apply_fast_gdn_state_index_patch() is True
    assert fake_state_index.gather_ssm_states is installed_gather  # type: ignore[attr-defined]

    # Non-NPU tensors delegate cleanly to the original upstream functions.
    cpu_state = torch.zeros((2, 4), dtype=torch.float32)
    cpu_indices = torch.tensor([0], dtype=torch.int32)
    cpu_has_init = torch.tensor([True], dtype=torch.bool)
    fake_state_index.gather_ssm_states(cpu_state, cpu_indices, cpu_has_init)  # type: ignore[attr-defined]
    fake_state_index.scatter_ssm_states_(cpu_state, cpu_indices, torch.zeros((1, 4)))  # type: ignore[attr-defined]
    assert orig_calls == ["gather", "scatter"]


@pytest.mark.cpu
def test_apply_fast_gdn_state_index_patch_does_not_eagerly_import_gdn(monkeypatch):
    import sys

    from vllm_omni.platforms.npu.mamba_compat import apply_fast_gdn_state_index_patch

    fake_state_index, fake_gdn, orig_gather, orig_scatter, _ = _install_fake_gdn_state_index_modules(
        monkeypatch, include_gdn=False
    )

    original_import = builtins.__import__

    def _guarded_import(name, *args, **kwargs):
        if name == "vllm_ascend.attention.gdn" or name.startswith("fla_npu"):
            raise AssertionError(f"must not eagerly import {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    assert apply_fast_gdn_state_index_patch() is True
    assert "vllm_ascend.attention.gdn" not in sys.modules
    assert fake_state_index.gather_ssm_states is not orig_gather  # type: ignore[attr-defined]
    assert fake_state_index.scatter_ssm_states_ is not orig_scatter  # type: ignore[attr-defined]

    # If gdn was somehow loaded with stale bindings later, a repeated call rebinds it.
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.gdn", fake_gdn)
    assert apply_fast_gdn_state_index_patch() is True
    assert fake_gdn.gather_ssm_states is fake_state_index.gather_ssm_states  # type: ignore[attr-defined]
    assert fake_gdn.scatter_ssm_states_ is fake_state_index.scatter_ssm_states_  # type: ignore[attr-defined]


@pytest.mark.cpu
@pytest.mark.parametrize("flag", ["0", "false", "no", "off"])
def test_apply_fast_gdn_state_index_patch_respects_env_opt_out(monkeypatch, flag):
    from vllm_omni.platforms.npu.mamba_compat import (
        _FAST_GDN_STATE_INDEX_ENV,
        apply_fast_gdn_state_index_patch,
    )

    monkeypatch.setenv(_FAST_GDN_STATE_INDEX_ENV, flag)
    assert apply_fast_gdn_state_index_patch() is False


def _make_padded_state(
    num_states: int,
    state_shape: tuple[int, ...],
    padding: int,
    *,
    device: str,
    dtype: Any,
) -> tuple[Any, Any]:
    import torch

    row_size = math.prod(state_shape)
    state_stride = row_size + padding
    storage_size = (num_states - 1) * state_stride + row_size
    inner_strides: list[int] = []
    running_stride = 1
    for dim in reversed(state_shape):
        inner_strides.append(running_stride)
        running_stride *= dim
    inner_strides.reverse()

    storage = torch.full((storage_size,), -7.5, dtype=dtype, device=device)
    state = torch.as_strided(storage, size=(num_states, *state_shape), stride=(state_stride, *inner_strides))
    gen = torch.Generator(device="cpu").manual_seed(2136)
    state.copy_(torch.randn((num_states, *state_shape), generator=gen, dtype=torch.float32).to(dtype=dtype))
    return storage, state


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize(
    ("state_shape", "index_dtype", "padding", "output_dtype"),
    [
        ((1, 1, 1023), "int32", 13, None),
        ((1, 1, 1025), "int64", 13, "bfloat16"),
        ((16, 128, 128), "int32", 0, None),
        ((8, 128, 128), "int64", 19, "bfloat16"),
    ],
)
def test_fast_gdn_state_index_matches_upstream_on_npu(
    state_shape: tuple[int, ...],
    index_dtype: str,
    padding: int,
    output_dtype: str | None,
):
    import torch

    pytest.importorskip("torch_npu")
    pytest.importorskip("vllm_ascend")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")

    from vllm_ascend.ops.triton.mamba import state_index

    from vllm_omni.platforms.npu.mamba_compat import apply_fast_gdn_state_index_patch

    assert apply_fast_gdn_state_index_patch() is True
    orig_gather = state_index._omni_orig_gather_ssm_states
    orig_scatter = state_index._omni_orig_scatter_ssm_states_
    patched_gather = state_index.gather_ssm_states
    patched_scatter = state_index.scatter_ssm_states_

    idx_dtype = getattr(torch, index_dtype)
    out_dtype = getattr(torch, output_dtype) if output_dtype is not None else None

    num_states = 6
    orig_storage, orig_state = _make_padded_state(num_states, state_shape, padding, device="npu", dtype=torch.float32)
    patched_storage = orig_storage.clone()
    patched_state = torch.as_strided(patched_storage, size=orig_state.size(), stride=orig_state.stride())

    # Use strided (non-contiguous) indices and has_initial_state, plus mixed True/False rows.
    raw_indices = torch.tensor([4, 99, 1, 99, 5, 99, 2, 99], dtype=idx_dtype, device="npu")
    raw_has_init = torch.tensor([True, True, False, False, True, True, False, True], device="npu")
    indices = raw_indices[::2]
    has_initial_state = raw_has_init[::2]

    expected_gather = orig_gather(orig_state, indices, has_initial_state, output_dtype=out_dtype)
    actual_gather = patched_gather(patched_state, indices, has_initial_state, output_dtype=out_dtype)
    torch.testing.assert_close(actual_gather, expected_gather, rtol=0, atol=0)
    assert actual_gather.dtype == expected_gather.dtype

    # Masked rows with invalid/sentinel indices must zero-fill without reading state.
    sentinel_indices = torch.tensor([-1, 3, 99999], dtype=idx_dtype, device="npu")
    sentinel_has_init = torch.tensor([False, True, False], device="npu")
    expected_sentinel = orig_gather(orig_state, sentinel_indices, sentinel_has_init, output_dtype=out_dtype)
    actual_sentinel = patched_gather(patched_state, sentinel_indices, sentinel_has_init, output_dtype=out_dtype)
    torch.testing.assert_close(actual_sentinel, expected_sentinel, rtol=0, atol=0)

    # Empty indices must return an empty tensor of the expected shape and dtype without mutating state.
    empty_idx = torch.empty((0,), dtype=idx_dtype, device="npu")
    empty_init = torch.empty((0,), dtype=torch.bool, device="npu")
    expected_empty = orig_gather(orig_state, empty_idx, empty_init, output_dtype=out_dtype)
    actual_empty = patched_gather(patched_state, empty_idx, empty_init, output_dtype=out_dtype)
    assert actual_empty.shape == expected_empty.shape == (0, *state_shape)
    assert actual_empty.dtype == expected_empty.dtype

    # Scatter parity (including mixed source->state dtype, untouched slots 0/3, and untouched padding).
    gen = torch.Generator(device="cpu").manual_seed(7)
    src_dtype = out_dtype if out_dtype is not None else torch.float32
    source = torch.randn((indices.numel(), *state_shape), generator=gen, dtype=torch.float32).to(
        device="npu", dtype=src_dtype
    )
    orig_scatter(orig_state, indices, source)
    patched_scatter(patched_state, indices, source)
    torch.testing.assert_close(patched_storage, orig_storage, rtol=0, atol=0)

    # Empty scatter is a no-op.
    empty_src = torch.empty((0, *state_shape), dtype=src_dtype, device="npu")
    patched_scatter(patched_state, empty_idx, empty_src)
    torch.testing.assert_close(patched_storage, orig_storage, rtol=0, atol=0)

    # Upstream validators still reject non-contiguous inner dims and non-1D indices.
    non_contig_state = orig_state.transpose(-1, -2)
    if not non_contig_state[0].is_contiguous():
        with pytest.raises(ValueError, match="contiguous"):
            patched_gather(non_contig_state, indices, has_initial_state)
    with pytest.raises(ValueError, match="1D"):
        patched_gather(patched_state, indices.unsqueeze(0), has_initial_state)
