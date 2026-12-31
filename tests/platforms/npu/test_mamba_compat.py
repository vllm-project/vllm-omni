# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import builtins
from typing import Any

import pytest

from vllm_omni.platforms.npu.mamba_compat import _install_prefill_end_shim

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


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


def test_only_npu_platform_installs_mamba_compat(monkeypatch):
    from vllm_omni.platforms.interface import OmniPlatform
    from vllm_omni.platforms.npu import mamba_compat

    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.platform import NPUOmniPlatform

    calls = []
    monkeypatch.setattr(mamba_compat, "_install_ascend_mamba_prefill_end_compat", lambda: calls.append("prefill_end"))
    monkeypatch.setattr(mamba_compat, "apply_fast_gdn_state_index_patch", lambda: calls.append("fast_state_io"))
    OmniPlatform.prepare_stage_engine()
    assert calls == []
    NPUOmniPlatform.prepare_stage_engine()
    assert calls == ["prefill_end", "fast_state_io"]


def test_fast_gdn_state_index_patch_ignores_missing_vllm_ascend(monkeypatch):
    from vllm_omni.platforms.npu import mamba_compat

    original_import = builtins.__import__

    def import_module(name, *args, **kwargs):
        if name.startswith("vllm_ascend"):
            raise ImportError("no vllm_ascend")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", import_module)
        assert mamba_compat.apply_fast_gdn_state_index_patch() is False


def test_fast_gdn_state_index_patch_installs_idempotently_and_delegates_cpu(monkeypatch):
    import sys
    import types

    import torch

    from vllm_omni.platforms.npu import mamba_compat

    called: list[str] = []

    def orig_gather(state, indices, has_init, *, output_dtype=None):
        called.append("orig_gather")
        return state.index_select(0, indices)

    def orig_scatter(state, indices, source):
        called.append("orig_scatter")
        state.index_copy_(0, indices, source)

    state_index = types.ModuleType("vllm_ascend.ops.triton.mamba.state_index")
    vars(state_index).update(
        gather_ssm_states=orig_gather,
        scatter_ssm_states_=orig_scatter,
        _validate_gather_inputs=lambda *args, **kwargs: None,
        _validate_scatter_inputs=lambda *args, **kwargs: None,
    )

    gdn_mod = types.ModuleType("vllm_ascend.attention.gdn")
    vars(gdn_mod).update(gather_ssm_states=orig_gather, scatter_ssm_states_=orig_scatter)

    fake_modules = {
        "vllm_ascend": types.ModuleType("vllm_ascend"),
        "vllm_ascend.ops": types.ModuleType("vllm_ascend.ops"),
        "vllm_ascend.ops.triton": types.ModuleType("vllm_ascend.ops.triton"),
        "vllm_ascend.ops.triton.mamba": types.ModuleType("vllm_ascend.ops.triton.mamba"),
        "vllm_ascend.ops.triton.mamba.state_index": state_index,
        "vllm_ascend.attention": types.ModuleType("vllm_ascend.attention"),
        "vllm_ascend.attention.gdn": gdn_mod,
    }
    vars(fake_modules["vllm_ascend.ops.triton.mamba"])["state_index"] = state_index
    vars(fake_modules["vllm_ascend.attention"])["gdn"] = gdn_mod
    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    fake_triton_utils = types.SimpleNamespace(
        HAS_TRITON=True,
        triton=types.SimpleNamespace(
            jit=lambda fn: fn, next_power_of_2=lambda n: n, cdiv=lambda a, b: (a + b - 1) // b
        ),
        tl=types.SimpleNamespace(int64=int, constexpr=int),
    )
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", fake_triton_utils)

    assert mamba_compat.apply_fast_gdn_state_index_patch() is True
    assert state_index._omni_fast_state_io_installed is True
    installed_gather = state_index.gather_ssm_states
    installed_scatter = state_index.scatter_ssm_states_
    assert gdn_mod.gather_ssm_states is installed_gather
    assert gdn_mod.scatter_ssm_states_ is installed_scatter
    # Second call is idempotent and does not re-wrap.
    assert mamba_compat.apply_fast_gdn_state_index_patch() is True
    assert state_index.gather_ssm_states is installed_gather

    # Non-NPU tensors delegate directly to the original implementation.
    state = torch.arange(12, dtype=torch.float32).view(3, 4)
    idx = torch.tensor([2, 0], dtype=torch.long)
    out = installed_gather(state, idx, torch.tensor([True, True]))
    assert torch.equal(out, state.index_select(0, idx))
    installed_scatter(state, torch.tensor([1]), torch.full((1, 4), 9.0))
    assert torch.equal(state[1], torch.full((4,), 9.0))
    assert called == ["orig_gather", "orig_scatter"]
