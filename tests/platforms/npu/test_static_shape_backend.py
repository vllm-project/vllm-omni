# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import enum
import importlib.util
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _repo_root() -> Path:
    marker = Path("vllm_omni") / "platforms" / "npu" / "attention"
    for parent in Path(__file__).resolve().parents:
        if (parent / marker).is_dir():
            return parent
    raise FileNotFoundError(f"could not locate repo root containing {marker}")


def _load_source_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_fake_module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: object) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


class _FakeCUDAGraphMode(enum.Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = 3
    FULL_AND_PIECEWISE = 4


class _FakeAscendAttentionState(enum.Enum):
    PrefillNoCache = 0
    DecodeOnly = 1
    ChunkedPrefill = 2


class _SilentLogger:
    def info(self, *_args: object, **_kwargs: object) -> None:
        return None

    def info_once(self, *_args: object, **_kwargs: object) -> None:
        return None


@dataclass
class _FakeModelConfig:
    max_model_len: int = 4096
    dtype: torch.dtype = torch.bfloat16


@dataclass
class _FakeCacheConfig:
    block_size: int = 128


@dataclass
class _FakeCompilationConfig:
    cudagraph_mode: _FakeCUDAGraphMode = _FakeCUDAGraphMode.FULL_DECODE_ONLY


@dataclass
class _FakeSchedulerConfig:
    max_num_seqs: int = 4


@dataclass
class _FakeSpeculativeConfig:
    num_speculative_tokens: int = 3


@dataclass
class _FakeVllmConfig:
    model_config: _FakeModelConfig = field(default_factory=_FakeModelConfig)
    cache_config: _FakeCacheConfig = field(default_factory=_FakeCacheConfig)
    compilation_config: _FakeCompilationConfig = field(default_factory=_FakeCompilationConfig)
    scheduler_config: _FakeSchedulerConfig = field(default_factory=_FakeSchedulerConfig)
    speculative_config: _FakeSpeculativeConfig | None = None


@dataclass
class _FakeCommonMetadata:
    seq_lens: torch.Tensor
    block_table_tensor: torch.Tensor
    max_seq_len: int


@dataclass
class _FakeAttnMetadata:
    attn_state: _FakeAscendAttentionState
    block_tables: torch.Tensor
    actual_seq_lengths_q: list[int]
    seq_lens_list: list[int]
    seq_lens_device: torch.Tensor | None = None
    causal: bool = True
    fia_inputs_persistent: bool = True
    static_shape_mask_recorded: bool = False
    static_shape_pse_recorded: bool = False
    static_shape_decode_step: bool = True
    talker_fused_frame: tuple[torch.Tensor, torch.Tensor, int] | None = None


@dataclass
class _FakeExtraCtx:
    is_draft_model: bool = False


@dataclass
class _FakeACLGraphEntry:
    aclgraph: object | None = None


@dataclass(frozen=True)
class _FakeBatchDescriptor:
    num_tokens: int


@dataclass
class _FakeForwardContext:
    batch_descriptor: _FakeBatchDescriptor
    cudagraph_runtime_mode: _FakeCUDAGraphMode


class _FakeBaseBuilder:
    def __init__(self, vllm_config: _FakeVllmConfig) -> None:
        self.vllm_config = vllm_config
        self.next_state = _FakeAscendAttentionState.DecodeOnly

    def build(self, *, common_attn_metadata: _FakeCommonMetadata) -> _FakeAttnMetadata:
        return _FakeAttnMetadata(
            attn_state=self.next_state,
            block_tables=common_attn_metadata.block_table_tensor,
            actual_seq_lengths_q=[1],
            seq_lens_list=[common_attn_metadata.max_seq_len],
        )


class _FakeBaseImpl:
    def __init__(self, vllm_config: _FakeVllmConfig) -> None:
        self.vllm_config = vllm_config
        self.num_heads = 4
        self.num_kv_heads = 2
        self.head_size = 64
        self.scale = 0.125
        self.sinks = None
        self.sliding_window = None

    def _get_fia_params(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: _FakeAttnMetadata,
        kv_cache: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, None]:
        return key, value, 128, attn_metadata.block_tables, None


class _FakeFiaOp:
    def __init__(self, record_out: Callable[..., None]) -> None:
        self.out = record_out


def _load_static_shape_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_a5: bool = False,
    workspace_requests: list[tuple[int, int]] | None = None,
    fia_calls: list[tuple[int, int, int, int]] | None = None,
    acl_wrapper_cls: type | None = None,
    forward_ctx: _FakeForwardContext | None = None,
) -> tuple[types.ModuleType, types.ModuleType]:
    ws_reqs = workspace_requests if workspace_requests is not None else []
    calls = fia_calls if fia_calls is not None else []

    def _get_max_workspace(
        *,
        query: torch.Tensor,
        pse_shift: torch.Tensor,
        **_kwargs: object,
    ) -> torch.Tensor:
        q_tokens = int(query.shape[0])
        q_len = int(pse_shift.shape[2])
        ws_reqs.append((q_tokens, q_len))
        return torch.empty(q_tokens * 100, dtype=torch.uint8)

    def _fia_out(
        *,
        workspace: torch.Tensor,
        out: list[torch.Tensor],
        query: torch.Tensor,
        pse_shift: torch.Tensor,
        **_kwargs: object,
    ) -> None:
        calls.append((int(query.shape[0]), int(pse_shift.shape[2]), int(workspace.numel()), id(workspace)))
        out[0].zero_()

    silent = _SilentLogger()
    _install_fake_module(monkeypatch, "vllm")
    _install_fake_module(monkeypatch, "vllm.config", CUDAGraphMode=_FakeCUDAGraphMode)
    _install_fake_module(monkeypatch, "vllm.logger", logger=silent, init_logger=lambda _name: silent)
    monitor_mod = _install_fake_module(monkeypatch, "vllm.compilation.monitor", cudagraph_capturing_enabled=False)
    _install_fake_module(monkeypatch, "vllm.compilation", monitor=monitor_mod)
    _install_fake_module(monkeypatch, "vllm.forward_context", get_forward_context=lambda: forward_ctx)
    _install_fake_module(
        monkeypatch,
        "torch_npu",
        _npu_fused_infer_attention_score_get_max_workspace=_get_max_workspace,
        npu_fused_infer_attention_score=_FakeFiaOp(_fia_out),
    )
    _install_fake_module(monkeypatch, "vllm_ascend")
    _install_fake_module(monkeypatch, "vllm_ascend.ascend_forward_context", _EXTRA_CTX=_FakeExtraCtx())
    _install_fake_module(monkeypatch, "vllm_ascend.attention")
    _install_fake_module(
        monkeypatch,
        "vllm_ascend.attention.attention_v1",
        SWA_INT_MAX=2147483647,
        AscendAttentionBackend=object,
        AscendAttentionBackendImpl=_FakeBaseImpl,
        AscendAttentionMetadataBuilder=_FakeBaseBuilder,
        AscendAttentionState=_FakeAscendAttentionState,
    )
    _install_fake_module(monkeypatch, "vllm_ascend.utils", is_950=lambda: is_a5)
    if acl_wrapper_cls is not None:
        acl_graph_mod = _install_fake_module(
            monkeypatch,
            "vllm_ascend.compilation.acl_graph",
            ACLGraphWrapper=acl_wrapper_cls,
        )
        _install_fake_module(monkeypatch, "vllm_ascend.compilation", acl_graph=acl_graph_mod)
    else:
        _install_fake_module(monkeypatch, "vllm_ascend.compilation")

    attn_dir = _repo_root() / "vllm_omni" / "platforms" / "npu" / "attention"
    decode_mod = _load_source_module("vllm_omni_test_static_shape_decode", attn_dir / "static_shape_decode.py")
    monkeypatch.setattr(decode_mod, "prewarm", lambda *_a, **_k: None)
    prefill_mod = _load_source_module("vllm_omni_test_static_shape_prefill", attn_dir / "static_shape_prefill.py")
    monkeypatch.setitem(sys.modules, "vllm_omni.platforms.npu.attention.static_shape_prefill", prefill_mod)

    _install_fake_module(monkeypatch, "vllm_omni")
    _install_fake_module(monkeypatch, "vllm_omni.platforms")
    _install_fake_module(monkeypatch, "vllm_omni.platforms.npu")
    pkg = _install_fake_module(
        monkeypatch,
        "vllm_omni.platforms.npu.attention",
        static_shape_decode=decode_mod,
        static_shape_prefill=prefill_mod,
    )
    pkg.__path__ = []

    backend_mod = _load_source_module("vllm_omni_test_static_shape_backend", attn_dir / "static_shape_backend.py")
    return decode_mod, backend_mod


def _build_impl_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    backend_mod: types.ModuleType,
    cfg: _FakeVllmConfig,
):
    real_device = torch.device
    with monkeypatch.context() as ctx:
        ctx.setattr(torch, "npu", types.ModuleType("torch_npu_ns"), raising=False)
        ctx.setattr(torch.npu, "current_device", lambda: 0, raising=False)
        ctx.setattr(
            torch,
            "device",
            lambda *a, **k: real_device("cpu") if a and a[0] == "npu" else real_device(*a, **k),
        )
        return backend_mod.OmniStaticShapeAttentionBackendImpl(cfg)


def test_graph_fia_workspace_cache_separates_query_lengths_and_shares_q_len_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_requests: list[tuple[int, int]] = []
    fia_calls: list[tuple[int, int, int, int]] = []
    decode_mod, backend_mod = _load_static_shape_modules(
        monkeypatch,
        is_a5=False,
        workspace_requests=workspace_requests,
        fia_calls=fia_calls,
    )
    cfg = _FakeVllmConfig(speculative_config=_FakeSpeculativeConfig(num_speculative_tokens=3))
    impl = _build_impl_on_cpu(monkeypatch, backend_mod, cfg)
    decode_mod.set_runtime_bucket(512)

    key = torch.zeros(4, 128, 2, 64, dtype=torch.bfloat16)
    value = torch.zeros(4, 128, 2, 64, dtype=torch.bfloat16)
    block_table = torch.zeros(4, 4, dtype=torch.int32)
    seq_lens = torch.tensor([16, 20, 10, 12], dtype=torch.int32)

    def _run_full_graph(rows: int, q_len: int) -> None:
        num_tokens = rows * q_len
        state = _FakeAscendAttentionState.DecodeOnly if q_len == 1 else _FakeAscendAttentionState.ChunkedPrefill
        meta = _FakeAttnMetadata(
            attn_state=state,
            block_tables=block_table[:rows],
            actual_seq_lengths_q=[(i + 1) * q_len for i in range(rows)],
            seq_lens_list=[int(v) for v in seq_lens[:rows].tolist()],
            seq_lens_device=seq_lens[:rows],
        )
        impl.full_graph_fia(
            torch.zeros(num_tokens, 4, 64, dtype=torch.bfloat16),
            key,
            value,
            meta,
            torch.empty(num_tokens, 4, 64, dtype=torch.bfloat16),
        )

    _run_full_graph(rows=2, q_len=1)
    _run_full_graph(rows=2, q_len=4)
    _run_full_graph(rows=2, q_len=4)

    bias_q1 = torch.zeros(2, 4, 1, 512, dtype=torch.bfloat16)
    lse_q1 = torch.empty(1, dtype=torch.bfloat16)
    meta_fused = _FakeAttnMetadata(
        attn_state=_FakeAscendAttentionState.DecodeOnly,
        block_tables=block_table[:2],
        actual_seq_lengths_q=[1, 2],
        seq_lens_list=[16, 20],
        talker_fused_frame=(bias_q1, lse_q1, 512),
    )
    impl.forward_impl(
        torch.zeros(2, 4, 64, dtype=torch.bfloat16),
        key,
        value,
        None,
        meta_fused,
        torch.empty(2, 4, 64, dtype=torch.bfloat16),
    )

    _run_full_graph(rows=1, q_len=4)
    _run_full_graph(rows=4, q_len=1)

    assert workspace_requests == [(2, 1), (8, 4), (4, 4), (4, 1)]
    assert [(tok, ql, sz) for tok, ql, sz, _ in fia_calls] == [
        (2, 1, 200),
        (8, 4, 800),
        (8, 4, 800),
        (2, 1, 200),
        (4, 4, 400),
        (4, 1, 400),
    ]
    ws_ids = [ws_id for _, _, _, ws_id in fia_calls]
    assert ws_ids[0] != ws_ids[1]
    assert ws_ids[1] == ws_ids[2]
    assert ws_ids[0] == ws_ids[3]
    assert ws_ids[4] != ws_ids[5]


def test_ascend_950_clears_builder_buckets_and_preserves_ordinary_acl_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = {"replayed": 0, "eager": 0}
    desc = _FakeBatchDescriptor(num_tokens=1)
    uncaptured_desc = _FakeBatchDescriptor(num_tokens=3)
    fwd_ctx = _FakeForwardContext(
        batch_descriptor=desc,
        cudagraph_runtime_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY,
    )

    class _FakeACLGraphWrapper:
        def __init__(self) -> None:
            self.runtime_mode = _FakeCUDAGraphMode.FULL_DECODE_ONLY
            self.enable_enpu = False
            self.concrete_aclgraph_entries: dict[_FakeBatchDescriptor, _FakeACLGraphEntry] = {
                desc: _FakeACLGraphEntry(aclgraph=object())
            }

        def runnable(self, *_args: object, **_kwargs: object) -> str:
            counts["eager"] += 1
            return "eager"

        def __call__(self, *_args: object, **_kwargs: object) -> str:
            entry = self.concrete_aclgraph_entries.get(fwd_ctx.batch_descriptor)
            assert entry is not None and entry.aclgraph is not None
            counts["replayed"] += 1
            return "replayed"

    orig_call = _FakeACLGraphWrapper.__call__
    decode_mod, backend_mod = _load_static_shape_modules(
        monkeypatch,
        is_a5=True,
        acl_wrapper_cls=_FakeACLGraphWrapper,
        forward_ctx=fwd_ctx,
    )
    decode_mod.install_into_ascend_aclgraph()
    assert _FakeACLGraphWrapper.__call__ is not orig_call
    assert getattr(_FakeACLGraphWrapper, "_omni_static_shape_call", False) is True

    prefill_mod = backend_mod.static_shape_prefill
    prefill_mod.mark_captured(16)

    cfg = _FakeVllmConfig(compilation_config=_FakeCompilationConfig(cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY))
    builder = backend_mod.OmniStaticShapeMetadataBuilder(cfg)
    impl = backend_mod.OmniStaticShapeAttentionBackendImpl(cfg)

    assert impl._omni_capacity == 0
    assert builder._omni_buckets == ()

    common = _FakeCommonMetadata(
        seq_lens=torch.tensor([1024], dtype=torch.int32),
        block_table_tensor=torch.zeros(1, 32, dtype=torch.int32),
        max_seq_len=1024,
    )
    meta_decode = builder.build(common_attn_metadata=common)
    assert decode_mod.current_capacity() is None
    assert getattr(meta_decode, "static_shape_prefill_bucket", None) is None

    builder.next_state = _FakeAscendAttentionState.ChunkedPrefill
    meta_chunked = builder.build(common_attn_metadata=common)
    assert decode_mod.current_capacity() is None
    assert getattr(meta_chunked, "static_shape_prefill_bucket", None) is None

    wrapper = _FakeACLGraphWrapper()
    assert wrapper() == "replayed"
    assert counts == {"replayed": 1, "eager": 0}

    fwd_ctx.batch_descriptor = uncaptured_desc
    assert wrapper() == "eager"
    assert counts == {"replayed": 1, "eager": 1}

    fwd_ctx.batch_descriptor = desc
    decode_mod.set_runtime_bucket(4096)
    assert wrapper() == "eager"
    assert counts == {"replayed": 1, "eager": 2}
    decode_mod.set_runtime_bucket(None)


def test_non_950_builder_bucket_selection_respects_graph_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    decode_mod, backend_mod = _load_static_shape_modules(monkeypatch, is_a5=False)

    cfg_full = _FakeVllmConfig(
        compilation_config=_FakeCompilationConfig(cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY)
    )
    builder_full = backend_mod.OmniStaticShapeMetadataBuilder(cfg_full)
    assert builder_full._omni_buckets == (512, 4096)

    common_short = _FakeCommonMetadata(
        seq_lens=torch.tensor([120], dtype=torch.int32),
        block_table_tensor=torch.zeros(1, 32, dtype=torch.int32),
        max_seq_len=120,
    )
    builder_full.build(common_attn_metadata=common_short)
    assert decode_mod.current_capacity() == 512

    common_long = _FakeCommonMetadata(
        seq_lens=torch.tensor([1024], dtype=torch.int32),
        block_table_tensor=torch.zeros(1, 32, dtype=torch.int32),
        max_seq_len=1024,
    )
    builder_full.build(common_attn_metadata=common_long)
    assert decode_mod.current_capacity() == 4096

    cfg_piecewise = _FakeVllmConfig(
        compilation_config=_FakeCompilationConfig(cudagraph_mode=_FakeCUDAGraphMode.PIECEWISE)
    )
    builder_piecewise = backend_mod.OmniStaticShapeMetadataBuilder(cfg_piecewise)
    assert builder_piecewise._omni_buckets == ()
    builder_piecewise.build(common_attn_metadata=common_short)
    assert decode_mod.current_capacity() is None
