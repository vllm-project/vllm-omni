# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from vllm_omni.attention import fish_kvcache_attn, fish_kvcache_backend, fish_kvcache_triton

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeImpl:
    dcp_world_size = 1
    alibi_slopes = None
    sliding_window = None
    scale = 1.0

    def __init__(self):
        self.original_calls = 0

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        del layer, query, key, value, kv_cache, attn_metadata, output_scale, output_block_scale
        self.original_calls += 1
        output.fill_(2)
        return output


class _FakeAttentionLayer:
    def __init__(self):
        self.impl = _FakeImpl()


class _FakeSelfAttn:
    def __init__(self):
        self.attn = _FakeAttentionLayer()


class _FakeLayer:
    def __init__(self):
        self.self_attn = _FakeSelfAttn()


class _FakeModel:
    def __init__(self):
        self.layers = [_FakeLayer()]


_DEFAULT_UPPER_BOUND = object()


def _metadata(
    *,
    batch_size: int = 2,
    num_actual_tokens: int | None = None,
    max_query_len: int = 1,
    max_seq_len: int = 128,
    use_cascade: bool = False,
    seq_lens_cpu_upper_bound: torch.Tensor | None | object = _DEFAULT_UPPER_BOUND,
    seq_lens: torch.Tensor | None = None,
):
    if num_actual_tokens is None:
        num_actual_tokens = batch_size
    if seq_lens is None:
        seq_lens = torch.ones((batch_size,), dtype=torch.int32)
    if seq_lens_cpu_upper_bound is _DEFAULT_UPPER_BOUND and max_query_len == 1:
        seq_lens_cpu_upper_bound = seq_lens.detach().cpu()
    elif seq_lens_cpu_upper_bound is _DEFAULT_UPPER_BOUND:
        seq_lens_cpu_upper_bound = None
    return type(
        "Metadata",
        (),
        {
            "use_cascade": use_cascade,
            "num_actual_tokens": num_actual_tokens,
            "block_table": torch.zeros((batch_size, 8), dtype=torch.int32),
            "seq_lens": seq_lens,
            "seq_lens_cpu_upper_bound": seq_lens_cpu_upper_bound,
            "max_query_len": max_query_len,
            "max_seq_len": max_seq_len,
        },
    )()


def _decode_kv_cache(
    *,
    num_blocks: int = 8,
    block_size: int = 16,
    num_kv_heads: int = 8,
    head_size: int = 128,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    # vLLM >=0.23.0 KV cache layout: (num_blocks, num_kv_heads, block_size,
    # 2*head_size) with K and V packed in the last dimension.
    return torch.zeros((num_blocks, num_kv_heads, block_size, 2 * head_size), dtype=dtype)


def test_fish_kvcache_enabled_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_FISH_KVCACHE_ATTN", raising=False)

    assert fish_kvcache_attn.is_fish_kvcache_attn_enabled()
    assert fish_kvcache_backend._fish_kvcache_enabled()
    assert not fish_kvcache_attn.is_fish_kvcache_attn_required()


def test_fish_kvcache_fast_path_is_unavailable_off_cuda(monkeypatch):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(
        fish_kvcache_attn, "_triton_backend", lambda: pytest.fail("Triton backend must not load off CUDA")
    )

    assert not fish_kvcache_attn.is_available()


@pytest.mark.parametrize("value", ["", "1", "true", "yes", "on", "required"])
def test_fish_kvcache_enabled_values_are_consistent(monkeypatch, value):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", value)
    assert fish_kvcache_attn.is_fish_kvcache_attn_enabled()
    assert fish_kvcache_backend._fish_kvcache_enabled()
    assert fish_kvcache_attn.is_fish_kvcache_attn_required() is (value == "required")


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "disabled", "disable"])
def test_fish_kvcache_disabled_values_are_consistent(monkeypatch, value):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", value)

    assert not fish_kvcache_attn.is_fish_kvcache_attn_enabled()
    assert not fish_kvcache_backend._fish_kvcache_enabled()
    assert not fish_kvcache_attn.is_fish_kvcache_attn_required()


@pytest.mark.parametrize("sliding_window", [None, (-1, -1)])
def test_fish_kvcache_attn_guard_accepts_decode_only_shape(monkeypatch, sliding_window):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_attn, "is_available", lambda: True)

    assert fish_kvcache_attn.can_use_fish_kvcache_attn(
        query=torch.empty((4, 32, 128), dtype=torch.float16),
        key_cache=torch.empty((8, 16, 8, 128), dtype=torch.float16),
        value_cache=torch.empty((8, 16, 8, 128), dtype=torch.float16),
        block_table=torch.zeros((4, 8), dtype=torch.int32),
        seq_lens=torch.ones((4,), dtype=torch.int32),
        max_query_len=1,
        max_seq_len=128,
        dcp_world_size=1,
        use_cascade=False,
        alibi_slopes=None,
        sliding_window=sliding_window,
    )


def test_fish_kvcache_attn_guard_rejects_unsupported_block_size(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_attn, "is_available", lambda: True)

    assert not fish_kvcache_attn.can_use_fish_kvcache_attn(
        query=torch.empty((4, 32, 128), dtype=torch.float16),
        key_cache=torch.empty((8, 32, 8, 128), dtype=torch.float16),
        value_cache=torch.empty((8, 32, 8, 128), dtype=torch.float16),
        block_table=torch.zeros((4, 8), dtype=torch.int32),
        seq_lens=torch.ones((4,), dtype=torch.int32),
        max_query_len=1,
        max_seq_len=128,
        dcp_world_size=1,
        use_cascade=False,
        alibi_slopes=None,
        sliding_window=None,
    )


def test_fish_kvcache_attn_guard_rejects_non_dense_head_dimension(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_attn, "is_available", lambda: True)
    key_cache = torch.empty((8, 16, 8, 256), dtype=torch.float16)[..., ::2]
    value_cache = torch.empty((8, 16, 8, 256), dtype=torch.float16)[..., ::2]

    assert key_cache.stride(-1) == 2
    assert not fish_kvcache_attn.can_use_fish_kvcache_attn(
        query=torch.empty((4, 32, 128), dtype=torch.float16),
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=torch.zeros((4, 8), dtype=torch.int32),
        seq_lens=torch.ones((4,), dtype=torch.int32),
        max_query_len=1,
        max_seq_len=128,
        dcp_world_size=1,
        use_cascade=False,
        alibi_slopes=None,
        sliding_window=None,
    )


@pytest.mark.parametrize("release_metadata", [False, True])
def test_fish_kvcache_backend_wraps_only_model_instance(monkeypatch, release_metadata):
    fish_kvcache_backend.reset_fish_kvcache_attn_stats()
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)
    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", lambda **_: True)

    hits = []

    def fake_decode(query, key_cache, value_cache, block_table, seq_lens, out, *, scale, max_seq_len):
        del key_cache, value_cache, block_table, seq_lens, scale, max_seq_len
        hits.append(tuple(query.shape))
        out.fill_(1)
        return out

    monkeypatch.setattr(fish_kvcache_backend, "fish_decode_kvcache_attn", fake_decode)

    model = _FakeModel()
    other_impl = _FakeImpl()

    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1
    assert not hasattr(other_impl, "_fish_kvcache_attn_installed")

    metadata = _metadata()
    if release_metadata:
        from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

        metadata = FlashAttentionMetadata(
            num_actual_tokens=metadata.num_actual_tokens,
            max_query_len=metadata.max_query_len,
            query_start_loc=torch.arange(3, dtype=torch.int32),
            max_seq_len=metadata.max_seq_len,
            seq_lens=metadata.seq_lens,
            block_table=metadata.block_table,
            slot_mapping=torch.arange(2, dtype=torch.int64),
        )
        metadata.seq_lens_cpu_upper_bound = metadata.seq_lens
    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    result = model.layers[0].self_attn.attn.impl.forward(
        None,
        query,
        None,
        None,
        kv_cache,
        metadata,
        output,
    )

    assert result is output
    assert hits == [(2, 32, 128)]
    assert model.layers[0].self_attn.attn.impl.original_calls == 0
    assert torch.equal(output, torch.ones_like(output))
    assert fish_kvcache_backend.get_fish_kvcache_attn_stats()["small_hit_count"] == 1


def _vllm_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size, dtype=torch.float16):
    # Source of truth for the paged KV cache layout the backend must unpack.
    # vLLM 0.29 removed AttentionBackend.get_kv_cache_shape; the per-layer shape
    # now comes from the spec, with the content dim expressed in bytes.
    from vllm.v1.kv_cache_interface import AttentionSpec, compute_layer_kv_cache_shape_bytes

    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
    )
    num_pages, num_heads, num_states, content_bytes = compute_layer_kv_cache_shape_bytes(spec, num_blocks)
    return (num_pages, num_heads, num_states, content_bytes // dtype.itemsize)


def test_fish_kvcache_backend_unbinds_kv_on_vllm_cache_layout(monkeypatch):
    # vLLM >=0.23.0 lays out the KV cache as (num_blocks, num_kv_heads,
    # block_size, 2*head_size) with K and V packed in the last dimension.
    # The backend must split on the content dim so each of key/value comes
    # back as the 4-D (num_blocks, block_size, num_kv_heads, head_size)
    # tensor the decode kernel expects.
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)
    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", lambda **_: True)

    num_blocks, block_size, num_kv_heads, head_size = 8, 16, 8, 128
    cache_shape = _vllm_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size)
    # Upstream now returns a 4-D packed shape: (B, H, N, 2*D).
    assert cache_shape == (num_blocks, num_kv_heads, block_size, 2 * head_size)

    captured = {}

    def fake_decode(query, key_cache, value_cache, block_table, seq_lens, out, *, scale, max_seq_len):
        del query, block_table, seq_lens, scale, max_seq_len
        captured["key"] = tuple(key_cache.shape)
        captured["value"] = tuple(value_cache.shape)
        out.fill_(1)
        return out

    monkeypatch.setattr(fish_kvcache_backend, "fish_decode_kvcache_attn", fake_decode)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, head_size), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = torch.zeros(cache_shape, dtype=torch.float16)

    model.layers[0].self_attn.attn.impl.forward(None, query, None, None, kv_cache, _metadata(), output)

    expected = (num_blocks, block_size, num_kv_heads, head_size)
    assert captured["key"] == expected
    assert captured["value"] == expected


def test_fish_kvcache_vllm_strided_cache_hits_fast_path(monkeypatch):
    # Backend-level regression with the real vLLM cache layout and guard.
    # transpose(1, 2) + split produces non-contiguous K/V views, so the Triton
    # kernel must consume their strides directly without materializing copies.
    fish_kvcache_backend.reset_fish_kvcache_attn_stats()
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)
    monkeypatch.setattr(fish_kvcache_attn, "is_available", lambda: True)

    num_blocks, block_size, num_kv_heads, head_size = 8, 16, 8, 128
    cache_shape = _vllm_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size)

    decode_calls = []

    def fake_decode(query, key_cache, value_cache, block_table, seq_lens, out, *, scale, max_seq_len):
        del query, block_table, seq_lens, scale, max_seq_len
        decode_calls.append((key_cache.stride(), value_cache.stride()))
        out.fill_(1)
        return out

    monkeypatch.setattr(fish_kvcache_backend, "fish_decode_kvcache_attn", fake_decode)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, head_size), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = torch.zeros(cache_shape, dtype=torch.float16)

    # Root cause record: transpose(1, 2) + split gives the right 4-D shape but
    # a non-contiguous view with K/V packed in the same backing allocation.
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head_size, dim=-1)
    assert tuple(key_cache.shape) == (num_blocks, block_size, num_kv_heads, head_size)
    assert not key_cache.is_contiguous()
    assert value_cache.storage_offset() == head_size

    result = model.layers[0].self_attn.attn.impl.forward(None, query, None, None, kv_cache, _metadata(), output)

    assert result is output
    assert decode_calls == [(key_cache.stride(), value_cache.stride())]
    assert model.layers[0].self_attn.attn.impl.original_calls == 0
    assert torch.equal(output, torch.ones_like(output))
    stats = fish_kvcache_backend.get_fish_kvcache_attn_stats()
    assert stats["small_hit_count"] == 1
    assert stats["fallback_count_by_reason"] == {}


def test_fish_kvcache_backend_install_is_idempotent(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)
    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", lambda **_: False)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1
    wrapped_forward = model.layers[0].self_attn.attn.impl.forward
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 0
    assert model.layers[0].self_attn.attn.impl.forward is wrapped_forward

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    model.layers[0].self_attn.attn.impl.forward(
        None,
        query,
        None,
        None,
        kv_cache,
        _metadata(),
        output,
    )

    assert model.layers[0].self_attn.attn.impl.original_calls == 1


def test_fish_kvcache_backend_falls_back_to_original_forward_on_guard_miss(monkeypatch):
    fish_kvcache_backend.reset_fish_kvcache_attn_stats()
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)
    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", lambda **_: False)

    decode_calls = []

    def fake_decode(*args, **kwargs):
        del args, kwargs
        decode_calls.append(True)

    monkeypatch.setattr(fish_kvcache_backend, "fish_decode_kvcache_attn", fake_decode)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    result = model.layers[0].self_attn.attn.impl.forward(
        None,
        query,
        None,
        None,
        kv_cache,
        _metadata(),
        output,
    )

    assert result is output
    assert model.layers[0].self_attn.attn.impl.original_calls == 1
    assert decode_calls == []
    assert torch.equal(output, torch.full_like(output, 2))
    stats = fish_kvcache_backend.get_fish_kvcache_attn_stats()
    assert stats["fallback_count_by_reason"] == {"guard_miss": 1}


def test_fish_kvcache_backend_uses_decode_seq_lens_upper_bound(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)

    guard_max_seq_lens = []

    def fake_can_use(**kwargs):
        guard_max_seq_lens.append(kwargs["max_seq_len"])
        return True

    decode_max_seq_lens = []

    def fake_decode(query, key_cache, value_cache, block_table, seq_lens, out, *, scale, max_seq_len):
        del query, key_cache, value_cache, block_table, seq_lens, scale
        decode_max_seq_lens.append(max_seq_len)
        out.fill_(1)
        return out

    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", fake_can_use)
    monkeypatch.setattr(fish_kvcache_backend, "fish_decode_kvcache_attn", fake_decode)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    model.layers[0].self_attn.attn.impl.forward(
        None,
        query,
        None,
        None,
        kv_cache,
        _metadata(
            max_query_len=1,
            max_seq_len=16384,
            seq_lens_cpu_upper_bound=torch.tensor([512, 768], dtype=torch.int32),
        ),
        output,
    )

    assert guard_max_seq_lens == [1024]
    assert decode_max_seq_lens == [1024]


def test_fish_kvcache_backend_uses_cpu_upper_bound_above_metadata_max(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)

    guard_max_seq_lens = []

    def fake_can_use(**kwargs):
        guard_max_seq_lens.append(kwargs["max_seq_len"])
        return True

    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", fake_can_use)
    monkeypatch.setattr(
        fish_kvcache_backend,
        "fish_decode_kvcache_attn",
        lambda query, key_cache, value_cache, block_table, seq_lens, out, *, scale, max_seq_len: out.fill_(1),
    )

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    model.layers[0].self_attn.attn.impl.forward(
        None,
        query,
        None,
        None,
        kv_cache,
        _metadata(
            max_query_len=1,
            max_seq_len=64,
            seq_lens_cpu_upper_bound=torch.tensor([1024, 1024], dtype=torch.int32),
        ),
        output,
    )

    assert guard_max_seq_lens == [1024]


def test_fish_kvcache_backend_slices_upper_bound_by_active_batch(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)

    guard_max_seq_lens = []

    def fake_can_use(**kwargs):
        guard_max_seq_lens.append(kwargs["max_seq_len"])
        return True

    def fake_decode(query, key_cache, value_cache, block_table, seq_lens, out, *, scale, max_seq_len):
        del query, key_cache, value_cache, block_table, seq_lens, scale, max_seq_len
        out.fill_(1)
        return out

    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", fake_can_use)
    monkeypatch.setattr(fish_kvcache_backend, "fish_decode_kvcache_attn", fake_decode)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    model.layers[0].self_attn.attn.impl.forward(
        None,
        query,
        None,
        None,
        kv_cache,
        _metadata(
            batch_size=4,
            num_actual_tokens=2,
            max_query_len=1,
            max_seq_len=16384,
            seq_lens_cpu_upper_bound=torch.tensor([512, 768, 4096, 4096], dtype=torch.int32),
        ),
        output,
    )

    assert guard_max_seq_lens == [1024]


def test_fish_kvcache_backend_falls_back_on_short_upper_bound_shape(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)

    guard_max_seq_lens = []

    def fake_can_use(**kwargs):
        guard_max_seq_lens.append(kwargs["max_seq_len"])
        return True

    def fake_decode(query, key_cache, value_cache, block_table, seq_lens, out, *, scale, max_seq_len):
        del query, key_cache, value_cache, block_table, seq_lens, scale, max_seq_len
        out.fill_(1)
        return out

    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", fake_can_use)
    monkeypatch.setattr(fish_kvcache_backend, "fish_decode_kvcache_attn", fake_decode)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    result = model.layers[0].self_attn.attn.impl.forward(
        None,
        query,
        None,
        None,
        kv_cache,
        _metadata(
            batch_size=2,
            max_query_len=1,
            max_seq_len=16384,
            seq_lens_cpu_upper_bound=torch.tensor([512], dtype=torch.int32),
        ),
        output,
    )

    assert result is output
    assert guard_max_seq_lens == []
    assert model.layers[0].self_attn.attn.impl.original_calls == 1
    assert torch.equal(output, torch.full_like(output, 2))


def test_fish_kvcache_backend_falls_back_on_non_cpu_upper_bound(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)

    guard_max_seq_lens = []

    def fake_can_use(**kwargs):
        guard_max_seq_lens.append(kwargs["max_seq_len"])
        return True

    def fake_decode(query, key_cache, value_cache, block_table, seq_lens, out, *, scale, max_seq_len):
        del query, key_cache, value_cache, block_table, seq_lens, scale, max_seq_len
        out.fill_(1)
        return out

    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", fake_can_use)
    monkeypatch.setattr(fish_kvcache_backend, "fish_decode_kvcache_attn", fake_decode)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    result = model.layers[0].self_attn.attn.impl.forward(
        None,
        query,
        None,
        None,
        kv_cache,
        _metadata(
            batch_size=2,
            max_query_len=1,
            max_seq_len=16384,
            seq_lens_cpu_upper_bound=torch.empty((2,), device="meta", dtype=torch.int32),
        ),
        output,
    )

    assert result is output
    assert guard_max_seq_lens == []
    assert model.layers[0].self_attn.attn.impl.original_calls == 1
    assert torch.equal(output, torch.full_like(output, 2))


def test_fish_kvcache_backend_required_rejects_non_cpu_upper_bound(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "required")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)
    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", lambda **_: True)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    with pytest.raises(RuntimeError, match="must be a CPU tensor"):
        model.layers[0].self_attn.attn.impl.forward(
            None,
            query,
            None,
            None,
            kv_cache,
            _metadata(
                batch_size=2,
                max_query_len=1,
                max_seq_len=16384,
                seq_lens_cpu_upper_bound=torch.empty((2,), device="meta", dtype=torch.int32),
            ),
            output,
        )


def test_fish_kvcache_backend_required_rejects_underestimated_upper_bound(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "required")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)
    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", lambda **_: True)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    with pytest.raises(RuntimeError, match="underestimates"):
        model.layers[0].self_attn.attn.impl.forward(
            None,
            query,
            None,
            None,
            kv_cache,
            _metadata(
                max_query_len=1,
                max_seq_len=16384,
                seq_lens=torch.tensor([512, 2048], dtype=torch.int32),
                seq_lens_cpu_upper_bound=torch.tensor([512, 768], dtype=torch.int32),
            ),
            output,
        )


def test_fish_kvcache_backend_required_rejects_missing_upper_bound(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "required")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)
    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", lambda **_: True)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    with pytest.raises(RuntimeError, match="requires seq_lens_cpu_upper_bound"):
        model.layers[0].self_attn.attn.impl.forward(
            None,
            query,
            None,
            None,
            kv_cache,
            _metadata(max_query_len=1, max_seq_len=16384, seq_lens_cpu_upper_bound=None),
            output,
        )


def test_fish_kvcache_backend_required_rejects_zero_installed_layers(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "required")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)

    with pytest.raises(RuntimeError, match="installed 0 attention layers"):
        fish_kvcache_backend.install_fish_kvcache_attn_backend(type("EmptyModel", (), {"layers": []})())


def test_fish_kvcache_backend_required_raises_on_guard_miss(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "required")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)
    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", lambda **_: False)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    with pytest.raises(RuntimeError, match="required"):
        model.layers[0].self_attn.attn.impl.forward(
            None,
            query,
            None,
            None,
            kv_cache,
            _metadata(),
            output,
        )


def test_fish_kvcache_backend_required_allows_prefill_fallback(monkeypatch):
    fish_kvcache_backend.reset_fish_kvcache_attn_stats()
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "required")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)
    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", lambda **_: False)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    result = model.layers[0].self_attn.attn.impl.forward(
        None,
        query,
        None,
        None,
        kv_cache,
        _metadata(max_query_len=2, max_seq_len=2),
        output,
    )

    assert result is output
    assert model.layers[0].self_attn.attn.impl.original_calls == 1
    assert torch.equal(output, torch.full_like(output, 2))
    stats = fish_kvcache_backend.get_fish_kvcache_attn_stats()
    assert stats["fallback_count_by_reason"] == {"non_decode": 1}


def test_fish_kvcache_backend_falls_back_without_cpu_upper_bound(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)
    monkeypatch.setattr(fish_kvcache_backend, "load_error", lambda: None)

    guard_max_seq_lens = []

    def fake_can_use(**kwargs):
        guard_max_seq_lens.append(kwargs["max_seq_len"])
        return True

    decode_max_seq_lens = []

    def fake_decode(query, key_cache, value_cache, block_table, seq_lens, out, *, scale, max_seq_len):
        del query, key_cache, value_cache, block_table, seq_lens, scale
        decode_max_seq_lens.append(max_seq_len)
        out.fill_(1)
        return out

    monkeypatch.setattr(fish_kvcache_backend, "can_use_fish_kvcache_attn", fake_can_use)
    monkeypatch.setattr(fish_kvcache_backend, "fish_decode_kvcache_attn", fake_decode)

    model = _FakeModel()
    assert fish_kvcache_backend.install_fish_kvcache_attn_backend(model) == 1

    query = torch.zeros((2, 32, 128), dtype=torch.float16)
    output = torch.zeros_like(query)
    kv_cache = _decode_kv_cache()

    result = model.layers[0].self_attn.attn.impl.forward(
        None,
        query,
        None,
        None,
        kv_cache,
        _metadata(max_query_len=1, max_seq_len=16384, seq_lens_cpu_upper_bound=None),
        output,
    )

    assert result is output
    assert guard_max_seq_lens == []
    assert decode_max_seq_lens == []
    assert model.layers[0].self_attn.attn.impl.original_calls == 1
    assert torch.equal(output, torch.full_like(output, 2))


def test_fish_kvcache_attn_guard_accepts_decode_metadata_above_small_cap(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_attn, "is_available", lambda: True)

    assert fish_kvcache_attn.can_use_fish_kvcache_attn(
        query=torch.empty((4, 32, 128), dtype=torch.float16),
        key_cache=torch.empty((1024, 16, 8, 128), dtype=torch.float16),
        value_cache=torch.empty((1024, 16, 8, 128), dtype=torch.float16),
        block_table=torch.zeros((4, 1024), dtype=torch.int32),
        seq_lens=torch.ones((4,), dtype=torch.int32),
        max_query_len=1,
        max_seq_len=16384,
        dcp_world_size=1,
        use_cascade=False,
        alibi_slopes=None,
        sliding_window=None,
    )


def test_fish_kvcache_attn_guard_rejects_seq_len_above_block_table_capacity(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_attn, "is_available", lambda: True)

    assert not fish_kvcache_attn.can_use_fish_kvcache_attn(
        query=torch.empty((4, 32, 128), dtype=torch.float16),
        key_cache=torch.empty((8, 16, 8, 128), dtype=torch.float16),
        value_cache=torch.empty((8, 16, 8, 128), dtype=torch.float16),
        block_table=torch.zeros((4, 8), dtype=torch.int32),
        seq_lens=torch.ones((4,), dtype=torch.int32),
        max_query_len=1,
        max_seq_len=129,
        dcp_world_size=1,
        use_cascade=False,
        alibi_slopes=None,
        sliding_window=None,
    )


def test_fish_kvcache_decode_reuses_long_workspace(monkeypatch):
    fish_kvcache_attn._WORKSPACE_CACHE.clear()
    calls = []

    def fake_decode(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        out,
        scale,
        max_seq_len,
        small_path_max_seq_len,
        long_split_tokens,
        partial_m,
        partial_l,
        partial_acc,
    ):
        del query, key_cache, value_cache, block_table, seq_lens, scale, max_seq_len
        del small_path_max_seq_len, long_split_tokens
        calls.append((partial_m.data_ptr(), partial_l.data_ptr(), partial_acc.data_ptr(), tuple(partial_acc.shape)))
        return out

    monkeypatch.setattr(
        fish_kvcache_attn._triton_backend(),
        "fish_decode_kvcache_attn_triton",
        fake_decode,
    )

    q = torch.zeros((2, 4, 128), dtype=torch.float16)
    k_cache = torch.zeros((128, 16, 2, 128), dtype=torch.float16)
    v_cache = torch.zeros_like(k_cache)
    block_table = torch.zeros((2, 128), dtype=torch.int32)
    seq_lens = torch.full((2,), 2048, dtype=torch.int32)
    out = torch.empty_like(q)

    for _ in range(2):
        fish_kvcache_attn.fish_decode_kvcache_attn(
            q,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            out,
            scale=128**-0.5,
            max_seq_len=2048,
        )

    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert calls[0][3] == (2, 2, 4, 128)


def test_fish_kvcache_decode_workspace_miss_rejects_cuda_graph_capture(monkeypatch):
    fish_kvcache_attn._WORKSPACE_CACHE.clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    q = torch.zeros((2, 4, 128), dtype=torch.float16)

    with pytest.raises(RuntimeError, match="workspace was not prewarmed"):
        fish_kvcache_attn._get_decode_workspace(q, 2048)


def test_fish_kvcache_backend_prewarms_capture_workspaces(monkeypatch):
    fish_kvcache_attn._WORKSPACE_CACHE.clear()
    monkeypatch.setenv("VLLM_OMNI_FISH_KVCACHE_ATTN", "1")
    monkeypatch.setattr(fish_kvcache_backend, "is_available", lambda: True)

    text_config = type(
        "TextConfig",
        (),
        {"num_attention_heads": 4, "head_dim": 128},
    )()
    hf_config = type("HFConfig", (), {"text_config": text_config})()
    model_config = type(
        "ModelConfig",
        (),
        {
            "hf_config": hf_config,
            "max_model_len": 2048,
            "model_arch": "FishSpeechSlowARForConditionalGeneration",
        },
    )()

    assert (
        fish_kvcache_backend.prewarm_fish_kvcache_attn_capture_workspaces(
            model_config=model_config,
            device=torch.device("cpu"),
            dtype=torch.float16,
            capture_sizes=[1, 4],
        )
        == 3
    )

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    q = torch.zeros((4, 4, 128), dtype=torch.float16)
    partial_m, partial_l, partial_acc = fish_kvcache_attn._get_decode_workspace(q, 2048)

    assert tuple(partial_m.shape) == (2, 4, 4)
    assert tuple(partial_l.shape) == (2, 4, 4)
    assert tuple(partial_acc.shape) == (2, 4, 4, 128)


def _reference_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    block_size = int(k_cache.shape[1])
    num_q_heads = int(q.shape[1])
    num_kv_heads = int(k_cache.shape[2])
    outputs = []
    for batch_idx in range(q.shape[0]):
        seq_len = int(seq_lens[batch_idx].item())
        if seq_len <= 0:
            outputs.append(torch.zeros_like(q[batch_idx], dtype=torch.float32))
            continue
        k_rows = []
        v_rows = []
        for logical_block in range((seq_len + block_size - 1) // block_size):
            physical_block = int(block_table[batch_idx, logical_block].item())
            start = logical_block * block_size
            take = min(block_size, seq_len - start)
            k_rows.append(k_cache[physical_block, :take])
            v_rows.append(v_cache[physical_block, :take])
        k = torch.cat(k_rows, dim=0).to(torch.float32)
        v = torch.cat(v_rows, dim=0).to(torch.float32)
        per_head = []
        for q_head in range(num_q_heads):
            kv_head = q_head // (num_q_heads // num_kv_heads)
            scores = torch.matmul(k[:, kv_head, :], q[batch_idx, q_head].to(torch.float32)) * scale
            weights = torch.softmax(scores, dim=0)
            per_head.append(torch.matmul(weights, v[:, kv_head, :]))
        outputs.append(torch.stack(per_head, dim=0))
    return torch.stack(outputs, dim=0).to(q.dtype)


@pytest.mark.parametrize("seq_len", [64, 128, 256, 512, 1024, 1025, 2048])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.skipif(
    not torch.cuda.is_available() or not fish_kvcache_attn.is_available(),
    reason="Fish kvcache Triton attention is not available",
)
def test_fish_kvcache_native_op_matches_reference(seq_len, dtype, batch_size):
    torch.manual_seed(0)
    device = torch.device("cuda")
    block_size = 16
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    max_blocks = (seq_len + block_size - 1) // block_size
    num_blocks = batch_size * max_blocks + 3
    scale = head_dim**-0.5

    q = torch.randn((batch_size, num_q_heads, head_dim), device=device, dtype=dtype)
    k_cache = torch.randn((num_blocks, block_size, num_kv_heads, head_dim), device=device, dtype=dtype)
    v_cache = torch.randn((num_blocks, block_size, num_kv_heads, head_dim), device=device, dtype=dtype)
    block_table = torch.empty((batch_size, max_blocks), device=device, dtype=torch.int32)
    for batch_idx in range(batch_size):
        pages = torch.arange(batch_idx * max_blocks, (batch_idx + 1) * max_blocks, device=device, dtype=torch.int32)
        block_table[batch_idx] = torch.flip(pages, dims=[0])
    seq_lens = torch.full((batch_size,), seq_len, device=device, dtype=torch.int32)

    out = torch.empty_like(q)
    fish_kvcache_attn.fish_decode_kvcache_attn(
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        out,
        scale=scale,
        max_seq_len=seq_len,
    )

    expected = _reference_decode_attention(q, k_cache, v_cache, block_table, seq_lens, scale)
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("seq_len", [512, 2048])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(
    not torch.cuda.is_available() or not fish_kvcache_attn.is_available(),
    reason="Fish kvcache Triton attention is not available",
)
def test_fish_kvcache_native_op_matches_reference_with_vllm_strided_cache(seq_len, dtype):
    torch.manual_seed(0)
    device = torch.device("cuda")
    batch_size = 2
    block_size = 16
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    max_blocks = (seq_len + block_size - 1) // block_size
    num_blocks = batch_size * max_blocks + 3
    scale = head_dim**-0.5

    q = torch.randn((batch_size, num_q_heads, head_dim), device=device, dtype=dtype)
    packed_kv_cache = torch.randn(
        (num_blocks, num_kv_heads, block_size, 2 * head_dim),
        device=device,
        dtype=dtype,
    )
    k_cache, v_cache = packed_kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    assert not k_cache.is_contiguous()
    assert k_cache.stride() == v_cache.stride()
    assert v_cache.storage_offset() == head_dim

    block_table = torch.empty((batch_size, max_blocks), device=device, dtype=torch.int32)
    for batch_idx in range(batch_size):
        pages = torch.arange(
            batch_idx * max_blocks,
            (batch_idx + 1) * max_blocks,
            device=device,
            dtype=torch.int32,
        )
        block_table[batch_idx] = torch.flip(pages, dims=[0])
    seq_lens = torch.full((batch_size,), seq_len, device=device, dtype=torch.int32)

    out = torch.empty_like(q)
    fish_kvcache_attn.fish_decode_kvcache_attn(
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        out,
        scale=scale,
        max_seq_len=seq_len,
    )

    expected = _reference_decode_attention(q, k_cache, v_cache, block_table, seq_lens, scale)
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


@triton.jit
def _fish_kvcache_offset_probe(block_ids, output):
    rows = tl.arange(0, 2)
    dims = tl.arange(0, 2)
    offsets = fish_kvcache_triton._kv_cache_offsets(
        tl.load(block_ids + rows),
        tl.full((2,), 0, tl.int32),
        tl.full((), 0, tl.int32),
        dims,
        32768,
        256,
        4096,
        1,
    )
    tl.store(output + rows[:, None] * 2 + dims[None, :], offsets)


@pytest.mark.skipif(
    not torch.accelerator.is_available() or not fish_kvcache_attn.is_available(),
    reason="Fish kvcache Triton attention is not available",
)
def test_fish_kvcache_packed_offsets_cross_int32_boundary():
    # A packed [block, 8 heads, 16 tokens, 2 * 128] cache has 32768 elements per block.
    block_ids = torch.tensor([65535, 65536], device="cuda", dtype=torch.int32)
    offsets = torch.empty((2, 2), device=block_ids.device, dtype=torch.int64)
    _fish_kvcache_offset_probe[(1,)](block_ids, offsets)

    boundary = 2**31
    expected = torch.tensor(
        [[boundary - 32768, boundary - 32768 + 1], [boundary, boundary + 1]],
        device=offsets.device,
        dtype=torch.int64,
    )
    torch.testing.assert_close(offsets, expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fish_kvcache_attn.is_available(),
    reason="Fish kvcache Triton attention is not available",
)
def test_fish_kvcache_native_op_zero_seq_len_writes_zero():
    device = torch.device("cuda")
    dtype = torch.float16
    block_size = 16
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    max_seq_len = 512
    max_blocks = max_seq_len // block_size
    scale = head_dim**-0.5

    q = torch.randn((1, num_q_heads, head_dim), device=device, dtype=dtype)
    k_cache = torch.randn((max_blocks, block_size, num_kv_heads, head_dim), device=device, dtype=dtype)
    v_cache = torch.randn_like(k_cache)
    block_table = torch.arange(max_blocks, device=device, dtype=torch.int32).reshape(1, max_blocks)
    seq_lens = torch.zeros((1,), device=device, dtype=torch.int32)
    out = torch.full_like(q, float("nan"))

    fish_kvcache_attn.fish_decode_kvcache_attn(
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        out,
        scale=scale,
        max_seq_len=max_seq_len,
    )

    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fish_kvcache_attn.is_available(),
    reason="Fish kvcache Triton attention is not available",
)
def test_fish_kvcache_native_op_handles_mixed_short_and_long_seq_lens():
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.float16
    block_size = 16
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    seq_lens = torch.tensor([512, 2048, 1025], device=device, dtype=torch.int32)
    max_seq_len = int(seq_lens.max().item())
    batch_size = int(seq_lens.numel())
    max_blocks = (max_seq_len + block_size - 1) // block_size
    num_blocks = batch_size * max_blocks
    scale = head_dim**-0.5

    q = torch.randn((batch_size, num_q_heads, head_dim), device=device, dtype=dtype)
    packed_kv_cache = torch.randn(
        (num_blocks, num_kv_heads, block_size, 2 * head_dim),
        device=device,
        dtype=dtype,
    )
    k_cache, v_cache = packed_kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    assert not k_cache.is_contiguous()
    block_table = torch.empty((batch_size, max_blocks), device=device, dtype=torch.int32)
    for batch_idx in range(batch_size):
        pages = torch.arange(batch_idx * max_blocks, (batch_idx + 1) * max_blocks, device=device, dtype=torch.int32)
        block_table[batch_idx] = pages

    out = torch.empty_like(q)
    fish_kvcache_attn.fish_decode_kvcache_attn(
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        out,
        scale=scale,
        max_seq_len=max_seq_len,
    )

    expected = _reference_decode_attention(q, k_cache, v_cache, block_table, seq_lens, scale)
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fish_kvcache_attn.is_available(),
    reason="Fish kvcache Triton attention is not available",
)
def test_fish_kvcache_native_op_handles_zero_short_and_long_seq_lens():
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.float16
    block_size = 16
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    seq_lens = torch.tensor([0, 512, 2048], device=device, dtype=torch.int32)
    max_seq_len = int(seq_lens.max().item())
    batch_size = int(seq_lens.numel())
    max_blocks = (max_seq_len + block_size - 1) // block_size
    num_blocks = batch_size * max_blocks
    scale = head_dim**-0.5

    q = torch.randn((batch_size, num_q_heads, head_dim), device=device, dtype=dtype)
    packed_kv_cache = torch.randn(
        (num_blocks, num_kv_heads, block_size, 2 * head_dim),
        device=device,
        dtype=dtype,
    )
    k_cache, v_cache = packed_kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    assert not k_cache.is_contiguous()
    block_table = torch.empty((batch_size, max_blocks), device=device, dtype=torch.int32)
    for batch_idx in range(batch_size):
        pages = torch.arange(batch_idx * max_blocks, (batch_idx + 1) * max_blocks, device=device, dtype=torch.int32)
        block_table[batch_idx] = pages
    out = torch.full_like(q, float("nan"))

    fish_kvcache_attn.fish_decode_kvcache_attn(
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        out,
        scale=scale,
        max_seq_len=max_seq_len,
    )

    expected = _reference_decode_attention(q, k_cache, v_cache, block_table, seq_lens, scale)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fish_kvcache_attn.is_available(),
    reason="Fish kvcache Triton attention is not available",
)
def test_fish_kvcache_native_op_can_be_captured_by_cuda_graph():
    device = torch.device("cuda")
    dtype = torch.float16
    q = torch.randn((2, 4, 128), device=device, dtype=dtype)
    packed_kv_cache = torch.randn((8, 2, 16, 256), device=device, dtype=dtype)
    k_cache, v_cache = packed_kv_cache.transpose(1, 2).split(128, dim=-1)
    assert not k_cache.is_contiguous()
    block_table = torch.arange(8, device=device, dtype=torch.int32).reshape(2, 4)
    seq_lens = torch.full((2,), 64, device=device, dtype=torch.int32)
    out = torch.empty_like(q)
    expected = torch.empty_like(q)

    fish_kvcache_attn.fish_decode_kvcache_attn(
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        expected,
        scale=128**-0.5,
        max_seq_len=64,
    )
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fish_kvcache_attn.fish_decode_kvcache_attn(
            q,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            out,
            scale=128**-0.5,
            max_seq_len=64,
        )
    graph.replay()
    torch.accelerator.synchronize()

    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fish_kvcache_attn.is_available(),
    reason="Fish kvcache Triton attention is not available",
)
def test_fish_kvcache_native_long_op_can_be_captured_by_cuda_graph():
    device = torch.device("cuda")
    dtype = torch.float16
    seq_len = 2048
    block_size = 16
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    max_blocks = (seq_len + block_size - 1) // block_size

    q = torch.randn((2, num_q_heads, head_dim), device=device, dtype=dtype)
    packed_kv_cache = torch.randn(
        (2 * max_blocks, num_kv_heads, block_size, 2 * head_dim),
        device=device,
        dtype=dtype,
    )
    k_cache, v_cache = packed_kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    assert not k_cache.is_contiguous()
    block_table = torch.arange(2 * max_blocks, device=device, dtype=torch.int32).reshape(2, max_blocks)
    seq_lens = torch.full((2,), seq_len, device=device, dtype=torch.int32)
    out = torch.empty_like(q)
    expected = torch.empty_like(q)

    fish_kvcache_attn.fish_decode_kvcache_attn(
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        expected,
        scale=head_dim**-0.5,
        max_seq_len=seq_len,
    )
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fish_kvcache_attn.fish_decode_kvcache_attn(
            q,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            out,
            scale=head_dim**-0.5,
            max_seq_len=seq_len,
        )
    graph.replay()
    torch.accelerator.synchronize()

    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("seq_len", [1025, 2048])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.skipif(
    not torch.cuda.is_available() or not fish_kvcache_attn.is_available(),
    reason="Fish kvcache Triton attention is not available",
)
def test_fish_kvcache_native_op_64kb_smem_matches_reference(monkeypatch, seq_len, dtype, batch_size):
    monkeypatch.setattr(fish_kvcache_triton, "get_max_shared_memory_bytes", lambda _gpu=0: 65536)
    torch.manual_seed(0)
    device = torch.device("cuda")
    block_size = 16
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128
    max_blocks = (seq_len + block_size - 1) // block_size
    num_blocks = batch_size * max_blocks + 3
    scale = head_dim**-0.5

    q = torch.randn((batch_size, num_q_heads, head_dim), device=device, dtype=dtype)
    k_cache = torch.randn((num_blocks, block_size, num_kv_heads, head_dim), device=device, dtype=dtype)
    v_cache = torch.randn((num_blocks, block_size, num_kv_heads, head_dim), device=device, dtype=dtype)
    block_table = torch.empty((batch_size, max_blocks), device=device, dtype=torch.int32)
    for batch_idx in range(batch_size):
        pages = torch.arange(batch_idx * max_blocks, (batch_idx + 1) * max_blocks, device=device, dtype=torch.int32)
        block_table[batch_idx] = torch.flip(pages, dims=[0])
    seq_lens = torch.full((batch_size,), seq_len, device=device, dtype=torch.int32)

    out = torch.empty_like(q)
    fish_kvcache_attn.fish_decode_kvcache_attn(
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        out,
        scale=scale,
        max_seq_len=seq_len,
    )

    expected = _reference_decode_attention(q, k_cache, v_cache, block_table, seq_lens, scale)
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


def _has_nvidia_triton_compiler() -> bool:
    if not fish_kvcache_triton.is_available() or current_platform.is_rocm() or current_platform.is_xpu():
        return False
    import inspect
    from pathlib import Path

    from triton.backends import backends

    backend = backends.get("nvidia")
    if backend is None or backend.compiler is None:
        return False
    nvidia_dir = Path(inspect.getfile(backend.compiler)).resolve().parent
    return (nvidia_dir / "bin" / "ptxas").is_file()


_requires_nvidia_triton_compiler = pytest.mark.skipif(
    not _has_nvidia_triton_compiler(),
    reason="Requires Triton with the NVIDIA ptxas compiler backend",
)


@_requires_nvidia_triton_compiler
def test_fish_kvcache_triton_kernels_despecialize_dynamic_dimensions(tmp_path, monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    target = GPUTarget("cuda", 75, 32)

    small_kernel = fish_kvcache_triton._small_decode_kernel
    assert "MAX_SEQ_LEN" not in small_kernel.arg_names
    small_blocks_idx = small_kernel.arg_names.index("MAX_BLOCKS_PER_SEQ")
    assert small_blocks_idx not in small_kernel.constexprs
    assert "MAX_BLOCKS_PER_SEQ" in small_kernel.do_not_specialize

    partial_kernel = fish_kvcache_triton._split_partial_decode_kernel
    for name in ("MAX_BLOCKS_PER_SEQ", "BATCH_SIZE"):
        idx = partial_kernel.arg_names.index(name)
        assert idx not in partial_kernel.constexprs
        assert name in partial_kernel.do_not_specialize

    combine_kernel = fish_kvcache_triton._split_combine_decode_kernel
    for name in ("BATCH_SIZE", "NUM_SPLITS"):
        idx = combine_kernel.arg_names.index(name)
        assert idx not in combine_kernel.constexprs
        assert name in combine_kernel.do_not_specialize

    for max_blocks in (64, 96):
        triton_compile(
            ASTSource(
                fn=small_kernel,
                signature={
                    "Q": "*fp16",
                    "K": "*fp16",
                    "V": "*fp16",
                    "BLOCK_TABLE": "*i32",
                    "SEQ_LENS": "*i32",
                    "OUT": "*fp16",
                    "MAX_BLOCKS_PER_SEQ": "i32",
                },
                constexprs={
                    "SCALE": 0.08838834764831845,
                    "NUM_Q_HEADS": 4,
                    "NUM_KV_HEADS": 2,
                    "KV_GROUP": 2,
                    "BLOCK_H": 2,
                    "BLOCK_D": 128,
                    "BLOCK_N": 128,
                    "K_STRIDE_BLOCK": 4096,
                    "K_STRIDE_TOKEN": 256,
                    "K_STRIDE_HEAD": 128,
                    "K_STRIDE_DIM": 1,
                    "V_STRIDE_BLOCK": 4096,
                    "V_STRIDE_TOKEN": 256,
                    "V_STRIDE_HEAD": 128,
                    "V_STRIDE_DIM": 1,
                    "GUARD_MAX_SEQ_LEN": 0,
                },
            ),
            target=target,
            options={"num_warps": 4, "num_stages": 3},
        )
        triton_compile(
            ASTSource(
                fn=partial_kernel,
                signature={
                    "Q": "*fp16",
                    "K": "*fp16",
                    "V": "*fp16",
                    "BLOCK_TABLE": "*i32",
                    "SEQ_LENS": "*i32",
                    "PARTIAL_M": "*fp32",
                    "PARTIAL_L": "*fp32",
                    "PARTIAL_ACC": "*fp32",
                    "MAX_BLOCKS_PER_SEQ": "i32",
                    "BATCH_SIZE": "i32",
                },
                constexprs={
                    "SCALE": 0.08838834764831845,
                    "NUM_Q_HEADS": 4,
                    "NUM_KV_HEADS": 2,
                    "KV_GROUP": 2,
                    "BLOCK_H": 2,
                    "BLOCK_D": 128,
                    "BLOCK_N": 64,
                    "K_STRIDE_BLOCK": 4096,
                    "K_STRIDE_TOKEN": 256,
                    "K_STRIDE_HEAD": 128,
                    "K_STRIDE_DIM": 1,
                    "V_STRIDE_BLOCK": 4096,
                    "V_STRIDE_TOKEN": 256,
                    "V_STRIDE_HEAD": 128,
                    "V_STRIDE_DIM": 1,
                    "SPLIT_TOKENS": 1024,
                    "MIN_SEQ_LEN": 1025,
                },
            ),
            target=target,
            options={"num_warps": 4, "num_stages": 2},
        )
        triton_compile(
            ASTSource(
                fn=combine_kernel,
                signature={
                    "SEQ_LENS": "*i32",
                    "PARTIAL_M": "*fp32",
                    "PARTIAL_L": "*fp32",
                    "PARTIAL_ACC": "*fp32",
                    "OUT": "*fp16",
                    "BATCH_SIZE": "i32",
                    "NUM_SPLITS": "i32",
                },
                constexprs={
                    "NUM_Q_HEADS": 4,
                    "NUM_KV_HEADS": 2,
                    "KV_GROUP": 2,
                    "BLOCK_H": 2,
                    "BLOCK_D": 128,
                    "MIN_SEQ_LEN": 1025,
                },
            ),
            target=target,
            options={"num_warps": 4, "num_stages": 3},
        )

    assert len(list(tmp_path.rglob("*.cubin"))) == 3


@_requires_nvidia_triton_compiler
def test_fish_kvcache_long_decode_fits_64kb_shared_memory_target(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    orig_partial_kernel = fish_kvcache_triton._split_partial_decode_kernel
    captured_partial_launches = []

    class _KernelRecorder:
        def __init__(self, record):
            self._record = record

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                if self._record:
                    captured_partial_launches.append((grid, args, kwargs))

            return _launch

    monkeypatch.setattr(fish_kvcache_triton, "_small_decode_kernel", _KernelRecorder(False))
    monkeypatch.setattr(fish_kvcache_triton, "_split_partial_decode_kernel", _KernelRecorder(True))
    monkeypatch.setattr(fish_kvcache_triton, "_split_combine_decode_kernel", _KernelRecorder(False))

    q = torch.zeros((2, 32, 128), dtype=torch.float16)
    k_cache = torch.zeros((128, 16, 8, 128), dtype=torch.float16)
    v_cache = torch.zeros_like(k_cache)
    block_table = torch.zeros((2, 128), dtype=torch.int32)
    seq_lens = torch.full((2,), 2048, dtype=torch.int32)
    out = torch.empty_like(q)
    partial_m = torch.empty((2, 2, 32), dtype=torch.float32)
    partial_l = torch.empty((2, 2, 32), dtype=torch.float32)
    partial_acc = torch.empty((2, 2, 32, 128), dtype=torch.float32)

    monkeypatch.setattr(fish_kvcache_triton, "get_max_shared_memory_bytes", lambda _gpu=0: 65536)

    fish_kvcache_triton.fish_decode_kvcache_attn_triton(
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        out,
        scale=128**-0.5,
        max_seq_len=2048,
        small_path_max_seq_len=1024,
        long_split_tokens=1024,
        partial_m=partial_m,
        partial_l=partial_l,
        partial_acc=partial_acc,
    )
    assert len(captured_partial_launches) == 1
    _, _, launch_64kb = captured_partial_launches[0]

    signature = {
        "Q": "*fp16",
        "K": "*fp16",
        "V": "*fp16",
        "BLOCK_TABLE": "*i32",
        "SEQ_LENS": "*i32",
        "PARTIAL_M": "*fp32",
        "PARTIAL_L": "*fp32",
        "PARTIAL_ACC": "*fp32",
        "MAX_BLOCKS_PER_SEQ": "i32",
        "BATCH_SIZE": "i32",
    }
    constexprs = {
        "SCALE": float(launch_64kb["SCALE"]),
        "NUM_Q_HEADS": int(launch_64kb["NUM_Q_HEADS"]),
        "NUM_KV_HEADS": int(launch_64kb["NUM_KV_HEADS"]),
        "KV_GROUP": int(launch_64kb["KV_GROUP"]),
        "BLOCK_H": int(launch_64kb["BLOCK_H"]),
        "BLOCK_D": int(launch_64kb["BLOCK_D"]),
        "BLOCK_N": int(launch_64kb["BLOCK_N"]),
        "K_STRIDE_BLOCK": int(launch_64kb["K_STRIDE_BLOCK"]),
        "K_STRIDE_TOKEN": int(launch_64kb["K_STRIDE_TOKEN"]),
        "K_STRIDE_HEAD": int(launch_64kb["K_STRIDE_HEAD"]),
        "K_STRIDE_DIM": int(launch_64kb["K_STRIDE_DIM"]),
        "V_STRIDE_BLOCK": int(launch_64kb["V_STRIDE_BLOCK"]),
        "V_STRIDE_TOKEN": int(launch_64kb["V_STRIDE_TOKEN"]),
        "V_STRIDE_HEAD": int(launch_64kb["V_STRIDE_HEAD"]),
        "V_STRIDE_DIM": int(launch_64kb["V_STRIDE_DIM"]),
        "SPLIT_TOKENS": int(launch_64kb["SPLIT_TOKENS"]),
        "MIN_SEQ_LEN": int(launch_64kb["MIN_SEQ_LEN"]),
    }

    compiled_sm75 = triton_compile(
        ASTSource(fn=orig_partial_kernel, signature=signature, constexprs=constexprs),
        target=GPUTarget("cuda", 75, 32),
        options={
            "num_warps": int(launch_64kb["num_warps"]),
            "num_stages": int(launch_64kb["num_stages"]),
        },
    )
    assert compiled_sm75.metadata.shared <= 65536
    assert launch_64kb["BLOCK_N"] == 64
    assert launch_64kb["num_stages"] == 2

    captured_partial_launches.clear()
    monkeypatch.setattr(fish_kvcache_triton, "get_max_shared_memory_bytes", lambda _gpu=0: 166912)
    fish_kvcache_triton.fish_decode_kvcache_attn_triton(
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        out,
        scale=128**-0.5,
        max_seq_len=2048,
        small_path_max_seq_len=1024,
        long_split_tokens=1024,
        partial_m=partial_m,
        partial_l=partial_l,
        partial_acc=partial_acc,
    )
    assert len(captured_partial_launches) == 1
    _, _, launch_large_smem = captured_partial_launches[0]
    assert launch_large_smem["BLOCK_N"] == 128
    assert launch_large_smem["num_stages"] == 3
