# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the checkpoint read backend through the actual DLO block ring."""

import errno
import mmap
import os

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import vllm_omni.diffusion.offloader.distributed_layerwise_backend as dlo
from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.model_loader.host_weight_plan import FusedTensorBinding, HostWeightPlan, TensorBinding
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.block_cache import BlockCache
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.bank = nn.Parameter(torch.empty(2, 2, dtype=torch.bfloat16), requires_grad=False)
        self.fused = nn.Parameter(torch.empty(3, 2, dtype=torch.bfloat16), requires_grad=False)
        self.register_buffer("bias", torch.empty(1, dtype=torch.bfloat16))

    def forward(self):
        return self.bank.clone(), self.fused.clone(), self.bias.clone()


class _Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(_Block() for _ in range(5))
        self.time_embedder = nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
        self.register_buffer("frequency", torch.tensor([13.0]), persistent=False)
        self.post_load_calls = 0

    def post_load_weights(self):
        self.post_load_calls += 1
        self.time_embedder.to(torch.float32)


def _require_direct_io(tmp_path):
    if not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"):
        pytest.skip("Linux Direct I/O is required")
    path = tmp_path / "direct_io_probe"
    path.write_bytes(bytes(4096))
    fd = None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        with mmap.mmap(-1, 4096) as aligned:
            assert os.preadv(fd, [aligned], 0) == 4096
    except OSError as exc:
        if exc.errno not in {errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS}:
            raise
        pytest.skip(f"Temporary checkpoint filesystem cannot perform Direct I/O: {exc}")
    finally:
        if fd is not None:
            os.close(fd)


@pytest.fixture
def direct_reads(tmp_path, monkeypatch):
    """Record real Direct I/O traffic and descriptor ownership."""
    _require_direct_io(tmp_path)
    open_fds = set()
    reads = []
    opened = []
    open_file = os.open
    close_file = os.close
    preadv = os.preadv

    def record_open(path, flags, *args, **kwargs):
        fd = open_file(path, flags, *args, **kwargs)
        if flags & os.O_DIRECT:
            opened.append(fd)
            open_fds.add(fd)
        return fd

    def record_close(fd):
        close_file(fd)
        open_fds.discard(fd)

    def record_preadv(fd, buffers, offset, *args):
        count = preadv(fd, buffers, offset, *args)
        if fd in open_fds:
            reads.append((fd, offset, count))
        return count

    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(os, "close", record_close)
    monkeypatch.setattr(os, "preadv", record_preadv)
    return opened, open_fds, reads


def _build_backend(tmp_path, monkeypatch, *, direct, resident=1):
    patch_offload_runtime(monkeypatch, dlo.current_omni_platform, synchronize=True)
    pipeline = nn.Module()
    pipeline.transformer = _Transformer()
    pipeline._offload_plan = OffloadPlan(
        block_attrs={"transformer": ("blocks",)},
        resident_dit_paths=frozenset({"transformer"}),
        immutable_component_paths=frozenset({"transformer"}),
    )
    path = str(tmp_path / "weights.safetensors")
    second_path = str(tmp_path / "weights_2.safetensors")
    tensors, second_tensors, bindings, expected = {}, {}, {}, []
    for index in range(len(pipeline.transformer.blocks)):
        prefix = f"transformer.blocks.{index}."
        bank = torch.arange(16, dtype=torch.bfloat16).view(4, 4) + index * 16
        left = torch.tensor([[index, index + 1]], dtype=torch.bfloat16)
        right = torch.tensor([[index + 2, index + 3], [index + 4, index + 5]], dtype=torch.bfloat16)
        bias = torch.tensor([index + 0.5], dtype=torch.bfloat16)
        tensors[prefix + "bank"] = bank
        tensors[prefix + "left"] = left
        second_tensors[prefix + "right"] = right
        tensors[prefix + "bias"] = bias
        bindings[prefix + "bank"] = TensorBinding(prefix + "bank", path, lambda x: x[2:, ::2])
        bindings[prefix + "fused"] = FusedTensorBinding(
            (prefix + "left", prefix + "right"),
            (path, second_path),
            fuse=lambda slices: torch.cat(tuple(slices)),
        )
        bindings[prefix + "bias"] = TensorBinding(prefix + "bias", path)
        expected.append((bank[2:, ::2], torch.cat((left, right)), bias))
    static = "transformer.time_embedder.weight"
    tensors[static] = torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16)
    bindings[static] = TensorBinding(static, path)
    save_file(tensors, path)
    save_file(second_tensors, second_path)

    plan_options = {"checkpoint_read_backend": "direct_io"} if direct else {}
    plan = HostWeightPlan("checkpoint_mmap", bindings, frozenset({"transformer."}), **plan_options)
    backend = dlo.DistributedLayerwiseOffloadBackend(
        OffloadConfig(
            strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
            pin_cpu_memory=False,
            dp_size=1,
            dlo_use_allgather=False,
            dlo_resident_layers=resident,
        ),
        torch.device("cpu"),
        plan,
    )
    return pipeline, backend, expected


def _forward(pipeline, expected):
    for block, values in zip(pipeline.transformer.blocks, expected, strict=True):
        for actual, reference in zip(block(), values, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("direct", [False, True], ids=["mmap", "direct_io"])
def test_checkpoint_reader_preserves_resident_streamed_and_restored_weights(
    tmp_path, monkeypatch, direct_reads, direct
):
    pipeline, backend, expected = _build_backend(tmp_path, monkeypatch, direct=direct)
    opened, open_fds, reads = direct_reads
    if direct:

        def forbid_mmap(*args, **kwargs):
            pytest.fail("Direct I/O used an ordinary mapped checkpoint payload")

        monkeypatch.setattr(dlo, "_get_cached_tensor", forbid_mmap)
    backend.enable(pipeline)
    try:
        assert pipeline.transformer.post_load_calls == 1
        assert pipeline.transformer.time_embedder.weight.dtype == torch.float32
        torch.testing.assert_close(pipeline.transformer.time_embedder.weight, torch.tensor([[3.0, 4.0]]))
        torch.testing.assert_close(pipeline.transformer.frequency, torch.tensor([13.0]))
        assert backend.has_resident_layers
        for _ in range(2):
            backend.load_resident_layers()
            _forward(pipeline, expected)
            backend.offload_resident_layers()
        if direct:
            assert opened and open_fds and reads
        else:
            assert not opened and not reads
    finally:
        backend.disable()

    assert not open_fds
    for block, (bank, fused, bias) in zip(pipeline.transformer.blocks, expected, strict=True):
        torch.testing.assert_close(block.bank, bank)
        assert block.bank.stride() == bank.stride()
        torch.testing.assert_close(block.fused, fused)
        torch.testing.assert_close(block.bias, bias)


def test_direct_io_cache_hits_do_not_read_checkpoint_again(tmp_path, monkeypatch, direct_reads):
    pipeline, backend, expected = _build_backend(tmp_path, monkeypatch, direct=True)
    _, open_fds, reads = direct_reads
    admit_gpu = False

    def budget(cache, ram, gpu):
        total = sum(cache.sizes)
        return total, total if admit_gpu else 0

    monkeypatch.setattr(BlockCache, "budget", budget)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda device: 0)
    backend.enable(pipeline)
    try:
        assert backend.load_resident_layers() is backend
        for step in range(4):
            admit_gpu = step >= 2
            backend.begin_step(step, 4 - step)
            count_before = len(reads)
            _forward(pipeline, expected)
            cache = backend.cache
            assert cache is not None
            streamed = set(range(len(cache.sizes)))
            if admit_gpu:
                assert cache.ready == streamed and not cache.ram
            else:
                assert cache.ram.keys() == streamed and not cache.gpu
            if step == 0:
                assert len(reads) > count_before
            else:
                assert len(reads) == count_before

        backend.offload_resident_layers()
        assert not cache.ram and not cache.gpu
        assert backend.cache is None
        admit_gpu = False
        backend.load_resident_layers()
        backend.begin_step(0, 2)
        count_before = len(reads)
        _forward(pipeline, expected)
        assert len(reads) > count_before
    finally:
        backend.shutdown()

    assert not open_fds


def test_direct_io_stream_failure_releases_sources(tmp_path, monkeypatch, direct_reads):
    pipeline, backend, _ = _build_backend(tmp_path, monkeypatch, direct=True)
    _, open_fds, _ = direct_reads
    backend.enable(pipeline)
    backend.load_resident_layers()

    def fail_read(*args, **kwargs):
        raise OSError(errno.EIO, "injected Direct I/O failure")

    try:
        with monkeypatch.context() as fault:
            fault.setattr(os, "preadv", fail_read)
            with pytest.raises(OSError, match="O_DIRECT read failed") as failure:
                pipeline.transformer.blocks[1]()
            assert failure.value.__cause__.errno == errno.EIO
    finally:
        backend.shutdown()
    assert not open_fds


@pytest.mark.parametrize("mutation", ["dtype", "in_place"])
def test_direct_io_rejects_deferred_post_load_change(tmp_path, monkeypatch, direct_reads, mutation):
    pipeline, backend, _ = _build_backend(tmp_path, monkeypatch, direct=True)
    _, open_fds, _ = direct_reads
    transformer = pipeline.transformer

    def unsupported_post_load():
        if mutation == "dtype":
            transformer.blocks[0].bank = nn.Parameter(transformer.blocks[0].bank.float(), requires_grad=False)
        else:
            with torch.no_grad():
                transformer.blocks[0].bank.zero_()

    monkeypatch.setattr(transformer, "post_load_weights", unsupported_post_load)
    with pytest.raises((ValueError, RuntimeError), match="(?i)(dtype|layout|post.load)"):
        backend.enable(pipeline)
    assert not backend.enabled
    assert not open_fds
