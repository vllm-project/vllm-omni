# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import errno
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from vllm_omni.diffusion.models.magi2.layers.cuda import nvfp4_stream as stream

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def _checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(stream, "_flashinfer_build", lambda: "0.7.6.post1@abc123")
    monkeypatch.setattr(stream, "PAIR_LAYOUT", (((1,), torch.uint8, "U8"),) * 4 + (((1,), torch.float32, "F32"),))
    dense = tmp_path / "dense"
    dense.mkdir()
    (dense / "model.safetensors.index.json").write_text("{}")
    experts = tmp_path / "experts"
    experts.mkdir()
    for layer in range(2):
        tensors = {
            f"{pair}.{part}": torch.full(shape, 8 * layer + pair, dtype=dtype)
            for pair in range(8)
            for part, (shape, dtype, _) in enumerate(stream.PAIR_LAYOUT)
        }
        save_file(tensors, experts / f"layer-{layer + 2:02}.safetensors", metadata=stream.expert_metadata())


@pytest.mark.parametrize("w4a16", [False, True])
@pytest.mark.parametrize(
    "key,value",
    [
        ("format", None),
        ("format_version", "2"),
        ("flashinfer_build", "0.7.6.post1@different"),
        ("weight_layout", "planar"),
        ("scale_layout", "linear"),
        ("scale_block_size", "32"),
        ("weight_multiplier", "512"),
    ],
)
def test_incompatible_expert_rejected_before_staging(tmp_path, monkeypatch, w4a16, key, value):
    _checkpoint(tmp_path, monkeypatch)
    experts = tmp_path / "experts"
    metadata = {**stream.expert_metadata(), key: value} if value is not None else None
    save_file(load_file(experts / "layer-02.safetensors"), experts / "layer-03.safetensors", metadata=metadata)
    config = stream.StreamConfig(tmp_path, preload=True, w4a16=w4a16)
    with pytest.raises(ValueError, match=rf"{key} .*layer-03.*Repack"):
        stream.NVFP4Stream(config, (2, 3), torch.device("cpu"))


def test_unknown_flashinfer_build_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(__version__="0.7.6.post1", __git_commit__="unknown"))
    with pytest.raises(RuntimeError, match="Git commit"):
        stream.expert_metadata()


def test_incompatible_flashinfer_api_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(__version__="0.7.6.post1", __git_commit__="abc123"))
    monkeypatch.setitem(
        sys.modules, "flashinfer.fused_moe.multi_head_latent_moe", SimpleNamespace(api=SimpleNamespace())
    )
    with pytest.raises(RuntimeError, match="streaming API"):
        stream.expert_metadata()


def test_offsets_and_truncated_read(tmp_path, monkeypatch):
    _checkpoint(tmp_path, monkeypatch)
    path = tmp_path / "experts/layer-02.safetensors"
    offsets = stream._offsets(path)
    dst = tuple(torch.empty(shape, dtype=dtype) for shape, dtype, _ in stream.PAIR_LAYOUT)
    with ThreadPoolExecutor(2) as pool:
        assert not stream._read_pair(path, offsets[7], dst, pool)
        assert [field.item() for field in dst] == [7] * 5
        os.truncate(path, path.stat().st_size - 1)
        with pytest.raises(ValueError, match="file size"):
            stream._offsets(path)
        with pytest.raises(EOFError):
            stream._read_pair(path, offsets[7], dst, pool)


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="Requires O_DIRECT")
@pytest.mark.parametrize("error", [errno.EINVAL, errno.EIO])
def test_direct_io_falls_back_only_for_unsupported_filesystems(tmp_path, monkeypatch, error):
    path = tmp_path / "pair"
    path.write_bytes(bytes(4096) + b"\x01" * 4096)
    dst = (torch.zeros(4096, dtype=torch.uint8), torch.ones(1))
    original = os.open

    def unsupported(name, flags, *args, **kwargs):
        if flags & os.O_DIRECT:
            raise OSError(error, "direct read")
        return original(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", unsupported)
    with ThreadPoolExecutor(1) as pool:
        if error == errno.EIO:
            with pytest.raises(OSError, match="direct read"):
                stream._read_pair(path, [4096, 0], dst, pool)
        else:
            assert not stream._read_pair(path, [4096, 0], dst, pool)
            assert dst[0].sum().item() == 4096 and dst[1].item() == 0


@pytest.mark.parametrize("width", [512, 2048])
def test_w4a16_scale_tiles_and_nibble_order(width):
    rows = 256
    packed = torch.arange(rows * width // 2, dtype=torch.int32).to(torch.uint8).view(rows, -1)
    scales = torch.linspace(0.015625, 448, rows * width // 16).to(torch.float8_e4m3fn)
    scales = scales.view(rows // 128, width // 64, 32, 4, 4)
    row = torch.arange(rows)[:, None]
    group = torch.arange(width // 16)[None, :]
    linear = scales.float()[row // 128, group // 4, row % 32, (row // 32) % 4, group % 4]
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    codes = torch.stack((packed % 16, packed // 16), dim=-1).long().flatten(1)
    expected = (lut[codes] * linear.repeat_interleave(16, dim=1) / 1024).bfloat16()
    actual = stream._dequantize_matrix(packed, scales, torch.tensor(1 / 1024))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("w4a16", [False, True])
@pytest.mark.parametrize("preload,host_pairs", [(False, 3), (True, 3), (True, 14)])
def test_striped_cache_and_restart(tmp_path, monkeypatch, preload, host_pairs, w4a16):
    _checkpoint(tmp_path, monkeypatch)
    waits = []
    event = SimpleNamespace(synchronize=lambda: waits.append("host"))
    queue = SimpleNamespace(
        record_event=lambda: event, wait_event=lambda e: waits.append("device"), synchronize=lambda: None
    )
    accel = SimpleNamespace(
        Stream=lambda device: queue, current_stream=lambda device: queue, device=nullcontext, stream=nullcontext
    )
    monkeypatch.setattr(torch, "get_device_module", lambda device: accel)
    monkeypatch.setattr(
        stream,
        "_allocate",
        lambda device: tuple(torch.empty(shape, dtype=dtype) for shape, dtype, _ in stream.PAIR_LAYOUT),
    )
    decoded = []

    def decode(tensors, scale):
        assert len(tensors) == 5 and scale.item() == 1 / 1024
        decoded.append(tensors[0].item())
        return tensors[0].bfloat16(), tensors[2].bfloat16()

    def weights(backend, router, tensors, inter, *, quantization):
        assert quantization == ("bf16" if w4a16 else "nvfp4")
        assert len(tensors) == (2 if w4a16 else 5)
        return router, tensors

    monkeypatch.setattr(stream, "_dequantize_pair", decode)
    api = SimpleNamespace(
        _resolve_backend=lambda *args: "sm120",
        _route_cute=SimpleNamespace(split_router_weight=lambda x: x),
        MultiHeadLatentMoEWeights=weights,
    )
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe.multi_head_latent_moe", SimpleNamespace(api=api))

    def run(x, weights, bias, **kwargs):
        router, tensors = weights
        assert len(x) <= 2 and x.is_contiguous()
        assert torch.equal(router[:, :, 0], bias)
        return x + tensors[0].item()

    monkeypatch.setattr(stream, "require_flashinfer", lambda: (None, run))
    config = stream.StreamConfig(tmp_path, vram_gib=2, ram_gib=host_pairs, chunk_rows=2, preload=preload, w4a16=w4a16)
    cache = stream.NVFP4Stream(config, (2, 3), torch.device("cpu"))
    bias = torch.arange(4096, dtype=torch.float32)
    bank = SimpleNamespace(
        router=SimpleNamespace(weight=bias[:, None].expand(-1, 512), expert_bias=bias), top_k=8, route_scale=5.16
    )
    x = torch.zeros(5, 16, 512)
    expected = torch.arange(8).repeat_interleave(2)
    try:
        if preload:
            cache.preload()
            cache.preload()
            assert not cache.pending and not cache.device_slots
            assert cache.stats()["disk_pairs"] == 2 + host_pairs
        for _ in range(2):
            for layer in range(2):
                y = cache.forward(layer, bank, x)
                assert torch.equal(y, (expected + 8 * layer)[None, :, None].expand_as(y))
        assert decoded == (list(range(16)) * 2 if w4a16 else [])
        assert set(cache.gpu) == {7, 15}
        assert set(cache.ram) == ({5, 6, 14} if host_pairs == 3 else set(range(16)) - {7, 15})
        assert cache.stats()["disk_pairs"] == 16 + (14 - host_pairs)
        with pytest.raises(RuntimeError, match="before the first forward"):
            cache.preload()
        assert len(cache.host_slots) <= 8 and len(cache.device_slots) == 2
        assert "host" in waits and "device" in waits
        cache.forward(0, bank, x)
        assert torch.equal(cache.forward(0, bank, x)[0, :, 0], expected)

        def fail(*args, **kwargs):
            raise RuntimeError("compute failure")

        cache.run = fail
        with pytest.raises(RuntimeError, match="compute failure"):
            cache.forward(1, bank, x)
        assert not cache.pending
        cache.run = run
        assert torch.equal(cache.forward(0, bank, x)[0, :, 0], expected)
    finally:
        cache.close()
    cache.close()
    assert not cache.ram and not cache.gpu and not cache.pending


def test_stream_mode_is_explicit_and_single_rank(tmp_path, monkeypatch):
    from vllm_omni.diffusion.models.magi2 import weight_loading

    config = SimpleNamespace(
        custom_pipeline_args={}, quantization_config=None, parallel_config=SimpleNamespace(sequence_parallel_size=2)
    )
    assert weight_loading.nvfp4_stream_config(config) is None
    config.custom_pipeline_args["magi2_nvfp4_w4a16"] = True
    with pytest.raises(ValueError, match="magi2_nvfp4_path"):
        weight_loading.nvfp4_stream_config(config)
    config.custom_pipeline_args.clear()
    config.custom_pipeline_args["magi2_nvfp4_chunk_rows"] = 8192
    with pytest.raises(ValueError, match="magi2_nvfp4_path"):
        weight_loading.nvfp4_stream_config(config)
    config.custom_pipeline_args["magi2_nvfp4_path"] = str(tmp_path)
    with pytest.raises(ValueError, match="single GPU"):
        weight_loading.nvfp4_stream_config(config)
    config.parallel_config.sequence_parallel_size = 1
    config.quantization_config = object()
    with pytest.raises(ValueError, match="without online quantization"):
        weight_loading.nvfp4_stream_config(config)
    config.quantization_config = None
    monkeypatch.setattr(weight_loading, "validate_flashinfer_moe", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="dense index"):
        weight_loading.nvfp4_stream_config(config)
    _checkpoint(tmp_path, monkeypatch)
    config.additional_config = {"magi2_nvfp4_ram_gib": -1}
    with pytest.raises(ValueError, match="ram_gib"):
        weight_loading.nvfp4_stream_config(config)
    config.custom_pipeline_args["magi2_nvfp4_ram_gib"] = 4
    assert weight_loading.nvfp4_stream_config(config).ram_gib == 4
    assert not weight_loading.nvfp4_stream_config(config).preload
    config.custom_pipeline_args["magi2_nvfp4_preload"] = "false"
    with pytest.raises(ValueError, match="preload"):
        weight_loading.nvfp4_stream_config(config)
    config.custom_pipeline_args["magi2_nvfp4_preload"] = True
    assert weight_loading.nvfp4_stream_config(config).preload
    assert not weight_loading.nvfp4_stream_config(config).w4a16
    config.custom_pipeline_args["magi2_nvfp4_w4a16"] = "false"
    with pytest.raises(ValueError, match="w4a16"):
        weight_loading.nvfp4_stream_config(config)
    config.custom_pipeline_args["magi2_nvfp4_w4a16"] = True
    assert weight_loading.nvfp4_stream_config(config).w4a16


@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4_mxfp8"])
def test_streamed_bank_rejects_npu_mx_layout(mode):
    from vllm_omni.diffusion.models.magi2.configuration import Magi2MoEConfig

    with pytest.raises(ValueError, match="NPU MX cannot be combined"):
        Magi2MoEConfig(stream_nvfp4=True, npu_precision_mode=mode)


def test_streamed_bank_only_registers_router():
    from vllm_omni.diffusion.models.magi2.modeling import Magi2MoEConfig, Magi2MultiHeadMoE
    from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

    with torch.device("meta"):
        config = Magi2MoEConfig(stream_nvfp4=True)
        bank = Magi2MultiHeadMoE(8192, config, ep_group=Magi2ParallelGroup(None, 1, 0))
        assert bank.npu_precision_mode is None
        assert set(bank.state_dict()) == {"router.weight", "router.expert_bias"}
        with pytest.raises(ValueError, match="all 16 heads"):
            Magi2MultiHeadMoE(8192, config, ep_group=Magi2ParallelGroup(None, 2, 0))


def test_only_streamed_nvfp4_requires_single_device(monkeypatch):
    from vllm_omni.diffusion.models.magi2 import weight_loading
    from vllm_omni.diffusion.models.magi2.layers.cuda import flashinfer_moe

    parallel = SimpleNamespace(ulysses_degree=1, sequence_parallel_size=1, tensor_parallel_size=1, use_hsdp=False)
    config = SimpleNamespace(
        parallel_config=parallel,
        dtype=torch.bfloat16,
        enforce_eager=True,
        weight_transfer_config=None,
        lora_application="runtime",
        lora_path=None,
        enable_sleep_mode=False,
        enable_broadcast_weight_load=False,
        host_weight_runtime_mode="disabled",
    )
    platform = weight_loading.current_omni_platform
    monkeypatch.setattr(platform, "is_cuda", lambda: True)
    monkeypatch.setattr(platform, "get_device_capability", lambda: SimpleNamespace(major=12, minor=0))
    monkeypatch.setattr(flashinfer_moe, "require_flashinfer", lambda: None)
    weight_loading.validate_flashinfer_moe(config, "nvfp4", streamed=True)
    for degree in (1, 2, 4, 8):
        parallel.ulysses_degree = parallel.sequence_parallel_size = degree
        weight_loading.validate_flashinfer_moe(config, "nvfp4")
        if degree != 1:
            with pytest.raises(ValueError, match="Ulysses 1"):
                weight_loading.validate_flashinfer_moe(config, "nvfp4", streamed=True)
    parallel.ulysses_degree = parallel.sequence_parallel_size = 1
    parallel.use_hsdp = True
    with pytest.raises(ValueError, match="no HSDP"):
        weight_loading.validate_flashinfer_moe(config, "nvfp4", streamed=True)


def test_streamed_pipeline_does_not_open_base_shards(tmp_path):
    from vllm_omni.diffusion.models.magi2.pipeline import (
        _REQUIRED_CHECKPOINT_PATHS,
        Magi2VideoPipeline,
        _resolve_checkpoint_root,
    )

    dense = tmp_path / "packed" / "dense"
    for name in _REQUIRED_CHECKPOINT_PATHS:
        path = dense / name[5:] if name.startswith("base/") else tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert not (tmp_path / "base").exists()
    assert _resolve_checkpoint_root(str(tmp_path), packed_dense=dense) == str(tmp_path.resolve())
    (dense / "audio_latent_stats.safetensors").unlink()
    with pytest.raises(ValueError, match="audio_latent_stats"):
        _resolve_checkpoint_root(str(tmp_path), packed_dense=dense)

    class DenseOnly(torch.nn.Module):
        nvfp4_stream = object()

        def load_weights(self, weights, *, expert_checkpoint_dir):
            assert expert_checkpoint_dir is None
            return {key for key, _ in weights}

    pipe = Magi2VideoPipeline.__new__(Magi2VideoPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = DenseOnly()
    pipe._parallel_group = SimpleNamespace(rank=0)
    name = "transformer.block.layers.2.mlp.moe_mlp.router.weight"
    assert pipe.load_weights([(name, torch.empty(0))]) == {name}
    with pytest.raises(RuntimeError, match="Restart the worker"):
        pipe.load_weights([])
