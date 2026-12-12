# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU encoder replay parity, mutable boundaries, and cached-output lifetime."""

import socket

import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"npu": "A2"})]


@pytest.fixture(scope="module")
def npu_state():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU required")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm_ascend.ops.mm_encoder_attention import AscendMMEncoderAttention

    torch.npu.set_device(0)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    parallel_state.init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="hccl"
    )
    with set_current_vllm_config(VllmConfig()), pytest.MonkeyPatch.context() as patch:
        patch.setitem(op_registry_oot, "MMEncoderAttention", AscendMMEncoderAttention)
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
        yield
    torch.npu.synchronize()
    parallel_state.destroy_model_parallel()
    parallel_state.destroy_distributed_environment()


def _initialize(module):
    generator = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if "norm" in name or "ln_post" in name:
                param.fill_(1 if name.endswith("weight") else 0)
            elif param.dim() > 1:
                param.copy_(torch.randn(param.shape, generator=generator) / param[0].numel() ** 0.5)
            else:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.02)


def _capture(manager):
    from vllm.distributed.parallel_state import graph_capture
    from vllm_ascend.worker.v2.utils import communicator_switch, torch_cuda_wrapper

    with (
        torch.inference_mode(),
        torch_cuda_wrapper(),
        communicator_switch(),
        graph_capture(device=torch.device("npu:0")),
    ):
        manager.capture(torch.npu.graph_pool_handle())


def _audio_tower():
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder

    config = Qwen3OmniMoeAudioEncoderConfig(
        d_model=128,
        encoder_attention_heads=2,
        encoder_layers=2,
        encoder_ffn_dim=256,
        downsample_hidden_size=8,
        output_dim=64,
        num_mel_bins=80,
        max_source_positions=1500,
        n_window=50,
        n_window_infer=800,
        conv_chunksize=2,
    )
    with set_default_torch_dtype(torch.bfloat16), torch.device("npu"):
        tower = Qwen3OmniMoeAudioEncoder(config)
    _initialize(tower)
    return tower


def _npu_manager(model):
    from types import SimpleNamespace

    from vllm_omni.platforms.npu.models.qwen3_omni_encoder_graphs import SingleReplayEncoderNpuGraphManager
    from vllm_omni.worker.encoder_cudagraph import install_single_replay_encoder_manager

    runner = SimpleNamespace(cudagraph_manager=object())
    install_single_replay_encoder_manager(model, model.vllm_config, torch.device("npu"), torch.bfloat16, runner)
    assert isinstance(runner.cudagraph_manager, SingleReplayEncoderNpuGraphManager)
    return runner.cudagraph_manager


def _audio_inputs(lengths, input_stride):
    features = torch.randn(80, sum(lengths) * input_stride, dtype=torch.bfloat16, device="npu")[:, ::input_stride]
    return {"input_audio_features": features, "audio_feature_lengths": torch.tensor(lengths)}


def _eager_audio(tower, inputs):
    lengths = inputs["audio_feature_lengths"].tolist()
    output_lens = tower.prepare_encoder_metadata(lengths)["aftercnn_lens"]
    features = inputs["input_audio_features"]
    return tower(features, torch.tensor(lengths, device="npu")).split(output_lens)


@pytest.mark.parametrize("input_stride", [1, 2])
def test_audio_and_vision_replay(npu_state, input_stride, monkeypatch):
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm_ascend.worker.encoder_acl_graph import update_encoder_graph_params

    import vllm_omni.platforms.npu.models.qwen3_omni_encoder_graphs as graphs_module
    from tests.model_executor.models.qwen3_omni.test_vision_encoder_cudagraph_cuda import _engine_config, _vision_config
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3Omni_VisionTransformer,
        Qwen3OmniMoeThinkerForConditionalGeneration,
    )

    tower = _audio_tower()
    with set_default_torch_dtype(torch.bfloat16), torch.device("npu"):
        visual = Qwen3Omni_VisionTransformer(vision_config=_vision_config())
    _initialize(visual)
    model = object.__new__(Qwen3OmniMoeThinkerForConditionalGeneration)
    nn.Module.__init__(model)
    model.visual = visual
    model.audio_tower = tower
    model.vllm_config = _engine_config()
    model.multimodal_config = model.vllm_config.model_config.multimodal_config
    model.visual_dim, model.multiscale_dim = 64, 128
    model._enable_image_encoder_cudagraph()
    model._enable_audio_encoder_cudagraph(model.vllm_config)
    assert model.get_encoder_cudagraph_config().modalities == ["image", "video", "audio"]
    manager = _npu_manager(model)
    # Four 13-token chunks: the 64-token budget rounds down to whole chunks.
    # The uncaptured zero budget lets vision groups skip the audio path.
    assert manager.path_token_budgets["audio"] == [0, 52]
    retained = []
    fia_updates = []
    previous: dict[str, list] = {}

    def counted_update(*args, **kwargs):
        fia_updates.append(kwargs.get("path", "default"))
        return update_encoder_graph_params(*args, **kwargs)

    monkeypatch.setattr(graphs_module, "update_encoder_graph_params", counted_update)
    try:
        _capture(manager)
        with torch.inference_mode():
            # Interleave audio and vision replays to catch FIA registry collisions
            # between the audio and default paths.
            for lengths, grids in [
                ([100, 100], [[1, 4, 4]]),
                ([80, 250], [[1, 4, 4]]),
                ([200], [[1, 2, 8], [1, 4, 4]]),
                ([101], [[2, 4, 4]]),
                ([201], [[1, 16, 16]]),
                ([200], [[1, 4, 4]]),
                ([200], [[1, 4, 4]]),
                # Three back-to-back frame-chunk replays of the largest graph.
                ([200], [[10, 8, 8]]),
                ([100, 100], [[1, 4, 4]]),
            ]:
                audio_inputs = _audio_inputs(lengths, input_stride)
                expected = _eager_audio(tower, audio_inputs)
                if lengths == [100, 100]:
                    # Same captured shapes as [200], different clip boundaries.
                    merged = tower(audio_inputs["input_audio_features"], torch.tensor([200], device="npu"))
                    assert not torch.allclose(torch.cat(expected), merged, rtol=0.016, atol=0.002)
                hits = manager.graph_hits
                fia_updates.clear()
                actual = manager.execute(audio_inputs)
                assert actual is not None
                assert manager.graph_hits == hits + len(lengths)
                if previous.get("audio") == lengths:
                    # The graph already holds these FIA lengths.
                    assert not fia_updates
                else:
                    assert fia_updates == ["audio"]
                previous["audio"] = lengths
                for got, ref in zip(actual, expected, strict=True):
                    torch.testing.assert_close(got, ref, rtol=0.016, atol=0.002)
                    retained.append((got, got.clone()))

                modality = "video" if grids[0][0] > 1 else "image"
                pixels = torch.randn(sum(t * h * w for t, h, w in grids), 384, device="npu", dtype=torch.bfloat16)
                inputs = {
                    f"{modality}_grid_thw": torch.tensor(grids),
                    "pixel_values_videos" if modality == "video" else "pixel_values": pixels,
                }
                ref = model.encoder_eager_forward(inputs)
                device_bounds = visual.prepare_encoder_metadata(grids)["cu_seqlens"].cpu().tolist()
                host_bounds = manager._host_cu_seqlens(inputs, device_bounds[-1] + 64, len(device_bounds) + 1)
                assert host_bounds[: len(device_bounds)] == device_bounds
                assert host_bounds[-1] == device_bounds[-1] + 64
                vision_hits = manager.graph_hits
                fia_updates.clear()
                parts = manager.execute(inputs)
                assert parts is not None
                if previous.get("vision") == grids:
                    assert not fia_updates
                if grids == [[10, 8, 8]]:
                    assert manager.graph_hits == vision_hits + 3
                    # Chunks of 4, 4 and 2 frames share the 64-token graph. The
                    # 2-frame tail pads with frame-sized sequences, so all
                    # three replays carry the same FIA lengths.
                    assert fia_updates == ["default"]
                previous["vision"] = grids
                got = torch.cat(parts)
                torch.testing.assert_close(got, ref, rtol=0.016, atol=0.002)
                retained.extend((part, part.clone()) for part in parts)
            # Clips all shorter than one chunk stay eager.
            assert manager.execute(_audio_inputs([99], input_stride)) is None
            for got, saved in retained:
                torch.testing.assert_close(got, saved, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        manager.clear()


def test_audio_only_replay(npu_state):
    from tests.model_executor.models.qwen3_omni.test_vision_encoder_cudagraph_cuda import _engine_config
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeThinkerForConditionalGeneration,
    )

    tower = _audio_tower()
    model = object.__new__(Qwen3OmniMoeThinkerForConditionalGeneration)
    nn.Module.__init__(model)
    model.audio_tower = tower
    model.vllm_config = _engine_config()
    model.multimodal_config = model.vllm_config.model_config.multimodal_config
    model._enable_audio_encoder_cudagraph(model.vllm_config)
    assert model.get_encoder_cudagraph_config().modalities == ["audio"]
    manager = _npu_manager(model)
    try:
        _capture(manager)
        with torch.inference_mode():
            for lengths in ([200], [80, 250], [150, 100], [200]):
                inputs = _audio_inputs(lengths, 1)
                hits = manager.graph_hits
                actual = manager.execute(inputs)
                assert actual is not None
                assert manager.graph_hits == hits + len(lengths)
                for got, ref in zip(actual, _eager_audio(tower, inputs), strict=True):
                    torch.testing.assert_close(got, ref, rtol=0.016, atol=0.002)
    finally:
        torch.npu.synchronize()
        manager.clear()


@pytest.mark.parametrize(
    "enabled,explicit,mode,estimate,expected,profiled",
    [
        (True, None, "PIECEWISE", True, 6, True),
        (False, None, "PIECEWISE", True, 10, False),
        (True, 10, "PIECEWISE", True, 10, False),
        (True, None, "NONE", True, 10, False),
        (True, None, "PIECEWISE", False, 10, False),
    ],
)
def test_npu_encoder_memory_reservation(monkeypatch, enabled, explicit, mode, estimate, expected, profiled):
    from types import SimpleNamespace
    from unittest.mock import Mock

    pytest.importorskip("vllm_ascend")
    from vllm import envs
    from vllm.config import CUDAGraphMode

    from vllm_omni.platforms.npu.worker.base import NPUWorker, OmniNPUWorkerBase

    monkeypatch.setattr(NPUWorker, "determine_available_memory", lambda self: 10 << 30)
    monkeypatch.setattr(envs, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", estimate, raising=False)
    profile = Mock(return_value=4 << 30)
    worker = object.__new__(OmniNPUWorkerBase)
    worker.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mm_encoder=enabled, cudagraph_mode=CUDAGraphMode[mode])
    )
    worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=explicit)
    monkeypatch.setattr(worker, "_profile_encoder_cudagraph_memory", profile)
    worker.model_runner = SimpleNamespace(get_model=lambda: SimpleNamespace(encoder_cudagraph_single_replay=True))
    assert worker.determine_available_memory() == expected << 30
    assert profile.called == profiled
