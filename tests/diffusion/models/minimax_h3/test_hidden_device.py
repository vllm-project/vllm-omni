# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import weakref

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3
from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
from vllm_omni.diffusion.models.minimax_h3.encoder_config import EncoderWeightTransfer
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def encoder():
    obj = MiniMaxH3Qwen3VLEncoder("unused", device=torch.device("cpu"), load_model=False)
    obj.weight = torch.nn.Parameter(torch.ones(4))
    obj.text_model = torch.nn.Identity()
    return obj


@pytest.fixture
def pipeline(mocker, encoder):
    obj = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(obj)
    obj.device = mocker.Mock(type="npu")
    obj.text_encoder = encoder
    obj._model_cpu_offload_modules = []
    obj._encoder_weight_transfer = EncoderWeightTransfer.OFF
    obj._uses_manual_component_offload = mocker.Mock(return_value=True)
    return obj


@pytest.mark.parametrize("device_output", [False, True])
def test_encoder_return_placement(mocker, encoder, device_output):
    cpu = torch.ones(4)
    hidden = mocker.Mock(cpu=mocker.Mock(return_value=cpu))
    mocker.patch.object(encoder, "_encode", return_value=hidden)
    result = encoder.encode_ids(torch.arange(4), return_on_device=device_output)
    assert result is (hidden if device_output else cpu)
    assert hidden.cpu.call_count == int(not device_output)


@pytest.mark.parametrize("device_output", [False, True])
def test_forward_forwards_opt_in_only(mocker, encoder, device_output):
    encode = mocker.patch.object(encoder, "encode_ids")
    encoder(torch.arange(4), return_on_device=device_output)
    assert ("return_on_device" in encode.call_args.kwargs) is device_output
    if device_output:
        assert encode.call_args.kwargs["return_on_device"] is True


@pytest.mark.parametrize(
    "device_type,branch,packed",
    [(device, branch, False) for device in ("npu", "cuda") for branch in ("manual", "sequential", "resident")]
    + [("npu", "manual", True)],
)
def test_pipeline_routing_and_input_ownership(mocker, pipeline, encoder, device_type, branch, packed):
    events = []
    hidden = torch.ones(4)
    load = mocker.patch.object(encoder, "load_to_device", side_effect=lambda: events.append("load"))
    offload = mocker.patch.object(encoder, "offload_to_cpu", side_effect=lambda: events.append("offload"))
    prepare = mocker.patch.object(encoder, "prepare_packed_offload", side_effect=lambda: events.append("prepare"))

    def encode_hidden(*args, **kwargs):
        events.append("encode")
        return hidden

    encode = mocker.patch.object(
        encoder,
        "forward" if branch == "sequential" else "encode_ids",
        side_effect=encode_hidden,
    )
    pipeline.device = mocker.Mock(type=device_type)
    pipeline._model_cpu_offload_modules = [encoder] if branch == "sequential" else []
    pipeline._uses_manual_component_offload.return_value = branch == "manual"
    pipeline._encoder_weight_transfer = EncoderWeightTransfer.PACKED if packed else EncoderWeightTransfer.OFF
    kwargs = {"pixel_values": torch.zeros(1)}

    assert pipeline._encode_text_hidden(torch.arange(4), kwargs) is hidden
    assert set(kwargs) == {"pixel_values"}
    assert encode.call_args.kwargs.get("return_on_device", False) is (device_type == "npu")
    assert prepare.call_count == int(packed)
    assert load.call_count == int(branch != "sequential")
    assert offload.call_count == int(branch == "manual")
    if packed:
        assert events == ["prepare", "load", "encode", "offload"]


@pytest.mark.parametrize("branch", ["manual", "sequential"])
@pytest.mark.parametrize("fail", [False, True])
def test_real_module_hooks_and_component_cleanup(mocker, pipeline, encoder, branch, fail):
    load = mocker.patch.object(encoder, "load_to_device", return_value=None)

    def offload():
        encoder.weight.data = torch.empty(0)

    release = mocker.patch.object(encoder, "offload_to_cpu", side_effect=offload)
    mocker.patch.object(
        encoder,
        "_encode",
        side_effect=RuntimeError("encode failed") if fail else lambda ids, **kw: encoder.weight + ids,
    )
    if branch == "sequential":
        pipeline._model_cpu_offload_modules = [encoder]
        encoder.register_forward_pre_hook(lambda module, args: module.load_to_device())
        encoder.register_forward_hook(lambda module, args, out: module.offload_to_cpu(), always_call=True)
    if fail:
        with pytest.raises(RuntimeError, match="encode failed"):
            pipeline._encode_text_hidden(torch.arange(4), {})
    else:
        hidden = pipeline._encode_text_hidden(torch.arange(4), {})
        assert torch.equal(hidden, torch.arange(4) + 1)
    assert encoder.weight.numel() == 0
    load.assert_called_once_with()
    release.assert_called_once_with()


@pytest.mark.parametrize(
    "device_type,rank,tp_size", [("npu", 0, 1), ("npu", 0, 2), ("npu", 1, 2), ("npu", 2, 2), ("cuda", 1, 2)]
)
def test_encode_prompt_preserves_backend_hidden_lifetime(mocker, pipeline, device_type, rank, tp_size):
    expected_hidden = torch.arange(12).reshape(3, 4).to(torch.bfloat16)
    expected_tags = torch.tensor([0, 1, 2])
    output_ref = None

    def encode(*args):
        nonlocal output_ref
        hidden = expected_hidden.clone()
        output_ref = weakref.ref(hidden)
        return hidden

    def broadcast(tensor, *, dtype, device):
        if dtype == torch.bfloat16:
            if rank == 0 or (device_type != "npu" and rank < tp_size):
                assert output_ref is not None and tensor is output_ref()
            else:
                assert tensor is None and (output_ref is None or output_ref() is None)
            return expected_hidden.clone()
        assert dtype == torch.long
        assert tensor is None if rank != 0 else torch.equal(tensor, expected_tags)
        return expected_tags.clone()

    pipeline.device = mocker.Mock(type=device_type)
    pipeline.text_encoder_tp_size = tp_size
    pipeline.tokenizer = object()
    pipeline.processor = mocker.Mock(image_processor=mocker.Mock(merge_size=2))
    pipeline._distribute_encode_inputs = mocker.Mock(return_value=torch.tensor([1, 2, 3]))
    pipeline._encode_text_hidden = mocker.Mock(side_effect=encode)
    prepared = mocker.Mock(images=[], qwen_videos=[], prompt="test", condition_labels=[], video_timestamps=[])
    mocker.patch.object(pipeline_minimax_h3, "_broadcast_rank0_result", return_value=False)
    mocker.patch.object(pipeline_minimax_h3, "_publish_any_rank_exception")
    mocker.patch.object(pipeline_minimax_h3, "_dit_cpu_rank_world", return_value=(None, rank, max(rank + 1, tp_size)))
    mocker.patch.object(pipeline_minimax_h3, "_broadcast_tensor", side_effect=broadcast)
    mocker.patch.object(
        pipeline_minimax_h3, "build_minimax_h3_presentation", return_value=(torch.tensor([1, 2, 3]), expected_tags)
    )

    hidden, tags = pipeline.encode_prompt(prepared if rank == 0 else None)
    assert torch.equal(hidden, expected_hidden) and torch.equal(tags, expected_tags)
    assert pipeline._encode_text_hidden.call_count == int(rank < tp_size)
