# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks of MAGI-2 MXFP8 projection packing and NPU call conventions."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_omni.diffusion.models.magi2.modeling import ForwardContext, Magi2GroupedLinear

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize("num_modality", [1, 3])
@torch.no_grad()
def test_mx_projections_reuse_counts_and_current_dlo_buffers(monkeypatch, num_modality):
    # The second modality is empty. Filtering it out would select the wrong weight for the last row.
    sizes = ForwardContext(torch.tensor([0, 0, 2]), 3, [3]).sizes
    assert sizes == [2, 0, 1]
    assert sizes.group_size.dtype == torch.int32
    assert sizes.npu_group_counts.dtype == torch.int64

    def quantize(x, *, dst_type):
        assert dst_type == torch.float8_e4m3fn
        return x, torch.ones(len(x), x.shape[1] // 64, 2)

    def matmul(x, weight, scale, **kwargs):
        return (x @ weight) * scale.flatten()[0]

    def grouped(x, weight, *, scale, group_list, per_token_scale, **kwargs):
        assert group_list is sizes.npu_group_counts
        assert (kwargs["group_type"], kwargs["group_list_type"], kwargs["split_item"]) == (0, 1, 2)
        assert len(per_token_scale[0]) == len(x[0])
        groups = zip(x[0].split(sizes), weight[0], scale[0], strict=True)
        return [torch.cat([matmul(rows, w, s) for rows, w, s in groups])]

    npu = SimpleNamespace(
        float8_e4m3fn=torch.float8_e4m3fn,
        float8_e8m0fnu=object(),
        npu_dynamic_mx_quant=Mock(side_effect=quantize),
        npu_quant_matmul=Mock(side_effect=matmul),
        npu_grouped_matmul=Mock(side_effect=grouped),
    )
    with patch.dict(sys.modules, {"torch_npu": npu}):
        from vllm_omni.diffusion.models.magi2.layers.npu import linear_quant

        monkeypatch.setattr(linear_quant, "current_omni_platform", SimpleNamespace(device_type="cpu"))
        gate = Magi2GroupedLinear(64, 8, num_modality, dtype=torch.float32)
        gate_weight = gate.weight
        attention = SimpleNamespace(
            linear_qkv=Magi2GroupedLinear(64, 128, num_modality, parallel_mode="column", splits=(64, 32, 32)),
            linear_proj=Magi2GroupedLinear(128, 64, num_modality, parallel_mode="row"),
            linear_g=gate,
        )
        originals = attention.linear_qkv, attention.linear_proj
        references = []
        for source in originals:
            assert source.quant_method is None
            for index, weight in enumerate(source.weight.chunk(num_modality)):
                weight.fill_(index + 1)
            rows = torch.ones((3, source.in_features), dtype=torch.bfloat16)
            references.append((rows, source(rows, sizes)))

        with torch.inference_mode():
            linear_quant.finalize_mx_projections(SimpleNamespace(layers=[SimpleNamespace(attention=attention)]))
        assert attention.linear_qkv is originals[0] and attention.linear_proj is originals[1]
        assert attention.linear_qkv.qkv_splits == (64, 32, 32)
        assert attention.linear_proj.parallel_mode == "row"
        assert attention.linear_g is gate and gate.weight is gate_weight and gate.quant_method is None
        assert npu.npu_dynamic_mx_quant.call_count == 2 * num_modality
        for layer, (rows, expected) in zip(originals, references, strict=True):
            assert isinstance(layer.quant_method, linear_quant.GroupedMXFP8Method)
            assert set(dict(layer.named_buffers())) == {"weight", "weight_scale"}
            assert not layer.state_dict()
            assert not layer.weight.is_inference() and not layer.weight_scale.is_inference()
            npu.npu_dynamic_mx_quant.reset_mock()
            assert torch.equal(layer(rows, sizes), expected)
            assert layer(rows[:0], sizes).shape == (0, layer.out_features)
            npu.npu_dynamic_mx_quant.assert_called_once()
            layer.weight = torch.zeros_like(layer.weight)
            assert not torch.count_nonzero(layer(rows, sizes))
            layer.weight = torch.ones_like(layer.weight)
            layer.weight_scale = torch.zeros_like(layer.weight_scale)
            assert not torch.count_nonzero(layer(rows, sizes))

        assert npu.npu_grouped_matmul.call_count == (6 if num_modality == 3 else 0)
        assert npu.npu_quant_matmul.call_count == (6 if num_modality == 1 else 0)
