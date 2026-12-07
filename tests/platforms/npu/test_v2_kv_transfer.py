# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 page-copy buffers must not be mistaken for logical K/V pairs."""

from unittest.mock import MagicMock

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.omni, *hardware_marks(res={"npu": "A3"}, num_cards=1)]

pytest.importorskip("vllm_ascend")


def _make_kv_cache_config(layer_names: list[str]):
    from vllm.v1.kv_cache_interface import KVCacheConfig

    try:
        from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec

        group = KVCacheGroupSpec(
            layer_names=layer_names,
            kv_cache_spec=FullAttentionSpec(block_size=2, num_kv_heads=2, head_size=4, dtype=torch.float32),
        )
    except ImportError:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        from vllm.v1.kv_cache_interface import KVCacheGroup

        from vllm_omni.v1_compat.kv_specs import FullAttentionSpec

        spec = FullAttentionSpec(block_size=2, num_kv_heads=2, head_size=4, dtype=torch.float32)
        group = KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec) for name in layer_names})
    return KVCacheConfig(num_blocks=3, kv_cache_tensors=[], kv_cache_groups=[group])


def test_bound_kv_export_preserves_pairs_and_shared_layer_positions():
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVTransferManager
    from vllm_omni.platforms.npu.worker.npu_omni_model_runner import _bound_kv_caches_for_transfer

    names = [f"model.layers.{i}.self_attn.attn" for i in range(4)]
    first = torch.arange(3 * 2 * 2 * 4).reshape(3, 2, 2, 4).float()
    second = first + 100
    pairs = [(first, first + 1000), (second, second + 1000)]
    context = {name: MagicMock(kv_cache=pairs[i // 2]) for i, name in enumerate(names)}
    context["vision.attn"] = MagicMock(kv_cache=torch.empty(0))
    config = _make_kv_cache_config([names[0], names[2]])
    bound = _bound_kv_caches_for_transfer(context, config, {names[1]: names[0], names[3]: names[2]})
    assert len(bound) == 4
    assert bound[0] is bound[1] is pairs[0]
    assert bound[2] is bound[3] is pairs[1]

    manager = object.__new__(OmniKVTransferManager)
    exported = manager._extract_kv_cache("test", [2, 0, 1], 5, bound, 2, "auto")
    assert exported is not None
    for index, (key, value) in enumerate(bound):
        for name, tensor in (("key_cache", key), ("value_cache", value)):
            expected = torch.cat([tensor[2], tensor[0], tensor[1]])[:5]
            torch.testing.assert_close(exported.layer_blocks[name][index], expected)
