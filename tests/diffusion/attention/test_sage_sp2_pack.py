# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"cuda": "H100"})
@pytest.mark.parametrize("heads", [10, 20])
@pytest.mark.parametrize(("length", "pages"), [(159, [1]), (329, [1, 2, 1])])
def test_sage_sp2_packs_pages_and_masks_tail(heads, length, pages):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Sage SP2 packing requires SM90")
    pytest.importorskip("triton.experimental.gluon")
    from vllm_omni.experimental.ar_diffusion.kv_cache.sage_sp2_pack import launch_k, launch_v, v_configurations

    generator = torch.Generator(device="cuda").manual_seed(42)
    shape = (3, 160, heads, 128)
    key = torch.randint(-110, 111, shape, device="cuda", generator=generator).to(torch.bfloat16)
    key[..., 0] = torch.tensor([111, 115, 119], device="cuda")[:, None, None] + 2 * torch.arange(heads, device="cuda")
    value = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
    value[1, 0, 0, :2] = torch.tensor([-512, 512], device="cuda")
    saved_key, saved_value = key.clone(), value.clone()
    table = torch.tensor([pages], dtype=torch.int32, device="cuda")
    tiles = (length + 127) // 128
    padded = tiles * 128
    key_out = torch.empty((1, length, heads, 128), device="cuda", dtype=torch.int8)
    scale_out = torch.empty((1, heads, tiles), device="cuda", dtype=torch.float32)
    value_out = torch.empty((1, 128, heads, padded), device="cuda", dtype=torch.float8_e4m3fn)
    launch_k(key, table, key_out, scale_out, length, 4)
    launch_v(value, table, value_out, length, v_configurations()["32x128w4"])

    key_rows = saved_key.index_select(0, table[0]).flatten(0, 1)[:length].float()
    key_tiles = torch.nn.functional.pad(key_rows, (0, 0, 0, 0, 0, padded - length)).view(tiles, 128, heads, 128)
    maximum = key_tiles.abs().amax((1, 3), keepdim=True)
    expected_key = (key_tiles * (127.0 / maximum)).round().to(torch.int8).view(1, padded, heads, 128)[:, :length]
    torch.testing.assert_close(key_out, expected_key, rtol=0, atol=0)
    torch.testing.assert_close(scale_out, (maximum.view(tiles, heads).T / 127.0)[None], rtol=1e-6, atol=0)

    value_rows = saved_value.index_select(0, table[0]).flatten(0, 1)[:length]
    value_rows = torch.nn.functional.pad(value_rows, (0, 0, 0, 0, 0, padded - length))
    permutation = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15]
    reordered = value_rows.view(-1, 16, heads, 128)[:, permutation].view(padded, heads, 128)
    expected_value = reordered.permute(2, 1, 0)[None].clamp(-448, 448).to(torch.float8_e4m3fn)
    assert torch.equal(value_out.view(torch.uint8), expected_value.view(torch.uint8))
    assert torch.equal(key, saved_key) and torch.equal(value, saved_value)
