# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.qwen3_omni.first_frame_decoder import Qwen3OmniFirstFrameDecoder

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows,buckets", [(1, {1}), (3, {1, 2, 3}), (16, {1, 2, 4, 8}), (19, {1, 2, 4, 8})])
@torch.inference_mode()
def test_first_frame_graph_outputs_own_storage(dtype, rows, buckets):
    class Decoder(torch.nn.Linear):
        config = SimpleNamespace(num_quantizers=1)

        def forward(self, codes):
            return codes.to(dtype) * self.weight

    model = Decoder(1, 1, bias=False, device="cuda", dtype=dtype)
    model.weight.fill_(1)
    decoder = Qwen3OmniFirstFrameDecoder(model, sample_rate=24000)
    decoder.capture(rows)
    assert set(decoder._graphs) == buckets
    codes = torch.arange(rows, device="cuda").reshape(-1, 1)
    first = decoder.decode(codes)
    second = decoder.decode(codes + 32)
    assert first.dtype == second.dtype == torch.float32
    torch.testing.assert_close(first, codes.float(), rtol=0, atol=0)
    torch.testing.assert_close(second, (codes + 32).float(), rtol=0, atol=0)


@torch.inference_mode()
def test_first_frame_reload_replaces_captured_snake_buffers():
    from vllm_omni.model_executor.models.common.snake_activation import SnakeBeta

    class Decoder(torch.nn.Module):
        config = SimpleNamespace(num_quantizers=1)

        def __init__(self):
            super().__init__()
            self.snake = SnakeBeta(1)

        def forward(self, codes):
            return self.snake(codes.float())

        def load_weights(self, weights):
            loaded = set()
            for name, value in weights:
                self.get_parameter(name).copy_(value)
                loaded.add(name)
            return loaded

        def precompute_snake_caches(self):
            self.snake.precompute_exp_cache()

        def enable_time_major_conv(self):
            pass

    codec = Decoder().to("cuda")
    decoder = Qwen3OmniFirstFrameDecoder(codec, sample_rate=24000)
    codes = torch.ones((1, 1), dtype=torch.long, device="cuda")
    decoder.load_weights([("snake.alpha", torch.zeros_like(codec.snake.alpha))])
    decoder.capture(1)
    before = decoder.decode(codes)

    decoder.load_weights([("snake.alpha", torch.ones_like(codec.snake.alpha))])
    expected = codec(codes.unsqueeze(-1))[:, 0, :]
    assert not torch.allclose(before, expected)
    assert not decoder._graphs
    torch.testing.assert_close(decoder.decode(codes), expected)
    decoder.capture(1)
    torch.testing.assert_close(decoder.decode(codes), expected)
