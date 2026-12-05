# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pre-capture configured unmasked signatures on the vision stream."""

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


@torch.inference_mode()
def warm_vision_graph(vision, shapes):
    encoder = getattr(vision, "_encoder_graph", None)
    if encoder is None:
        return

    weight = vision.embeddings.patch_embedding.weight
    if weight.device.type != "npu":
        return

    runners = encoder._graph_runners
    for batch, tokens in shapes:
        if runners.captures >= runners.max_graphs:
            break
        hidden = torch.zeros((batch, tokens, vision.config.hidden_size), dtype=weight.dtype, device=weight.device)
        before = runners.captures
        encoder(hidden, None)
        logger.info(
            "[duplex-vision-graph-warmup] batch=%d tokens=%d captured=%s slots=%d/%d",
            batch,
            tokens,
            runners.captures > before,
            runners.captures,
            runners.max_graphs,
        )
