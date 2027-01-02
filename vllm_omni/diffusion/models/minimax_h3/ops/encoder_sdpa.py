# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""cuDNN attention for the native H3 Qwen encoder."""

from functools import lru_cache
from weakref import finalize

import torch
import torch.nn.functional as F


@lru_cache(maxsize=32)
def _plan(device, stream, layouts, causal):
    try:
        import cudnn
    except ImportError:
        return None

    graph_error = getattr(cudnn, "cudnnGraphNotSupportedError", RuntimeError)
    errors = (graph_error, RuntimeError) if graph_error is not RuntimeError else (RuntimeError,)
    with torch.accelerator.device_index(device.index):
        handle = cudnn.create_handle()
        cudnn.set_stream(handle, stream)
        graph = cudnn.pygraph(
            io_data_type=cudnn.data_type.BFLOAT16,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            handle=handle,
        )
        finalize(graph, cudnn.destroy_handle, handle)
        q, k, v = [
            graph.tensor(name=name, dim=shape, stride=stride, data_type=cudnn.data_type.BFLOAT16)
            for name, (shape, stride) in zip("qkv", layouts)
        ]
        shape, stride = layouts[0]
        out, _ = graph.sdpa(
            name="attn", q=q, k=k, v=v, is_inference=True, attn_scale=shape[-1] ** -0.5, use_causal_mask=causal
        )
        out.set_output(True).set_dim(shape).set_stride(stride)
        try:
            graph.validate()
            graph.build_operation_graph()
            graph.create_execution_plans([cudnn.heur_mode.A])
            graph.check_support()
            for index in range(graph.get_execution_plan_count()):
                if graph.get_plan_name_at_index(index).startswith("eng8_"):
                    graph.build_plan_at_index(index)
                    size = graph.get_workspace_size_plan_at_index(index)
                    return graph, handle, (q, k, v, out), index, size
        except errors:
            return None
    return None


def encoder_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, is_causal: bool) -> torch.Tensor:
    if (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and torch.backends.cuda.cudnn_sdp_enabled()
        and torch.backends.cudnn.version() == 92400
        and torch.cuda.get_device_capability(q.device) == (9, 0)
        and not torch.is_grad_enabled()
    ):
        layouts = tuple((t.shape, t.stride()) for t in (q, k, v))
        plan = _plan(q.device, torch.cuda.current_stream(q.device).cuda_stream, layouts, is_causal)
        if plan is not None:
            graph, handle, tensors, index, size = plan
            output = torch.empty_strided(q.shape, q.stride(), device=q.device, dtype=q.dtype)
            workspace = torch.empty(size, device=q.device, dtype=torch.uint8)
            graph.execute_plan_at_index(dict(zip(tensors, (q, k, v, output))), workspace, index, handle=handle)
            return output
    return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=is_causal)
