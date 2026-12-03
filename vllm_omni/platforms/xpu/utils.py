from contextlib import contextmanager
from functools import partial

import torch
from vllm.utils.torch_utils import is_torch_equal_or_newer


def supports_xpu_graph() -> bool:
    """Whether the installed torch ships ``torch.xpu`` graph capture.

    Local copy of the retired ``vllm.utils.torch_utils.supports_xpu_graph``
    (@ 62d4bc3c7e, vLLM v0.34.0; removed upstream after eff4de9be3). Same
    gate, built on ``is_torch_equal_or_newer`` which every supported vLLM
    ships, so XPU installs on vLLM 0.34 and on the 0.35 line share one path.
    """
    return is_torch_equal_or_newer("2.11.0.dev")


@contextmanager
def torch_cuda_wrapper():
    # Use partial() so callables differ from torch.xpu.* (Dynamo registration).
    torch.cuda.Stream = torch.xpu.Stream
    torch.cuda.default_stream = partial(torch.xpu.current_stream)
    torch.cuda.current_stream = partial(torch.xpu.current_stream)
    torch.cuda.stream = partial(torch.xpu.stream)
    torch.cuda.set_stream = partial(torch.xpu.set_stream)
    torch.cuda.set_device = partial(torch.xpu.set_device)

    # torch.xpu.Event does not accept the ``blocking`` or ``external`` kwargs
    # that torch.cuda.Event supports (vLLM 0.34 drops both the same way).
    def _xpu_event(*args, blocking=None, external=None, **kwargs):
        return torch.xpu.Event(*args, **kwargs)

    torch.cuda.Event = _xpu_event
    if supports_xpu_graph():
        torch.cuda.graph = partial(torch.xpu.graph)
        torch.cuda.CUDAGraph = torch.xpu.XPUGraph
        torch.cuda.graph_pool_handle = partial(torch.xpu.graph_pool_handle)
        torch.cuda.is_current_stream_capturing = torch.xpu.is_current_stream_capturing
    yield
