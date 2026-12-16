# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The WinoVae launchers refuse operands their kernels cannot take (wrong device, off alignment, too short,
an output overlapping an input) before anything launches, and the cuDNN convs keep per-stream state.

Each launcher test replaces the kernel it would launch with a stub that fails the test, so a passing test also
shows nothing was launched."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.distributed.autoencoders.wino_vae.operands import check_device, check_disjoint

_cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA kernels")
cuda_op = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    pytest.mark.nvidia_only,
    *hardware_marks(res={"cuda": ["L4", "H100", "B200"]}, num_cards=1),
    _cuda,
]
cpu_op = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _marked(marks):
    def apply(fn):
        for mark in reversed(marks):
            fn = mark(fn)
        return fn

    return apply


cuda_test, cpu_test = _marked(cuda_op), _marked(cpu_op)


def _never(*args, **kwargs):
    raise AssertionError("a kernel was launched with operands the launcher should have refused")


# ---------------------------------------------------------------------------
# The checks themselves (CPU)
# ---------------------------------------------------------------------------


@cpu_test
def test_disjoint_views_pass_and_overlaps_are_named() -> None:
    buf = torch.zeros(64)
    check_disjoint({"out": buf[32:]}, {"x": buf[:32]})
    with pytest.raises(ValueError, match="out overlaps the input x"):
        check_disjoint({"out": buf[16:48]}, {"x": buf[:32]})
    with pytest.raises(ValueError, match="a overlaps the output b"):
        check_disjoint({"a": buf[:8], "b": buf[4:12]}, {})
    # A strided view reaches its last element, not past it: [0, 2, .., 30] ends before 31.
    check_disjoint({"out": buf[31:40]}, {"x": buf[:31:2]})
    with pytest.raises(ValueError, match="overlaps"):
        check_disjoint({"out": buf[30:40]}, {"x": buf[:31:2]})
    # The very same view is an overlap too: no kernel runs in place.
    with pytest.raises(ValueError, match="out overlaps the input x"):
        check_disjoint({"out": buf[:16]}, {"x": buf[:16]})
    check_disjoint({"out": buf[:0]}, {"x": buf[:8]})  # an empty output touches nothing


@cpu_test
def test_cpu_operands_are_refused() -> None:
    with pytest.raises(ValueError, match="CUDA tensors"):
        check_device(torch.device("cpu"), x=torch.zeros(1))


# ---------------------------------------------------------------------------
# The launchers (CUDA)
# ---------------------------------------------------------------------------

T, P, C = 2, 4, 16


def _bf16(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, device="cuda").to(torch.bfloat16)


def _shifted(shape: tuple[int, ...], elements: int, dtype=torch.bfloat16) -> torch.Tensor:
    """A contiguous ``shape`` tensor starting ``elements`` into its allocation (2-byte aligned for one)."""
    n = 1
    for s in shape:
        n *= s
    return torch.zeros(n + elements, device="cuda", dtype=dtype)[elements:].view(shape)


@pytest.fixture
def norm_never_launches(monkeypatch: pytest.MonkeyPatch):
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import jit_norm

    monkeypatch.setattr(jit_norm, "_kernel_api", lambda: (type("K", (), {"launch": staticmethod(_never)}), _never))
    return jit_norm


def _wino_args(**overrides):
    args = dict(
        x=_bf16(T, P, C),
        m=None,
        residual=None,
        in_bias=None,
        cache=None,
        gamma=_bf16(C),
        bias=None,
        scale=1.0,
        frames=T,
    )
    args.update(overrides)
    return args


@pytest.mark.parametrize(
    "case, match",
    [
        ("x off 16 bytes", "x must be 16-byte aligned"),
        ("one-value gamma", r"gamma must be a contiguous \[16\] tensor"),
        ("inputs on the CPU", "inputs is on cpu"),
        ("inputs one vector into x", "inputs overlaps the input x"),
        ("gamma on the CPU", "gamma is on cpu"),
    ],
)
@cuda_test
def test_wino_norm_silu_refuses_before_launch(norm_never_launches, case: str, match: str) -> None:
    jit_norm = norm_never_launches
    d_shape = (4, T // 2, P, C)
    if case == "x off 16 bytes":
        args = _wino_args(x=_shifted((T, P, C), 1))
    elif case == "one-value gamma":
        args = _wino_args(gamma=_bf16(1))
    elif case == "inputs on the CPU":
        args = _wino_args(inputs=torch.empty(d_shape, dtype=torch.bfloat16))
    elif case == "inputs one vector into x":
        buf = torch.zeros(T * P * C + 4 * P * C, device="cuda", dtype=torch.bfloat16)
        args = _wino_args(x=buf[: T * P * C].view(T, P, C), inputs=buf[8 : 8 + 4 * P * C].view(d_shape))
    else:
        args = _wino_args(gamma=torch.ones(C, dtype=torch.bfloat16))
    inputs = args.pop("inputs", None)
    with pytest.raises(ValueError, match=match):
        jit_norm.wino_norm_silu(**args, return_sum=False, inputs=inputs)


@cuda_test
def test_rows_and_add_refuse_before_launch(norm_never_launches) -> None:
    jit_norm = norm_never_launches
    x = _bf16(P, C)
    with pytest.raises(ValueError, match="out overlaps the input x"):
        jit_norm.rms_norm_silu_rows(x, _bf16(C), None, 1.0, out=x, return_sum=False)
    with pytest.raises(ValueError, match=r"bias must be a contiguous \[16\] tensor"):
        jit_norm.add_bias_and_residual(_bf16(T, P, C), None, _bf16(8), None, T, 2, 2)
    frames = _bf16(T, P, C)
    with pytest.raises(ValueError, match="out overlaps the input residual"):
        jit_norm.add_bias_and_residual(_bf16(T, P, C), None, None, frames, T, 2, 2, out=frames)


@cuda_test
def test_shapes_the_kernels_would_misread_are_refused(norm_never_launches) -> None:
    """Operands that pass a size or area check but that the kernel would index past: an expanded row input (read as
    packed rows), a negative pad (fewer positions allocated than written), and two frame layouts of equal area but
    different shape (positions mapped by row and column through both)."""
    jit_norm = norm_never_launches
    rows = _bf16(1, C).expand(32, C)
    with pytest.raises(ValueError, match=r"x must be a contiguous \[N, C\] tensor"):
        jit_norm.rms_norm_silu_rows(rows, _bf16(C), None, 1.0, return_sum=False)
    with pytest.raises(ValueError, match="pad_h and pad_w must be non-negative"):
        jit_norm.add_bias_and_residual(_bf16(T, P, C), None, None, None, T, 2, 2, pad_h=-1)
    products = jit_norm.FrameGeometry(2, 8, 4, 8, 1, 0)  # 2 x 8 logical, one halo row on each side
    inputs = jit_norm.FrameGeometry(8, 2, 8, 4, 0, 1)  # 8 x 2 logical: the same area
    m = [torch.zeros(1, products.frame, C, device="cuda", dtype=torch.float16) for _ in range(4)]
    with pytest.raises(ValueError, match="must describe the same height x width frame"):
        jit_norm.wino_norm_silu(
            None,
            m,
            None,
            None,
            None,
            _bf16(C),
            None,
            1.0,
            T,
            return_sum=False,
            fp16_inputs=True,
            products_geometry=products,
            inputs_geometry=inputs,
        )


@cuda_test
def test_cudnn_conv_refuses_a_bias_or_dtype_the_graph_would_misread(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import cudnn_conv

    monkeypatch.setattr(cudnn_conv, "_Conv", _never)
    x = _bf16(1, C, 4, 4).contiguous(memory_format=torch.channels_last)
    w = _bf16(C, C, 3, 3).contiguous(memory_format=torch.channels_last)
    args = ((1, 1), (1, 1), (1, 1))
    with pytest.raises(ValueError, match=r"bias must be a \[16\] tensor"):
        cudnn_conv.conv_frontend(x, w, _bf16(C // 2), *args)
    with pytest.raises(ValueError, match="bias is torch.float32"):
        cudnn_conv.conv_frontend(x, w, torch.zeros(C, device="cuda"), *args)
    with pytest.raises(ValueError, match="w is torch.float16"):
        cudnn_conv.conv_frontend(x, w.half(), None, *args)
    with pytest.raises(ValueError, match="does not fit x"):
        cudnn_conv.conv_frontend(x, _bf16(C, C // 2, 3, 3).contiguous(memory_format=torch.channels_last), None, *args)


@cuda_test
def test_unpatchify_refuses_before_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.kernels import frame_ops

    monkeypatch.setattr(frame_ops, "_unpatchify_clamp_kernel", _never)
    cl = torch.channels_last_3d
    out = torch.zeros(1, 4, 2, 4, 4, device="cuda", dtype=torch.bfloat16).contiguous(memory_format=cl)
    chunk = torch.zeros(1, 4, 1, 4, 4, dtype=torch.bfloat16).contiguous(memory_format=cl)
    with pytest.raises(ValueError, match="chunk is on cpu"):
        frame_ops.unpatchify_clamp_into(chunk, out, 0, 1)
    # The chunk is the first frame of out itself: the kernel would read what it writes.
    with pytest.raises(ValueError, match="out overlaps the input chunk"):
        frame_ops.unpatchify_clamp_into(out[:, :, :1], out, 1, 1)


@cuda_test
def test_spatial_out_refuses_before_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.kernels import spatial_winograd

    monkeypatch.setattr(spatial_winograd, "_output_kernel", _never)
    frames = _bf16(1, 4, 4, C)
    m = torch.zeros(16, 4, C, dtype=torch.float16)
    with pytest.raises(ValueError, match="m is on cpu"):
        spatial_winograd.wino_spatial_out(m, frames, 1, 0, 2)
    with pytest.raises(ValueError, match="run on CUDA tensors, got cpu"):
        spatial_winograd.wino_spatial_out(m.cuda(), frames.cpu(), 1, 0, 2)
    buf = torch.zeros(16 * 4 * C, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="frames overlaps the input m"):
        spatial_winograd.wino_spatial_out(buf.view(16, 4, C), buf[: 16 * C].view(1, 4, 4, C), 1, 0, 2)


@cuda_test
def test_cudnn_conv_refuses_an_output_over_its_input(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import cudnn_conv

    monkeypatch.setattr(cudnn_conv, "_Conv", _never)
    x = _bf16(1, C, 4, 4).contiguous(memory_format=torch.channels_last)
    w = _bf16(C, C, 3, 3).contiguous(memory_format=torch.channels_last)
    with pytest.raises(ValueError, match="out overlaps the input x"):
        cudnn_conv.conv_frontend(x, w, None, (1, 1), (1, 1), (1, 1), out=x)
    with pytest.raises(ValueError, match="w is on cpu"):
        cudnn_conv.conv_frontend(x, w.cpu(), None, (1, 1), (1, 1), (1, 1))


@cuda_test
def test_cudnn_conv_keeps_a_workspace_per_stream(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Two streams running the same conv shape back to back, neither waiting for the other: each has its own
    scratch, the thread's one handle is pointed at each in turn, and both get the right result."""
    import torch.nn.functional as F

    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import cudnn_conv

    if not cudnn_conv.cudnn_frontend_available():
        pytest.fail("nvidia-cudnn-frontend (a declared requirement) does not import", pytrace=False)
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(cudnn_conv, "_plan_choices", None)
    cudnn_conv.clear_plans()
    torch.manual_seed(0)
    cl = torch.channels_last_3d
    x = [_bf16(1, 64, 3, 32, 32).contiguous(memory_format=cl) for _ in range(2)]
    w = (0.1 * torch.randn(64, 64, 3, 3, 3, device="cuda")).to(torch.bfloat16).contiguous(memory_format=cl)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    got = []
    try:
        for stream, xi in zip(streams, x):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                got.append(cudnn_conv.conv_frontend(xi, w, None, (1, 1, 1), (0, 1, 1), (1, 1, 1)))
        torch.accelerator.synchronize()
        (entry,) = cudnn_conv._convs.values()
        ids = [s.cuda_stream for s in streams]
        assert set(entry.workspaces) == set(ids)
        assert entry.workspaces[ids[0]].data_ptr() != entry.workspaces[ids[1]].data_ptr()
        device = torch.accelerator.current_device_index()
        assert cudnn_conv._handle(device, ids[0]) is cudnn_conv._handle(device, ids[1])
        for xi, gi in zip(x, got):
            ref = F.conv3d(xi.float(), w.float(), None, 1, (0, 1, 1))
            assert ((gi.float() - ref).norm() / ref.norm()).item() < 5e-3
    finally:
        cudnn_conv.clear_plans()


@cuda_test
def test_cudnn_conv_captures_into_a_cuda_graph(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """A conv that ran eagerly once captures into a CUDA graph: the capture runs on a stream of its own, and no
    cuDNN handle is created for it (that would invalidate the capture). The replay writes the eager result."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import cudnn_conv

    if not cudnn_conv.cudnn_frontend_available():
        pytest.fail("nvidia-cudnn-frontend (a declared requirement) does not import", pytrace=False)
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(cudnn_conv, "_plan_choices", None)
    cudnn_conv.clear_plans()
    torch.manual_seed(0)
    cl = torch.channels_last_3d
    x = _bf16(1, 64, 3, 32, 32).contiguous(memory_format=cl)
    w = (0.1 * torch.randn(64, 64, 3, 3, 3, device="cuda")).to(torch.bfloat16).contiguous(memory_format=cl)
    args = (w, None, (1, 1, 1), (0, 1, 1), (1, 1, 1))
    graph = torch.cuda.CUDAGraph()
    try:
        eager = cudnn_conv.conv_frontend(x, *args).clone()
        with torch.cuda.graph(graph):
            captured = cudnn_conv.conv_frontend(x, *args)
        captured.zero_()
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(captured, eager)
    finally:
        del graph
        cudnn_conv.clear_plans()


@cpu_test
@pytest.mark.parametrize(
    "geometry",
    [dict(row0=-1), dict(col0=-1), dict(row0=3), dict(height=0, rows=2)],
    ids=["row0 -1", "col0 -1", "past the end", "no rows"],
)
def test_frame_geometry_stays_inside_its_frame(geometry: dict) -> None:
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.jit_norm import FrameGeometry

    fields = dict(height=4, width=4, rows=6, cols=4, row0=1, col0=0) | geometry
    with pytest.raises(ValueError):
        FrameGeometry(**fields)


@cuda_test
@pytest.mark.parametrize(
    "case, match",
    [
        ("one frame too many", r"must be \[1, 2, 4, 16\]"),
        ("fp16", "CUDA torch.bfloat16 tensor"),
        ("on the CPU", "CUDA torch.bfloat16 tensor"),
        ("off 16 bytes", "halo_destination must be 16-byte aligned"),
    ],
)
def test_halo_destinations_are_exactly_what_the_kernel_stores(norm_never_launches, case: str, match: str) -> None:
    """A halo destination maps a neighbour's buffer, so it cannot be checked against the local operands; it must be
    exactly the lines the kernel stores, in the output's dtype, on a CUDA device and 16-byte aligned."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.jit_norm import FrameGeometry, HaloPush

    jit_norm = norm_never_launches
    h, w = 2, 4
    shape = (1, T, w, C)
    if case == "one frame too many":
        left = torch.zeros(1, T + 1, w, C, device="cuda", dtype=torch.bfloat16)
    elif case == "fp16":
        left = torch.zeros(shape, device="cuda", dtype=torch.float16)
    elif case == "on the CPU":
        left = torch.zeros(shape, dtype=torch.bfloat16)
    else:
        left = _shifted(shape, 1)
    geo = FrameGeometry(h, w, h + 2, w, 1, 0, push=HaloPush(0, left, None))
    out = torch.zeros(T * geo.frame, C, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=match):
        jit_norm.rms_norm_silu_rows(
            _bf16(T * h * w, C), _bf16(C), None, 1.0, out=out, frames=T, out_geometry=geo, return_sum=False
        )
