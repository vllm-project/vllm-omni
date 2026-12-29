# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Worker-side patch packing and position buckets for MiniCPM-o 5.5."""

from __future__ import annotations

import math
from collections import OrderedDict
from functools import lru_cache
from threading import Lock, local

import numpy as np
import torch
from PIL import Image
from vllm.model_executor.models.idefics2_vision_model import Idefics2VisionEmbeddings
from vllm.triton_utils import HAS_TRITON as _HAS_TRITON
from vllm.triton_utils import tl, triton

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import EncoderRequestError

from .geometry import frame_grid


def normalize_pixels(pixels: torch.Tensor) -> torch.Tensor:
    """Normalize a private float32 buffer in the same order as the CPU processor."""
    return pixels.div_(255).sub_(0.5).div_(0.5)


_BITS = 22


@lru_cache(maxsize=32)
def _bicubic_axis(source: int, target: int, device: torch.device):
    """Pillow bicubic (a = -0.5), with truncated and renormalized edge filters."""
    scale = source / target
    width = max(scale, 1.0)
    center = (np.arange(target) + 0.5) * scale
    start = np.maximum((center - 2 * width + 0.5).astype(np.int64), 0)
    index = start[:, None] + np.arange(int(np.ceil(4 * width)))
    x = np.abs((index - center[:, None] + 0.5) * (1.0 / width))
    coeff = np.where(x < 1, (1.5 * x - 2.5) * x * x + 1, -0.5 * (((x - 5) * x + 8) * x - 4))
    coeff[(index >= source) | (x >= 2)] = 0
    coeff /= coeff.cumsum(axis=1)[:, -1:]
    weights = (coeff * (1 << _BITS) + np.copysign(0.5, coeff)).astype(np.int32)
    return torch.from_numpy(index.clip(max=source - 1).reshape(-1)).to(device), torch.from_numpy(weights).to(device)


def resize_filters(pixels: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, ...]:
    """Resolve axis tensors before capture so graph inputs outlive the coefficient cache."""
    return tuple(
        tensor
        for dim, target in ((1, width), (0, height))
        if pixels.shape[dim] != target
        for tensor in _bicubic_axis(pixels.shape[dim], target, pixels.device)
    )


try:
    import torchvision.io as _tvio
except ImportError:
    _tvio = None

_FP32_RGB_LUT = ((torch.arange(256, dtype=torch.float32, device="cpu") / 255) - 0.5) / 0.5
_FP32_RGB_LUT_NP = _FP32_RGB_LUT.numpy()
_BF16_RGB_LUT_U16 = _FP32_RGB_LUT.to(torch.bfloat16).view(torch.uint16).numpy()

_PILLOW_COEFF_LOCK = Lock()
_PILLOW_COEFF_CACHE: OrderedDict[
    tuple[int, int, str],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, torch.cuda.Event | None],
] = OrderedDict()
_PILLOW_COEFF_CACHE_MAX = 64
_JPEG_DECODE_TLS = local()
_JPEG_TLS_MAX_BYTES = 4 * 1024 * 1024


def _is_standard_3ch_jpeg(raw: bytes) -> bool:
    """Return True iff ``raw`` is a standard 8-bit 3-channel JPEG with no Adobe APP14 marker.

    This guarantees ``torchvision.io.decode_jpeg(..., RGB)`` matches PIL ``Image.open``
    bit-for-bit; grayscale, CMYK, Adobe YCCK/RGB, and non-JPEG inputs fall back to PIL.
    """
    n = len(raw)
    if n < 16 or raw[0] != 0xFF or raw[1] != 0xD8 or raw[2] != 0xFF:
        return False
    pos = 2
    saw_standard_sof = False
    while pos + 4 <= n:
        if raw[pos] != 0xFF:
            return False
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return False
        marker = raw[pos]
        pos += 1
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if marker == 0xDA:  # The remaining bytes are entropy-coded data.
            return saw_standard_sof
        if pos + 2 > n:
            return False
        seg_len = (raw[pos] << 8) | raw[pos + 1]
        if seg_len < 2 or pos + seg_len > n:
            return False
        if marker == 0xEE:  # Adobe APP14 (possible CMYK/YCCK/RGB transform) -> fall back to PIL
            return False
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if seg_len < 8 or pos + 8 > n:
                return False
            precision = raw[pos + 2]
            num_components = raw[pos + 7]
            if saw_standard_sof or precision != 8 or num_components != 3:
                return False
            saw_standard_sof = True
        pos += seg_len
    return False


def decode_jpeg_chw_u8(raw: bytes) -> torch.Tensor | None:
    """Decode a standard 3-channel 8-bit JPEG directly to ``[3, H, W] uint8`` via libjpeg-turbo.

    Releases the Python GIL and matches PIL ``Image.open`` pixel-for-pixel (0 diff).
    Returns ``None`` for non-JPEG, CMYK/grayscale, or malformed payloads so callers
    transparently fall back to PIL ``open_image``.
    """
    if _tvio is None or not _is_standard_3ch_jpeg(raw):
        return None
    try:
        n = len(raw)
        if n <= _JPEG_TLS_MAX_BYTES:
            ba = getattr(_JPEG_DECODE_TLS, "buf", None)
            if ba is None or len(ba) < n:
                ba = bytearray(max(n, 65536))
                _JPEG_DECODE_TLS.buf = ba
            ba[:n] = raw
            buf = torch.frombuffer(ba, dtype=torch.uint8, count=n)
        else:
            buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        img = _tvio.decode_jpeg(buf, mode=_tvio.ImageReadMode.RGB)
        if img.ndim == 3 and img.shape[0] == 3 and img.shape[1] > 0 and img.shape[2] > 0:
            return img
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def _pillow_bicubic_filter(x: float) -> float:
    """Exact Catmull-Rom (a=-0.5) cubic kernel from Pillow ``src/libImaging/Resample.c``."""
    a = -0.5
    if x < 0.0:
        x = -x
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    if x < 2.0:
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a
    return 0.0


def _pillow_precompute_coeffs(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact translation of Pillow ``precompute_coeffs`` + ``normalize_coeffs_8bpc``."""
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 2.0 * filterscale
    ksize = int(math.ceil(support)) * 2 + 1
    xmins = np.zeros(out_size, dtype=np.int32)
    xcounts = np.zeros(out_size, dtype=np.int32)
    kk = np.zeros((out_size, ksize), dtype=np.float64)
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        ss = 1.0 / filterscale
        xmin = max(0, int(center - support + 0.5))
        xmax = min(in_size, int(center + support + 0.5)) - xmin
        ww = 0.0
        for x in range(xmax):
            w = _pillow_bicubic_filter((x + xmin - center + 0.5) * ss)
            kk[xx, x] = w
            ww += w
        if ww != 0.0:
            kk[xx, :xmax] /= ww
        xmins[xx] = xmin
        xcounts[xx] = xmax
    maxkk = float(kk.max())
    pbits = 22
    while pbits > 0:
        if int(0.5 + maxkk * (1 << pbits)) < (1 << 23):
            break
        pbits -= 1
    scale_i = 1 << pbits
    k_i32 = np.zeros((out_size, ksize), dtype=np.int32)
    for xx in range(out_size):
        for x in range(ksize):
            v = kk[xx, x]
            k_i32[xx, x] = int(-0.5 + v * scale_i) if v < 0.0 else int(0.5 + v * scale_i)
    return xmins, xcounts, k_i32, pbits


def _get_pillow_bicubic_tables(
    in_size: int, out_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    key = (int(in_size), int(out_size), str(device))
    cur_stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    with _PILLOW_COEFF_LOCK:
        cached = _PILLOW_COEFF_CACHE.get(key)
        if cached is not None:
            _PILLOW_COEFF_CACHE.move_to_end(key)
            xm, xc, k_t, ksize, pbits, ready_ev = cached
            if cur_stream is not None:
                if ready_ev is not None:
                    if ready_ev.query():
                        _PILLOW_COEFF_CACHE[key] = (xm, xc, k_t, ksize, pbits, None)
                    else:
                        cur_stream.wait_event(ready_ev)
                xm.record_stream(cur_stream)
                xc.record_stream(cur_stream)
                k_t.record_stream(cur_stream)
            return xm, xc, k_t, ksize, pbits
    xmins, xcounts, k_i32, pbits = _pillow_precompute_coeffs(in_size, out_size)
    with torch.inference_mode(False):
        xm = torch.from_numpy(xmins).to(device=device)
        xc = torch.from_numpy(xcounts).to(device=device)
        k_t = torch.from_numpy(k_i32).to(device=device)
    ready_ev: torch.cuda.Event | None = None
    if cur_stream is not None:
        ready_ev = torch.cuda.Event()
        ready_ev.record(cur_stream)
        xm.record_stream(cur_stream)
        xc.record_stream(cur_stream)
        k_t.record_stream(cur_stream)
    entry = (xm, xc, k_t, int(k_i32.shape[1]), int(pbits), ready_ev)
    with _PILLOW_COEFF_LOCK:
        _PILLOW_COEFF_CACHE[key] = entry
        _PILLOW_COEFF_CACHE.move_to_end(key)
        while len(_PILLOW_COEFF_CACHE) > _PILLOW_COEFF_CACHE_MAX:
            _PILLOW_COEFF_CACHE.popitem(last=False)
    return xm, xc, k_t, int(k_i32.shape[1]), int(pbits)


if _HAS_TRITON:

    @triton.jit
    def _pillow_horiz_chw_u8_kernel(
        inp_ptr,
        out_ptr,
        xmin_ptr,
        xcnt_ptr,
        k_ptr,
        h_in,
        w_in,
        w_out,
        ksize: tl.constexpr,
        pbits: tl.constexpr,
        block_w: tl.constexpr,
    ):
        pid_w = tl.program_id(0)
        y = tl.program_id(1)
        bc_idx = tl.program_id(2)
        ox = pid_w * block_w + tl.arange(0, block_w)
        mask_w = ox < w_out
        xmin = tl.load(xmin_ptr + ox, mask=mask_w, other=0)
        xcnt = tl.load(xcnt_ptr + ox, mask=mask_w, other=0)
        row_in = inp_ptr + (bc_idx * h_in + y) * w_in
        acc = tl.full([block_w], 1 << (pbits - 1), dtype=tl.int32)
        for k in tl.static_range(ksize):
            valid = mask_w & (k < xcnt)
            px = tl.load(row_in + xmin + k, mask=valid, other=0).to(tl.int32)
            wt = tl.load(k_ptr + ox * ksize + k, mask=valid, other=0)
            acc += px * wt
        val = tl.maximum(tl.minimum(acc >> pbits, 255), 0).to(tl.uint8)
        row_out = out_ptr + (bc_idx * h_in + y) * w_out
        tl.store(row_out + ox, val, mask=mask_w)

    @triton.jit
    def _pillow_vert_lut_pack_kernel(
        tmp_ptr,
        out_ptr,
        ymin_ptr,
        ycnt_ptr,
        k_ptr,
        lut_ptr,
        h_in,
        h_out,
        w_out,
        rows: tl.constexpr,
        cols: tl.constexpr,
        patch: tl.constexpr,
        ksize: tl.constexpr,
        pbits: tl.constexpr,
        block_w: tl.constexpr,
    ):
        pid_w = tl.program_id(0)
        oy = tl.program_id(1)
        bc_idx = tl.program_id(2)
        ox = pid_w * block_w + tl.arange(0, block_w)
        mask_w = ox < w_out
        ymin = tl.load(ymin_ptr + oy)
        ycnt = tl.load(ycnt_ptr + oy)
        base_in = tmp_ptr + bc_idx * (h_in * w_out)
        acc = tl.full([block_w], 1 << (pbits - 1), dtype=tl.int32)
        for k in tl.static_range(ksize):
            if k < ycnt:
                px = tl.load(base_in + (ymin + k) * w_out + ox, mask=mask_w, other=0).to(tl.int32)
                wt = tl.load(k_ptr + oy * ksize + k)
                acc += px * wt
        val = tl.maximum(tl.minimum(acc >> pbits, 255), 0)
        bf16_val = tl.load(lut_ptr + val, mask=mask_w, other=0)
        r = oy // patch
        py = oy - r * patch
        c = ox // patch
        px = ox - c * patch
        col_stride = rows * cols * patch
        out_idx = (bc_idx * patch + py) * col_stride + (r * cols + c) * patch + px
        tl.store(out_ptr + out_idx, bf16_val, mask=mask_w)


def _pillow_1d_gather_u8(
    tensor_bc_hw: torch.Tensor,
    mins: torch.Tensor,
    cnts: torch.Tensor,
    k_i32: torch.Tensor,
    pbits: int,
    *,
    dim: int,
) -> torch.Tensor:
    """Exact 22-bit fixed-point Pillow 1-D resample fallback (CPU or huge ksize)."""
    in_size = int(tensor_bc_hw.shape[dim])
    ksize = int(k_i32.shape[1])
    offsets = torch.arange(ksize, device=tensor_bc_hw.device, dtype=torch.long)
    valid = offsets[None, :] < cnts[:, None].to(torch.long)
    idx = (mins[:, None].to(torch.long) + offsets[None, :]).clamp(0, in_size - 1)
    weights = torch.where(valid, k_i32, torch.zeros_like(k_i32))
    if dim == 2:
        gathered = tensor_bc_hw[:, :, idx].to(torch.int32)
        acc = (gathered * weights[None, None, :, :]).sum(dim=3, dtype=torch.int32) + (1 << (pbits - 1))
    else:
        gathered = tensor_bc_hw[:, idx, :].to(torch.int32)
        acc = (gathered * weights[None, :, :, None]).sum(dim=2, dtype=torch.int32) + (1 << (pbits - 1))
    return (acc >> pbits).clamp_(0, 255).to(torch.uint8)


def resize_and_pack_chw_u8_batch_to_bf16_patches(
    chw_u8_batch: torch.Tensor,
    rows: int,
    cols: int,
    lut_u16: torch.Tensor,
    patch: int = 14,
) -> torch.Tensor:
    """Resize ``[B, 3, H_in, W_in] uint8`` with bit-exact Pillow BICUBIC and pack to BF16 NaViT patches."""
    chw = chw_u8_batch.contiguous()
    batch, channels, h_in, w_in = (int(v) for v in chw.shape)
    h_out, w_out = int(rows) * int(patch), int(cols) * int(patch)
    device = chw.device
    if batch == 0:
        return torch.empty(
            (0, channels, int(patch), int(rows) * int(cols) * int(patch)),
            dtype=torch.bfloat16,
            device=device,
        )
    bc = batch * channels
    use_triton = _HAS_TRITON and device.type == "cuda"

    if w_in == w_out:
        tmp = chw.reshape(bc, h_in, w_out)
    else:
        xm, xc, kx, ksize_x, pbx = _get_pillow_bicubic_tables(w_in, w_out, device)
        if use_triton and ksize_x <= 64:
            tmp = torch.empty((bc, h_in, w_out), dtype=torch.uint8, device=device)
            block_w = 128
            with torch.accelerator.device_index(device.index):
                _pillow_horiz_chw_u8_kernel[(triton.cdiv(w_out, block_w), h_in, bc)](
                    chw, tmp, xm, xc, kx, h_in, w_in, w_out, ksize=ksize_x, pbits=pbx, block_w=block_w
                )
        else:
            tmp = _pillow_1d_gather_u8(chw.reshape(bc, h_in, w_in), xm, xc, kx, pbx, dim=2)

    if h_in == h_out:
        return (
            lut_u16.view(torch.bfloat16)[tmp.reshape(batch, channels, rows, patch, cols, patch).int()]
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch, channels, patch, -1)
            .contiguous()
        )

    ym, yc, ky, ksize_y, pby = _get_pillow_bicubic_tables(h_in, h_out, device)
    if use_triton and ksize_y <= 64:
        out_u16 = torch.empty((batch, channels, patch, rows * cols * patch), dtype=torch.uint16, device=device)
        block_w = 128
        with torch.accelerator.device_index(device.index):
            _pillow_vert_lut_pack_kernel[(triton.cdiv(w_out, block_w), h_out, bc)](
                tmp,
                out_u16,
                ym,
                yc,
                ky,
                lut_u16,
                h_in,
                h_out,
                w_out,
                rows=rows,
                cols=cols,
                patch=patch,
                ksize=ksize_y,
                pbits=pby,
                block_w=block_w,
            )
        return out_u16.view(torch.bfloat16)

    resized = _pillow_1d_gather_u8(tmp, ym, yc, ky, pby, dim=1)
    return (
        lut_u16.view(torch.bfloat16)[resized.reshape(batch, channels, rows, patch, cols, patch).int()]
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch, channels, patch, -1)
        .contiguous()
    )


def prepare_frame_u8(frame: Image.Image) -> dict:
    """Resize RGB frame with exact PIL bicubic and defer BF16 LUT+patch packing to GPU."""
    rows, cols = frame_grid(*frame.size)
    patch = 14
    rgb = frame if frame.mode == "RGB" else frame.convert("RGB")
    image = rgb.resize((cols * patch, rows * patch), Image.Resampling.BICUBIC)
    rgb_u8 = torch.from_numpy(np.array(image, dtype=np.uint8))
    grid = torch.tensor([[rows, cols]], dtype=torch.long)
    return {"rgb_u8": rgb_u8, "tgt_sizes": [grid]}


def unpack_rgb_u8_batch_to_bf16_patches(
    rgb_u8_batch: torch.Tensor, rows: int, cols: int, lut: torch.Tensor, patch: int = 14
) -> torch.Tensor:
    """Unpack ``[B, rows*patch, cols*patch, 3]`` bytes to ``[B, 3, patch, rows*cols*patch]`` in the LUT dtype."""
    batch = int(rgb_u8_batch.shape[0])
    return (
        lut[rgb_u8_batch.int()]
        .reshape(batch, rows, patch, cols, patch, 3)
        .permute(0, 5, 2, 1, 3, 4)
        .reshape(batch, 3, patch, -1)
        .contiguous()
    )


def resize_rgb(pixels: torch.Tensor, height: int, width: int, filters: tuple[torch.Tensor, ...]) -> torch.Tensor:
    axes = iter(filters)
    for dim, target in ((1, width), (0, height)):
        if pixels.shape[dim] == target:
            continue
        indices, coeff = next(axes), next(axes)
        samples = pixels.index_select(dim, indices).unflatten(dim, coeff.shape)
        weights = coeff[:, :, None] if dim == 1 else coeff[:, :, None, None]
        result = (samples * weights).sum(dim=dim + 1, dtype=torch.int32)
        pixels = result.add_(1 << (_BITS - 1)).bitwise_right_shift_(_BITS).clamp_(0, 255).byte()
    return pixels


def prepare_frame(
    frame: Image.Image,
    *,
    dtype: torch.dtype = torch.float32,
    scaled_jpeg: bool = False,
    pinned_bytes: bool = False,
) -> dict:
    """Prepare a camera frame for NaViT, supporting both pinned-bytes and BF16/FP32 LUT packing."""
    rows, cols = frame_grid(*frame.size)
    patch = 14
    target = (cols * patch, rows * patch)
    if scaled_jpeg and frame.format == "JPEG":
        try:
            frame.draft("RGB", target)
            frame.load()
        except (OSError, SyntaxError, ValueError) as exc:
            raise EncoderRequestError("invalid omni duplex video frame payload") from exc
    if frame.mode != "RGB":
        frame = frame.convert("RGB")
    grid = torch.tensor([[rows, cols]], dtype=torch.long, device="cpu")
    horizontal_first = frame.height - target[1] <= max(0, 2 * (frame.width - target[0]))
    if (
        pinned_bytes
        and horizontal_first
        and frame.width <= 2 * target[0]
        and frame.height <= 2 * target[1]
        and max(target) <= 2048
    ):
        rgb = np.asarray(frame)
        pixels = torch.empty(rgb.shape, device="cpu", dtype=torch.uint8, pin_memory=True)
        np.copyto(pixels.numpy(), rgb)
        return {"pixel_values": [[pixels]], "tgt_sizes": [grid], "camera_grid": (rows, cols)}

    image = frame.resize(target, Image.Resampling.BICUBIC)
    packed = np.asarray(image, dtype=np.uint8).reshape(rows, patch, cols, patch, 3).transpose(4, 1, 0, 2, 3)
    if pinned_bytes:
        pixels = torch.empty(packed.shape, device="cpu", dtype=torch.uint8, pin_memory=True)
        np.copyto(pixels.numpy(), packed)
        return {"pixel_values": [[pixels.reshape(3, patch, -1)]], "tgt_sizes": [grid]}
    if dtype == torch.bfloat16:
        bits = np.empty(packed.shape, dtype=np.uint16)
        np.take(_BF16_RGB_LUT_U16, packed, out=bits)
        pixels = torch.from_numpy(bits.reshape(3, patch, -1)).view(torch.bfloat16)
    else:
        vals = np.empty(packed.shape, dtype=np.float32)
        np.take(_FP32_RGB_LUT_NP, packed, out=vals)
        pixels = torch.from_numpy(vals.reshape(3, patch, -1))
        if dtype != torch.float32:
            pixels = pixels.to(dtype)
    return {"pixel_values": [[pixels]], "tgt_sizes": [grid]}


class DuplexVisionEmbeddings(Idefics2VisionEmbeddings):
    """Map each patch to its NaViT bucket without floating-point boundaries."""

    def get_position_ids(self, patch_attention_mask, tgt_sizes=None):
        if tgt_sizes is None:
            return super().get_position_ids(patch_attention_mask)
        mask = patch_attention_mask.flatten(1)
        h, w = tgt_sizes.to(device=mask.device, dtype=torch.long).clamp_min(1).split(1, dim=1)
        indices = torch.arange(mask.shape[1], device=mask.device)
        side = self.num_patches_per_side
        rows = (indices // w) * side // h
        cols = (indices % w) * side // w
        return torch.where(mask, rows * side + cols, 0)


def encode_uniform_frames(model, pixels, sizes, graphs):
    """Run the native ViT with a fixed grid. All patches are valid, including after merging."""
    h, w = sizes[0].tolist()
    split = model.config.insert_layer_id + 1
    merger = getattr(model, "vit_merger", None)
    if (
        split <= 0
        or h <= 0
        or w <= 0
        or h % 4 != 0
        or w % 4 != 0
        or getattr(merger, "window_kernel_size", (2, 2)) != (2, 2)
        or sizes.tolist() != [[h, w]] * len(pixels)
        or any(p.shape[-1] != 14 * h * w for p in pixels)
        or merger is None
    ):
        return None
    patch_weight = getattr(
        getattr(getattr(getattr(model, "vpm", None), "embeddings", None), "patch_embedding", None), "weight", None
    )
    target_dtype = patch_weight.dtype if isinstance(patch_weight, torch.Tensor) else None

    def encode(batch, grid):
        if target_dtype is not None and batch.dtype != target_dtype:
            batch = batch.to(dtype=target_dtype)
        mask = torch.ones((len(batch), 1, h * w), dtype=torch.bool, device=batch.device)
        hidden = model.vpm.embeddings(batch, patch_attention_mask=mask, tgt_sizes=grid)
        layers = model.vpm.encoder.layers
        hidden = model._run_vpm_layers(layers[:split], hidden, None, None)
        merged = []
        for frame in hidden:
            frame = frame + merger._apply_window_attention(merger.layer_norm1(frame), h, w)
            merged.append(merger._apply_mlp_downsample(frame, h, w))
        hidden = model._run_vpm_layers(layers[split:], torch.stack(merged), None, None)
        return tuple(model.merger(model.vpm.post_layernorm(hidden), sizes // 2))

    return list(graphs.run((h, w), encode, torch.stack(pixels), sizes.to(pixels[0].device, non_blocking=True)))
