# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build stored PNG bands and a JSON envelope without a second full Base64 copy.

All encoded chunks are ready before the HTTP response starts. The working set
still grows with the input and the complete encoded payload.
"""

from __future__ import annotations

import json
import secrets
import struct
import zlib
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import anyio
import numpy as np
import pybase64
from PIL import Image

from vllm_omni.entrypoints.openai.image_api_utils import (
    _PNG_THREADS,
    _STORED_BLOCK,
    _UNCOMPRESSED_PNG_MODES,
    _png_compress_level,
    _png_pool,
)
from vllm_omni.entrypoints.openai.protocol.images import ImageData, ImageGenerationResponse

try:
    import orjson as _orjson
except ImportError:
    _orjson = None  # type: ignore[assignment]

_ADLER_BASE = 65521
DEFAULT_STREAM_MIN_RAW_BYTES = 8 << 20
_PNG_RESPONSE_LIMITER = anyio.CapacityLimiter(_PNG_THREADS)
_EMPTY_STORED_BLOCK = b"\x00\x00\x00\xff\xff"
_IEND_CHUNK = b"\x00\x00\x00\x00IEND\xaeB`\x82"
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _adler32_combine(adler1: int, adler2: int, len2: int) -> int:
    """Combine two Adler-32 checksums in O(1) modular arithmetic (RFC 1950)."""
    rem = len2 % _ADLER_BASE
    sum1 = adler1 & 0xFFFF
    sum2 = (rem * sum1) % _ADLER_BASE
    sum1 += (adler2 & 0xFFFF) + _ADLER_BASE - 1
    sum2 += ((adler1 >> 16) & 0xFFFF) + ((adler2 >> 16) & 0xFFFF) + _ADLER_BASE - rem
    return ((sum2 % _ADLER_BASE) << 16) | (sum1 % _ADLER_BASE)


def can_use_fast_png_b64(
    images: Sequence[Image.Image],
    *,
    output_format: str = "png",
    output_compression: int | None = 100,
    min_raw_bytes: int = 0,
) -> bool:
    """Return True iff uncompressed Stored PNG streaming is protocol-exact for all images."""
    if output_format.lower() != "png" or output_compression is None:
        return False
    if _png_compress_level(output_compression) != 0 or not images:
        return False
    total_raw_bytes = 0
    for img in images:
        if not isinstance(img, Image.Image) or img.mode not in _UNCOMPRESSED_PNG_MODES or img.info:
            return False
        w, h = img.size
        _, ch = _UNCOMPRESSED_PNG_MODES[img.mode]
        if w <= 0 or h <= 0 or (w * ch + 1) > _STORED_BLOCK:
            return False
        total_raw_bytes += h * (w * ch + 1)
    return total_raw_bytes >= min_raw_bytes


def _extract_hwc_array(img: Image.Image) -> tuple[np.ndarray, int, int, int, int]:
    """Return contiguous uint8 array ``(h, w * ch)``, w, h, channels, and PNG color type."""
    color_type, ch = _UNCOMPRESSED_PNG_MODES[img.mode]
    w, h = img.size
    arr = np.frombuffer(img.tobytes(), dtype=np.uint8).reshape(h, w * ch)
    return arr, w, h, ch, color_type


def _serialize_envelope_parts(
    envelope: dict[str, Any],
    sentinels: list[bytes],
) -> list[bytes]:
    """Serialize JSON metadata envelope via orjson and split cleanly around per-image sentinels."""
    raw = (
        _orjson.dumps(envelope) if _orjson is not None else json.dumps(envelope, separators=(",", ":")).encode("utf-8")
    )
    parts: list[bytes] = []
    cursor = 0
    for marker in sentinels:
        pos = raw.index(marker, cursor)
        parts.append(raw[cursor:pos])
        cursor = pos + len(marker)
    parts.append(raw[cursor:])
    return parts


def _encode_one_pure_py_chunks(
    arr_2d: np.ndarray,
    w: int,
    h: int,
    ch: int,
    color_type: int,
    n_threads: int,
) -> list[bytes]:
    """Single-pass RFC 1951 3-byte-aligned Stored PNG + Base64 chunk encoder."""
    if w <= 0 or h <= 0:
        raise ValueError(f"Image dimensions ({w}, {h}) must be positive")
    row_len = w * ch
    row_bytes = row_len + 1
    if row_bytes > _STORED_BLOCK:
        raise ValueError(f"Row width {row_bytes} exceeds RFC 1951 stored block limit ({_STORED_BLOCK})")

    ihdr_data = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    sig_ihdr = (
        _PNG_SIG
        + struct.pack(">I", 13)
        + b"IHDR"
        + ihdr_data
        + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF)
    )
    sig_ihdr_b64 = pybase64.b64encode(sig_ihdr)

    rows_per_blk = _STORED_BLOCK // row_bytes
    n_workers = min(max(1, n_threads), _PNG_THREADS, h) if h >= 64 else 1
    bounds = [((h * i) // n_workers, (h * (i + 1)) // n_workers) for i in range(n_workers)]

    def build_band(idx: int) -> tuple[int, int, bytes | int, bytearray | None, int]:
        r0, r1 = bounds[idx]
        is_first = idx == 0
        is_last = idx == n_workers - 1
        n_rows = r1 - r0
        n_blk = (n_rows + rows_per_blk - 1) // rows_per_blk
        band_raw_bytes = n_rows * row_bytes
        body_len = (2 if is_first else 0) + band_raw_bytes + 5 * n_blk
        pad_blks = body_len % 3 if not is_last else 0
        body_len += 5 * pad_blks

        if not is_last:
            buf = bytearray(12 + body_len)
            struct.pack_into(">I", buf, 0, body_len)
            buf[4:8] = b"IDAT"
            pos = 8
        else:
            final_body = body_len + 4
            buf = bytearray(12 + final_body + 12)
            struct.pack_into(">I", buf, 0, final_body)
            buf[4:8] = b"IDAT"
            pos = 8

        if is_first:
            buf[pos] = 0x78
            buf[pos + 1] = 0x01
            pos += 2

        mv = memoryview(buf)
        adler = 1
        cur_r = r0
        while cur_r < r1:
            end_r = min(cur_r + rows_per_blk, r1)
            cnt = end_r - cur_r
            blen = cnt * row_bytes
            buf[pos] = 1 if (is_last and end_r == r1) else 0
            struct.pack_into("<HH", buf, pos + 1, blen, (~blen) & 0xFFFF)
            pos += 5
            dst = np.frombuffer(mv[pos : pos + blen], dtype=np.uint8).reshape(cnt, row_bytes)
            dst[:, 0] = 0
            dst[:, 1:] = arr_2d[cur_r:end_r]
            adler = zlib.adler32(mv[pos : pos + blen], adler) & 0xFFFFFFFF
            pos += blen
            cur_r = end_r

        for _ in range(pad_blks):
            buf[pos : pos + 5] = _EMPTY_STORED_BLOCK
            pos += 5

        if not is_last:
            crc = zlib.crc32(mv[4:pos]) & 0xFFFFFFFF
            struct.pack_into(">I", buf, pos, crc)
            return adler, band_raw_bytes, pybase64.b64encode(mv), None, 0
        partial_crc = zlib.crc32(mv[4:pos]) & 0xFFFFFFFF
        return adler, band_raw_bytes, partial_crc, buf, pos

    if n_workers == 1:
        outs = [build_band(0)]
        full_adler = outs[0][0]
    else:
        pool = _png_pool()
        futs = [pool.submit(build_band, i) for i in range(n_workers)]
        outs = [f.result() for f in futs]
        full_adler = 1
        for adler, raw_len, _, _, _ in outs:
            full_adler = _adler32_combine(full_adler, adler, raw_len)

    _, _, partial_crc_obj, last_buf, pos = outs[-1]
    assert isinstance(partial_crc_obj, int) and last_buf is not None
    struct.pack_into(">I", last_buf, pos, full_adler)
    crc = zlib.crc32(memoryview(last_buf)[pos : pos + 4], partial_crc_obj) & 0xFFFFFFFF
    struct.pack_into(">I", last_buf, pos + 4, crc)
    last_buf[pos + 8 : pos + 20] = _IEND_CHUNK
    last_b64 = pybase64.b64encode(memoryview(last_buf))

    chunks: list[bytes] = [sig_ihdr_b64]
    for i in range(n_workers - 1):
        band_b64 = outs[i][2]
        assert isinstance(band_b64, bytes)
        chunks.append(band_b64)
    chunks.append(last_b64)
    return chunks


def build_image_json_response_chunks(
    images: Sequence[Image.Image],
    *,
    created: int,
    output_format: str = "png",
    size: str | None = None,
    metrics: Mapping[str, Any] | None = None,
    n_threads: int | None = None,
) -> tuple[list[bytes], int]:
    """Build schema-exact ``ImageGenerationResponse`` JSON byte chunks + exact Content-Length.

    Callers should pre-validate ``images`` with :func:`can_use_fast_png_b64`
    (``L``/``RGB``/``RGBA`` modes, positive dimensions, ``w * ch + 1 <= 65535``,
    no ``img.info`` metadata). Raises ``ValueError`` for empty inputs or invalid dimensions.
    """
    if not images:
        raise ValueError("images must be non-empty")
    n = len(images)
    nonce = secrets.token_hex(16)
    sentinel_strs = [f"__VLLM_OMNI_B64_{nonce}_{i}__" for i in range(n)]
    sentinels = [s.encode("ascii") for s in sentinel_strs]

    fields: dict[str, Any] = {
        "created": created,
        "data": [ImageData(b64_json=marker, revised_prompt=None) for marker in sentinel_strs],
        "output_format": output_format,
        "metrics": metrics,
    }
    if size is not None:
        fields["size"] = size
    envelope = ImageGenerationResponse(**fields).model_dump(mode="json")
    parts = _serialize_envelope_parts(envelope, sentinels)
    threads = n_threads if n_threads is not None and n_threads > 0 else _PNG_THREADS

    chunks: list[bytes] = []
    for i, img in enumerate(images):
        if parts[i]:
            chunks.append(parts[i])
        arr_2d, w, h, ch, color_type = _extract_hwc_array(img)
        chunks.extend(_encode_one_pure_py_chunks(arr_2d, w, h, ch, color_type, threads))
    if parts[-1]:
        chunks.append(parts[-1])
    total_len = sum(len(c) for c in chunks)
    return chunks, total_len


async def encode_image_response(
    images: Sequence[Image.Image],
    *,
    created: int,
    output_format: str,
    size: str | None,
    metrics: Mapping[str, Any] | None,
) -> tuple[list[bytes], int]:
    """Bound image encoding separately from the event loop's default executor.

    Cancellation can skip a queued request. Already-running native work finishes
    before the worker releases its slot.
    """
    encode = partial(
        build_image_json_response_chunks,
        images,
        created=created,
        output_format=output_format,
        size=size,
        metrics=metrics,
    )
    return await anyio.to_thread.run_sync(encode, limiter=_PNG_RESPONSE_LIMITER)
