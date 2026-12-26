# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Shared media utilities for OpenAI-compatible image APIs.

PUT HERE:
  - Pure media helpers with no FastAPI Request / app-state / job semantics:
    size parsing, image encode/base64, layered-layer validation.

DO NOT PUT HERE:
  - ``/v1/images*`` request/engine/job helpers — those go in ``images.helpers``.

LONGEVITY:
  - This root utils file is a **temporary shared home**.
  - TODO(#5227, P1.2): tidy up / absorb into the images family (e.g. ``images/media.py``
    or equivalent) in the P1.2 image modality PR; do not treat this file as the
    long-term owner.
  - ``images.helpers`` is the longer home for endpoint-specific logic through
    P0.2/P0.3 until P1.2 further splits it.

See ``openai/README.md`` and ``images/README.md`` (utils vs helpers, no overlap).
"""

import io
import logging
import os
import struct
import sys
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np
import PIL.Image
import pybase64 as base64

logger = logging.getLogger(__name__)

SUPPORTED_LAYERED_RESOLUTIONS = (640, 1024)
SUPPORTED_LAYERED_LAYERS_RANGE = range(2, 11)
_MOD_ADLER = 65521
_PARALLEL_B64_THRESHOLD = 1 << 20  # 1 MiB
_FAST_PNG_STRATEGIES = {
    "huffman": zlib.Z_HUFFMAN_ONLY,
    "rle": zlib.Z_RLE,
    "default": zlib.Z_DEFAULT_STRATEGY,
    "filtered": zlib.Z_FILTERED,
}
_WARNED_FAST_PNG_VALUES: set[str] = set()


def parse_size(size_str: str) -> tuple[int, int]:
    """Parse size string to width and height tuple.

    Args:
        size_str: Size in format "WIDTHxHEIGHT" (e.g., "1024x1024")

    Returns:
        Tuple of (width, height)

    Raises:
        ValueError: If size format is invalid
    """
    if not size_str or not isinstance(size_str, str):
        raise ValueError(
            f"Size must be a non-empty string in format 'WIDTHxHEIGHT' (e.g., '1024x1024'), got: {size_str}"
        )

    parts = size_str.split("x")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid size format: '{size_str}'. Expected format: 'WIDTHxHEIGHT' (e.g., '1024x1024'). "
            f"Did you mean to use 'x' as separator?"
        )

    try:
        width = int(parts[0])
        height = int(parts[1])
    except ValueError:
        raise ValueError(f"Invalid size format: '{size_str}'. Width and height must be integers.")

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid size: {width}x{height}. Width and height must be positive integers.")

    return width, height


def _png_compress_level(output_compression: int) -> int:
    return max(0, min(9, 9 - output_compression // 11))


def _resolve_fast_png_strategy() -> int | None:
    """Resolve ``VLLM_OMNI_PNG_FAST_COMPRESSION`` to a zlib strategy or ``None``."""
    raw = os.environ.get("VLLM_OMNI_PNG_FAST_COMPRESSION", "").strip().lower()
    if not raw or raw == "uncompressed":
        return None
    strategy = _FAST_PNG_STRATEGIES.get(raw)
    if strategy is not None:
        return strategy
    if raw not in _WARNED_FAST_PNG_VALUES:
        _WARNED_FAST_PNG_VALUES.add(raw)
        logger.warning(
            "Invalid VLLM_OMNI_PNG_FAST_COMPRESSION=%r; expected one of %s. Falling back to uncompressed PNG.",
            raw,
            ", ".join(("uncompressed", *_FAST_PNG_STRATEGIES)),
        )
    return None


def _adler32_combine(adler1: int, adler2: int, len2: int) -> int:
    """Combine two Adler-32 checksums of contiguous segments (RFC 1950)."""
    rem = len2 % _MOD_ADLER
    sum1 = adler1 & 0xFFFF
    sum2 = (rem * sum1) % _MOD_ADLER
    sum1 = (sum1 + (adler2 & 0xFFFF) + _MOD_ADLER - 1) % _MOD_ADLER
    sum2 = (sum2 + ((adler1 >> 16) & 0xFFFF) + ((adler2 >> 16) & 0xFFFF) + _MOD_ADLER - rem) % _MOD_ADLER
    return ((sum2 << 16) | sum1) & 0xFFFFFFFF


def _b64_encode_large_parallel(mv: memoryview, out: memoryview) -> None:
    """Split a large payload across ``_png_pool()`` on exact 3-byte boundaries."""
    total = len(mv)
    chunk_size = ((total // _PNG_THREADS) // 3) * 3
    if chunk_size < 3:
        encoded = base64.b64encode(mv)
        out[: len(encoded)] = encoded
        return

    ranges = [(i * chunk_size, (i + 1) * chunk_size) for i in range(_PNG_THREADS - 1)]
    ranges.append(((_PNG_THREADS - 1) * chunk_size, total))

    def _encode_slice(bounds: tuple[int, int]) -> None:
        start, stop = bounds
        dst_off = (start // 3) * 4
        encoded = base64.b64encode(mv[start:stop])
        out[dst_off : dst_off + len(encoded)] = encoded

    _pool_map_all(_encode_slice, ranges)


def b64encode_into(data: bytes | bytearray | memoryview, out: memoryview) -> int:
    """Base64-encode ``data`` directly into pre-allocated ``out``; return bytes written."""
    mv = memoryview(data).cast("B")
    out_len = ((len(mv) + 2) // 3) * 4
    if len(out) < out_len:
        raise ValueError(f"Output buffer too small for base64 payload: need {out_len}, got {len(out)}")
    if len(mv) >= _PARALLEL_B64_THRESHOLD and _PNG_THREADS > 1:
        _b64_encode_large_parallel(mv, out)
    else:
        encoded = base64.b64encode(mv)
        out[: len(encoded)] = encoded
    return out_len


def b64encode_bytes_parallel(data: bytes | bytearray | memoryview) -> bytes:
    """Base64-encode ``data`` using ``_png_pool()`` for payloads >= 1 MiB."""
    mv = memoryview(data).cast("B")
    if len(mv) < _PARALLEL_B64_THRESHOLD or _PNG_THREADS <= 1:
        return base64.b64encode(mv)
    out = bytearray(((len(mv) + 2) // 3) * 4)
    b64encode_into(mv, memoryview(out))
    return bytes(out)


def encode_image_base64(image: PIL.Image.Image, *, output_compression: int | None = None) -> str:
    """Encode a generated image as a base64 PNG for a Chat response."""
    compress_level = _png_compress_level(output_compression) if output_compression is not None else None
    if image.mode in _UNCOMPRESSED_PNG_MODES and not image.info:
        if compress_level == 0:
            fast_strategy = _resolve_fast_png_strategy()
            if fast_strategy is not None:
                payload = encode_png_fast_zlib(image, compress_level=1, strategy=fast_strategy)
            else:
                payload = encode_png_uncompressed(image)
            return b64encode_bytes_parallel(payload).decode("utf-8")
        if compress_level == 1:
            payload = encode_png_fast_zlib(image, compress_level=1, strategy=zlib.Z_HUFFMAN_ONLY)
            return b64encode_bytes_parallel(payload).decode("utf-8")

    # Pillow handles palette images and ancillary chunks such as tRNS and iCCP.
    save_kwargs = {} if compress_level is None else {"compress_level": compress_level}
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG", **save_kwargs)
        return b64encode_bytes_parallel(buffer.getbuffer()).decode("utf-8")


def prepare_image_for_output_format(image: PIL.Image.Image, format: str) -> PIL.Image.Image:
    fmt = format.lower()
    if fmt not in {"jpg", "jpeg"}:
        return image

    if image.mode == "RGB":
        return image

    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        alpha_image = image.convert("RGBA")
        flattened = PIL.Image.new("RGB", alpha_image.size, (255, 255, 255))
        flattened.paste(alpha_image, mask=alpha_image.getchannel("A"))
        return flattened

    return image.convert("RGB")


def encode_image_with_compression(
    image: PIL.Image.Image, format: str = "png", output_compression: int = 100
) -> bytes | memoryview:
    """Encode a PIL image in the requested format with compression from 0 to 100."""
    image = prepare_image_for_output_format(image, format)
    pil_format = "jpeg" if format == "jpg" else format
    save_kwargs = {}
    if format in ("jpg", "jpeg", "webp"):
        save_kwargs["quality"] = output_compression
    elif format == "png":
        save_kwargs["compress_level"] = _png_compress_level(output_compression)

    compress_level = save_kwargs.get("compress_level")
    if compress_level == 0 and image.mode in _UNCOMPRESSED_PNG_MODES:
        if not image.info:
            fast_strategy = _resolve_fast_png_strategy()
            if fast_strategy is not None:
                return encode_png_fast_zlib(image, compress_level=1, strategy=fast_strategy)
        # Level 0 stores the image uncompressed; PIL still runs per-row
        # adaptive filtering, which cannot shrink stored data.
        return encode_png_uncompressed(image)
    if compress_level == 1 and image.mode in _UNCOMPRESSED_PNG_MODES and not image.info:
        return encode_png_fast_zlib(image, compress_level=1, strategy=zlib.Z_HUFFMAN_ONLY)
    with io.BytesIO() as buffer:
        image.save(buffer, format=pil_format, **save_kwargs)
        return buffer.getvalue()


def encode_image_base64_with_compression(
    image: PIL.Image.Image, format: str = "png", output_compression: int = 100
) -> str:
    """Encode a PIL image as base64 with the requested format and compression."""
    return b64encode_bytes_parallel(encode_image_with_compression(image, format, output_compression)).decode("utf-8")


def _available_cpu_count() -> int:
    """Return the number of CPU cores available to this process (cgroup/taskset aware)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _lower_worker_thread_priority() -> None:
    """Lower only the calling background worker thread's priority on Linux."""
    if not sys.platform.startswith("linux"):
        return
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except (AttributeError, OSError):
        pass


# PIL mode -> (PNG color type, channels) for 8-bit images.
_UNCOMPRESSED_PNG_MODES = {"L": (0, 1), "RGB": (2, 3), "RGBA": (6, 4)}
_STORED_BLOCK = 65535
_IDAT_CHUNK = 8 << 20
_PNG_THREADS = max(1, min(8, _available_cpu_count()))
_PNG_POOL: ThreadPoolExecutor | None = None
_UNCOMPRESSED_SCRATCH_LOCK = threading.Lock()
_UNCOMPRESSED_SCRATCH_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
_FAST_ZLIB_SCRATCH_LOCK = threading.Lock()
_FAST_ZLIB_SCRATCH_CACHE: dict[tuple[int, int, int], np.ndarray] = {}
_MAX_SCRATCH_CACHE_ENTRIES = 2


def _png_pool() -> ThreadPoolExecutor:
    global _PNG_POOL
    if _PNG_POOL is None:
        _PNG_POOL = ThreadPoolExecutor(
            max_workers=_PNG_THREADS,
            thread_name_prefix="png-encode",
            initializer=_lower_worker_thread_priority,
        )
    return _PNG_POOL


def _drop_png_pool_after_fork() -> None:
    # A forked child inherits the pool but none of its threads. Once the parent
    # has started every worker, the inherited pool never runs new work.
    global _PNG_POOL
    _PNG_POOL = None
    _UNCOMPRESSED_SCRATCH_CACHE.clear()
    _FAST_ZLIB_SCRATCH_CACHE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_drop_png_pool_after_fork)


def _pool_map_all(fn, items):
    """Submit all items to ``_png_pool()`` and wait for every running task before returning or raising."""
    pool = _png_pool()
    futures = [pool.submit(fn, item) for item in items]
    try:
        return [fut.result() for fut in futures]
    finally:
        for fut in futures:
            fut.cancel()
        wait(futures)


def _parallel_ranges(fn, total: int) -> None:
    """Run ``fn(start, stop)`` over ``total`` items split across the pool (numpy
    copies and zlib checksums release the GIL)."""
    if total <= 0:
        return
    step = -(-total // _PNG_THREADS)
    _pool_map_all(lambda index: fn(index * step, min(total, (index + 1) * step)), range(-(-total // step)))


def _encode_rgb_png_single_idat(image: PIL.Image.Image, stream_size: int) -> memoryview:
    width, height = image.size
    # The raw encoder zero-pads each row to this stride. Prefix a zero and
    # omit the last padding byte to obtain the PNG's filter-0 scanlines.
    padded = memoryview(image.tobytes("raw", "RGB", 3 * width + 1))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    head = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
    end = _png_chunk(b"IEND", b"")
    output = np.empty(len(head) + 12 + stream_size + len(end), dtype=np.uint8).data
    output[: len(head)] = head
    struct.pack_into(">I4s", output, len(head), stream_size, b"IDAT")
    offset = len(head) + 8
    output[offset : offset + 2] = b"\x78\x01"
    offset += 2

    for start in range(0, len(padded), _STORED_BLOCK):
        stop = min(start + _STORED_BLOCK, len(padded))
        length = stop - start
        struct.pack_into("<BHH", output, offset, stop == len(padded), length, 0xFFFF - length)
        offset += 5
        if start == 0:
            output[offset] = 0
            output[offset + 1 : offset + length] = padded[: stop - 1]
        else:
            output[offset : offset + length] = padded[start - 1 : stop - 1]
        offset += length

    struct.pack_into(">I", output, offset, zlib.adler32(padded[:-1], zlib.adler32(b"\0")))
    offset += 4
    struct.pack_into(">I", output, offset, zlib.crc32(output[len(head) + 4 : offset]))
    output[offset + 4 :] = end
    return output


def _image_pixels_2d(image: PIL.Image.Image, height: int, stride: int) -> np.ndarray:
    """Return an ``(height, stride)`` uint8 view of ``image`` without extra copies when possible."""
    try:
        arr = np.asarray(image, dtype=np.uint8)
        if arr.size == height * stride:
            return arr.reshape(height, stride)
    except Exception:
        pass
    return np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(height, stride)


def encode_png_fast_zlib(
    image: PIL.Image.Image,
    *,
    compress_level: int = 1,
    strategy: int = zlib.Z_HUFFMAN_ONLY,
) -> memoryview:
    """Encode an 8-bit L/RGB/RGBA image as a lossless striped PNG with Sub filter.

    Each horizontal strip applies the PNG Sub filter, computes its Adler-32
    checksum while hot in cache, and compresses in parallel into an independent
    zlib sync-flushed stream segment joined into valid IDAT chunks.
    """
    color_type, channels = _UNCOMPRESSED_PNG_MODES[image.mode]
    width, height = image.size
    if width <= 0 or height <= 0:
        return encode_png_uncompressed(image)

    stride = width * channels
    pixels = _image_pixels_2d(image, height, stride)
    n_strips = max(1, min(_PNG_THREADS, height))
    cache_key = (height, width, channels)
    lock_held = _FAST_ZLIB_SCRATCH_LOCK.acquire(blocking=False)
    try:
        if lock_held:
            raw_sub = _FAST_ZLIB_SCRATCH_CACHE.get(cache_key)
            if raw_sub is None:
                if len(_FAST_ZLIB_SCRATCH_CACHE) >= _MAX_SCRATCH_CACHE_ENTRIES:
                    _FAST_ZLIB_SCRATCH_CACHE.clear()
                raw_sub = np.empty((height, 1 + stride), dtype=np.uint8)
                _FAST_ZLIB_SCRATCH_CACHE[cache_key] = raw_sub
        else:
            raw_sub = np.empty((height, 1 + stride), dtype=np.uint8)

        def _encode_strip(idx: int) -> tuple[bytes, int, int]:
            r0 = (idx * height) // n_strips
            r1 = ((idx + 1) * height) // n_strips
            src = pixels[r0:r1]
            dst = raw_sub[r0:r1]
            dst[:, 0] = 1
            dst[:, 1 : 1 + channels] = src[:, :channels]
            if width > 1:
                np.subtract(src[:, channels:], src[:, :-channels], out=dst[:, 1 + channels :])
            mv = memoryview(dst).cast("B")
            adl = zlib.adler32(mv)
            comp = zlib.compressobj(level=compress_level, method=zlib.DEFLATED, wbits=-15, strategy=strategy)
            if idx < n_strips - 1:
                zdata = comp.compress(mv) + comp.flush(zlib.Z_SYNC_FLUSH)
                if idx == 0:
                    zdata = b"\x78\x01" + zdata
                return _png_chunk(b"IDAT", zdata), adl, len(mv)
            zdata = comp.compress(mv) + comp.flush(zlib.Z_FINISH)
            if idx == 0:
                zdata = b"\x78\x01" + zdata
            return zdata, adl, len(mv)

        if n_strips == 1:
            results = [_encode_strip(0)]
        else:
            results = _pool_map_all(_encode_strip, range(n_strips))
    except BaseException:
        if lock_held:
            _FAST_ZLIB_SCRATCH_CACHE.pop(cache_key, None)
        raise
    finally:
        if lock_held:
            _FAST_ZLIB_SCRATCH_LOCK.release()

    full_adl = results[0][1]
    for _, adl, seg_len in results[1:]:
        full_adl = _adler32_combine(full_adl, adl, seg_len)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    head = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
    last_idat = _png_chunk(b"IDAT", results[-1][0] + struct.pack(">I", full_adl))
    end = _png_chunk(b"IEND", b"")
    return memoryview(b"".join((head, *(item[0] for item in results[:-1]), last_idat, end)))


def encode_png_uncompressed(image: PIL.Image.Image) -> memoryview:
    """Encode an 8-bit L/RGB/RGBA image as an uncompressed (zlib level 0) PNG.

    Every scanline uses filter type None and the zlib stream holds stored
    deflate blocks, so this decodes to exactly the pixels of ``image``. The
    common single-IDAT RGB output is written directly into its final buffer.
    """
    color_type, channels = _UNCOMPRESSED_PNG_MODES[image.mode]
    width, height = image.size
    if image.mode == "RGB" and width and height:
        scanline_bytes = height * (1 + width * channels)
        blocks = -(-scanline_bytes // _STORED_BLOCK)
        stream_size = 2 + scanline_bytes + 5 * blocks + 4
        if stream_size <= _IDAT_CHUNK:
            return _encode_rgb_png_single_idat(image, stream_size)
    stride = width * channels
    pixels = _image_pixels_2d(image, height, stride)
    size = height * (1 + stride)
    blocks = max(1, -(-size // _STORED_BLOCK))
    stream_len = 2 + size + 5 * blocks + 4
    cache_key = (height, width, channels)
    lock_held = _UNCOMPRESSED_SCRATCH_LOCK.acquire(blocking=False)
    try:
        if lock_held:
            cached = _UNCOMPRESSED_SCRATCH_CACHE.get(cache_key)
            if cached is None:
                if len(_UNCOMPRESSED_SCRATCH_CACHE) >= _MAX_SCRATCH_CACHE_ENTRIES:
                    _UNCOMPRESSED_SCRATCH_CACHE.clear()
                raw_2d = np.empty((height, 1 + stride), dtype=np.uint8)
                stream = np.empty(stream_len, dtype=np.uint8)
                _UNCOMPRESSED_SCRATCH_CACHE[cache_key] = (raw_2d, stream)
            else:
                raw_2d, stream = cached
        else:
            raw_2d = np.empty((height, 1 + stride), dtype=np.uint8)
            stream = np.empty(stream_len, dtype=np.uint8)

        if height > 0:
            step = -(-height // _PNG_THREADS)
            row_ranges = [(i * step, min(height, (i + 1) * step)) for i in range(-(-height // step))]

            def fill_rows(bounds: tuple[int, int]) -> tuple[int, int]:
                start, stop = bounds
                dst = raw_2d[start:stop]
                dst[:, 0] = 0
                dst[:, 1:] = pixels[start:stop]
                mv = memoryview(dst).cast("B")
                return zlib.adler32(mv), len(mv)

            if len(row_ranges) == 1:
                adler_parts = [fill_rows(row_ranges[0])]
            else:
                adler_parts = _pool_map_all(fill_rows, row_ranges)
            full_adl = adler_parts[0][0]
            for adl, seg_len in adler_parts[1:]:
                full_adl = _adler32_combine(full_adl, adl, seg_len)
        else:
            full_adl = 1

        raw = raw_2d.reshape(-1)
        lengths = np.full(blocks, _STORED_BLOCK, dtype=np.int64)
        lengths[-1] = size - _STORED_BLOCK * (blocks - 1)
        headers = np.zeros((blocks, 5), dtype=np.uint8)
        headers[-1, 0] = 1  # BFINAL
        headers[:, 1], headers[:, 2] = lengths & 0xFF, lengths >> 8
        headers[:, 3], headers[:, 4] = ~lengths & 0xFF, (~lengths >> 8) & 0xFF
        stream[:2] = (0x78, 0x01)
        body = stream[2:-4]
        full = blocks - 1
        if full:
            grid = body[: full * (_STORED_BLOCK + 5)].reshape(full, _STORED_BLOCK + 5)

            def fill_blocks(start: int, stop: int) -> None:
                grid[start:stop, :5] = headers[start:stop]
                grid[start:stop, 5:] = raw[start * _STORED_BLOCK : stop * _STORED_BLOCK].reshape(
                    stop - start, _STORED_BLOCK
                )

            _parallel_ranges(fill_blocks, full)
        tail = body[full * (_STORED_BLOCK + 5) :]
        tail[:5] = headers[-1]
        tail[5:] = raw[full * _STORED_BLOCK :]
        stream[-4:] = np.frombuffer(struct.pack(">I", full_adl), dtype=np.uint8)

        ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
        head = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
        end = _png_chunk(b"IEND", b"")
        chunks = -(-stream.size // _IDAT_CHUNK)
        output = np.empty(len(head) + stream.size + 12 * chunks + len(end), dtype=np.uint8)
        output[: len(head)] = np.frombuffer(head, dtype=np.uint8)
        output[output.size - len(end) :] = np.frombuffer(end, dtype=np.uint8)
        idat_crc = zlib.crc32(b"IDAT")

        def write_chunk(index: int) -> None:
            start, stop = index * _IDAT_CHUNK, min(stream.size, (index + 1) * _IDAT_CHUNK)
            offset = len(head) + index * (_IDAT_CHUNK + 12)
            payload = stream[start:stop]
            crc = zlib.crc32(memoryview(payload), idat_crc) & 0xFFFFFFFF
            output[offset : offset + 8] = np.frombuffer(struct.pack(">I", stop - start) + b"IDAT", dtype=np.uint8)
            output[offset + 8 : offset + 8 + payload.size] = payload
            output[offset + 8 + payload.size : offset + 12 + payload.size] = np.frombuffer(
                struct.pack(">I", crc), dtype=np.uint8
            )

        _pool_map_all(write_chunk, range(chunks))
        return output.data.cast("B")
    except BaseException:
        if lock_held:
            _UNCOMPRESSED_SCRATCH_CACHE.pop(cache_key, None)
        raise
    finally:
        if lock_held:
            _UNCOMPRESSED_SCRATCH_LOCK.release()


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(tag)) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def validate_layered_layers(layers: int | None) -> int | None:
    """Validate the Qwen-Image-Layered ``layers`` parameter."""
    if layers is None:
        return None
    if layers not in SUPPORTED_LAYERED_LAYERS_RANGE:
        raise ValueError(
            f"Invalid layers value {layers}. layers must be between "
            f"{SUPPORTED_LAYERED_LAYERS_RANGE.start} and "
            f"{SUPPORTED_LAYERED_LAYERS_RANGE.stop - 1} inclusive."
        )
    return layers
