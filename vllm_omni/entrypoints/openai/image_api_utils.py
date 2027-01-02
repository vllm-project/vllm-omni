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
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import PIL.Image
import pybase64 as base64

SUPPORTED_LAYERED_RESOLUTIONS = (640, 1024)
SUPPORTED_LAYERED_LAYERS_RANGE = range(2, 11)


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


def encode_image_base64(image: PIL.Image.Image, *, output_compression: int | None = None) -> str:
    """Encode a generated image as a base64 PNG for a Chat response."""
    compress_level = _png_compress_level(output_compression) if output_compression is not None else None
    if compress_level == 0 and image.mode in _UNCOMPRESSED_PNG_MODES and not image.info:
        return base64.b64encode(encode_png_uncompressed(image)).decode("utf-8")

    # Pillow handles palette images and ancillary chunks such as tRNS and iCCP.
    save_kwargs = {} if compress_level is None else {"compress_level": compress_level}
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG", **save_kwargs)
        return base64.b64encode(buffer.getbuffer()).decode("utf-8")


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


# ---------------------------------------------------------------------------
# Parallel PNG encoder for the compressed levels.
#
# ``encode_png_uncompressed`` above only serves ``compress_level == 0``. Every
# other level (``output_compression`` 0..98) currently falls back to PIL's
# single-threaded encoder, which filters rows adaptively and then runs one
# serial zlib/level-N deflate over the whole scanline buffer.
#
# Both stages parallelise without touching a single pixel:
#   * filtering is per row (a row's prediction reads *original* bytes only, so
#     rows do not depend on each other's output);
#   * deflate is cut on row boundaries: each chunk ends with ``Z_FULL_FLUSH``
#     so the chunk bytes concatenate into one valid stream, and the zlib
#     Adler-32 is computed once over the whole payload.
#
# The result decodes to exactly the pixels of ``image``.
# ---------------------------------------------------------------------------

_PNG_FILTER_SUB = 1
_PNG_FILTER_PAETH = 4


def _png_filter_block(flat, start, stop, stride, mode):
    rows = flat[start:stop]
    count = stop - start
    out = np.empty((count, stride + 1), dtype=np.uint8)
    out[:, 0] = mode

    left = np.zeros_like(rows)
    left[:, 3:] = rows[:, :-3]

    if mode == _PNG_FILTER_SUB:
        out[:, 1:] = (rows.astype(np.int16) - left.astype(np.int16)).astype(np.uint8)
        return out.tobytes()

    up = np.zeros_like(rows)
    up[1:] = rows[:-1]
    ul = np.zeros_like(rows)
    ul[1:, 3:] = rows[:-1, :-3]
    left_i = left.astype(np.int16)
    up_i = up.astype(np.int16)
    ul_i = ul.astype(np.int16)
    est = left_i + up_i - ul_i
    pa = np.abs(est - left_i)
    pb = np.abs(est - up_i)
    pc = np.abs(est - ul_i)
    pred = np.where((pa <= pb) & (pa <= pc), left_i, np.where(pb <= pc, up_i, ul_i))
    out[:, 1:] = (rows.astype(np.int16) - pred).astype(np.uint8)
    return out.tobytes()


def _png_filter_rows(pixels, width, height, mode, channels):
    stride = width * channels
    flat = pixels.reshape(height, stride)
    if height < 32:
        return _png_filter_block(flat, 0, height, stride, mode)
    step = -(-height // _PNG_THREADS)
    parts = [None] * (-(-height // step))

    def run(start, stop):
        parts[start // step] = _png_filter_block(flat, start, stop, stride, mode)

    _parallel_ranges(run, height)
    return b"".join(p for p in parts if p)


def _png_deflate_block(task):
    data, level, last = task
    compressor = zlib.compressobj(level, zlib.DEFLATED, -15, 8, zlib.Z_DEFAULT_STRATEGY)
    out = compressor.compress(data)
    out += compressor.flush(zlib.Z_FINISH if last else zlib.Z_FULL_FLUSH)
    return out


def encode_png_compressed(image, compress_level):
    """Encode an 8-bit RGB/RGBA image as a level-N PNG using the thread pool.

    RGB scanlines use the Sub filter and RGBA scanlines use Paeth; the filtered
    payload is deflated in row-aligned chunks that concatenate into a single
    valid zlib stream. The output decodes to exactly the pixels of ``image``.
    """
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGB")
    channels = 4 if image.mode == "RGBA" else 3
    width, height = image.size
    pixels = np.frombuffer(image.tobytes(), dtype=np.uint8)

    mode = _PNG_FILTER_SUB if channels == 3 else _PNG_FILTER_PAETH
    filtered = _png_filter_rows(pixels, width, height, mode, channels)

    rowbytes = 1 + width * channels
    chunks = min(max(_PNG_THREADS * 2, 4), height)
    rows_per = -(-height // chunks)
    tasks = []
    start = 0
    while start < height:
        stop = min(height, start + rows_per)
        tasks.append((filtered[start * rowbytes : stop * rowbytes], compress_level, stop >= height))
        start = stop

    parts = [None] * len(tasks)

    def deflate(index):
        parts[index] = _png_deflate_block(tasks[index])

    list(_png_pool().map(deflate, range(len(tasks))))

    stream = b"\x78\x9c" + b"".join(parts) + struct.pack(">I", zlib.adler32(filtered) & 0xFFFFFFFF)
    color_type = 2 if channels == 3 else 6
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", stream)
        + _png_chunk(b"IEND", b"")
    )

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

    if save_kwargs.get("compress_level") == 0 and image.mode in _UNCOMPRESSED_PNG_MODES:
        # Level 0 stores the image uncompressed; PIL still runs per-row
        # adaptive filtering, which cannot shrink stored data.
        return encode_png_uncompressed(image)
    if pil_format == "png" and image.mode in _UNCOMPRESSED_PNG_MODES:
        # Any other level: use the parallel filtered encoder instead of PIL.'s
        # single-threaded save, which filters rows adaptively and deflates
        # serially.
        return encode_png_compressed(image, save_kwargs["compress_level"])
    with io.BytesIO() as buffer:
        image.save(buffer, format=pil_format, **save_kwargs)
        return buffer.getvalue()


def encode_image_base64_with_compression(
    image: PIL.Image.Image, format: str = "png", output_compression: int = 100
) -> str:
    """Encode a PIL image as base64 with the requested format and compression."""
    return base64.b64encode(encode_image_with_compression(image, format, output_compression)).decode("utf-8")


# PIL mode -> (PNG color type, channels) for 8-bit images.
_UNCOMPRESSED_PNG_MODES = {"L": (0, 1), "RGB": (2, 3), "RGBA": (6, 4)}
_STORED_BLOCK = 65535
_IDAT_CHUNK = 8 << 20
_PNG_THREADS = 8
_PNG_POOL: ThreadPoolExecutor | None = None
_MOD_ADLER = 65521


def _png_pool() -> ThreadPoolExecutor:
    global _PNG_POOL
    if _PNG_POOL is None:
        _PNG_POOL = ThreadPoolExecutor(max_workers=_PNG_THREADS, thread_name_prefix="png-encode")
    return _PNG_POOL


def _drop_png_pool_after_fork() -> None:
    # A forked child inherits the pool but none of its threads. Once the parent
    # has started every worker, the inherited pool never runs new work.
    global _PNG_POOL
    _PNG_POOL = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_drop_png_pool_after_fork)


def _parallel_ranges(fn, total: int) -> None:
    """Run ``fn(start, stop)`` over ``total`` items split across the pool (numpy
    copies and zlib checksums release the GIL)."""
    if total <= 0:
        return
    step = -(-total // _PNG_THREADS)
    list(_png_pool().map(lambda index: fn(index * step, min(total, (index + 1) * step)), range(-(-total // step))))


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


def _adler32_combine(adler1: int, adler2: int, len2: int) -> int:
    """Combine two Adler-32 checksums in O(1) (matches zlib ``adler32_combine``)."""
    rem = len2 % _MOD_ADLER
    s1_1, s2_1 = adler1 & 0xFFFF, (adler1 >> 16) & 0xFFFF
    s1_2, s2_2 = adler2 & 0xFFFF, (adler2 >> 16) & 0xFFFF
    sum1 = (s1_1 + s1_2 - 1) % _MOD_ADLER
    sum2 = (s2_1 + s2_2 + rem * (s1_1 - 1)) % _MOD_ADLER
    return sum1 | (sum2 << 16)


def _encode_png_row_aligned(image: PIL.Image.Image, color_type: int, channels: int) -> memoryview:
    width, height = image.size
    row_bytes = 1 + width * channels
    pixels = np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(height, width * channels)
    rows_per_block = _STORED_BLOCK // row_bytes
    blocks = -(-height // rows_per_block)
    full_block_len = rows_per_block * row_bytes
    max_blocks_per_chunk = ((1 << 31) - 7) // (5 + full_block_len)
    blocks_per_chunk = min(max(1, -(-blocks // _PNG_THREADS)), max_blocks_per_chunk)
    chunks = -(-blocks // blocks_per_chunk)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    head = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
    end = _png_chunk(b"IEND", b"")

    chunk_specs: list[tuple[int, int, int, int, int]] = []
    pos = len(head)
    for chunk_idx in range(chunks):
        b0 = chunk_idx * blocks_per_chunk
        b1 = min(blocks, b0 + blocks_per_chunk)
        n_rows = min(height, b1 * rows_per_block) - b0 * rows_per_block
        payload_len = (2 * (chunk_idx == 0)) + n_rows * row_bytes + 5 * (b1 - b0) + (4 * (chunk_idx == chunks - 1))
        chunk_specs.append((chunk_idx, pos, b0, b1, payload_len))
        pos += 8 + payload_len + 4

    output = np.empty(pos + len(end), dtype=np.uint8)
    out_mv = output.data.cast("B")
    out_mv[: len(head)] = head
    out_mv[pos:] = end
    idat_crc = zlib.crc32(b"IDAT")
    full_header = np.frombuffer(struct.pack("<BHH", 0, full_block_len, 0xFFFF - full_block_len), dtype=np.uint8)

    def fill_chunk(spec: tuple[int, int, int, int, int]) -> tuple[int, int, int]:
        chunk_idx, out_pos, b0, b1, payload_len = spec
        struct.pack_into(">I4s", out_mv, out_pos, payload_len, b"IDAT")
        cur = out_pos + 8
        if chunk_idx == 0:
            out_mv[cur : cur + 2] = b"\x78\x01"
            cur += 2
        adler, raw_len = 1, 0
        full_count = b1 - b0 - int(b1 == blocks)
        if full_count:
            r0 = b0 * rows_per_block
            step = 5 + full_block_len
            end_cur = cur + full_count * step
            packed = output[cur:end_cur].reshape(full_count, step)
            packed[:, :5] = full_header
            data_3d = packed[:, 5:].reshape(full_count, rows_per_block, row_bytes)
            data_3d[:, :, 0] = 0
            data_3d[:, :, 1:] = pixels[r0 : r0 + full_count * rows_per_block].reshape(
                full_count, rows_per_block, width * channels
            )
            for idx in range(full_count):
                block_start = cur + idx * step + 5
                adler = zlib.adler32(out_mv[block_start : block_start + full_block_len], adler)
            raw_len += full_count * full_block_len
            cur = end_cur
        if b1 == blocks:
            rb0 = (blocks - 1) * rows_per_block
            n_rows = height - rb0
            block_len = n_rows * row_bytes
            struct.pack_into("<BHH", out_mv, cur, 1, block_len, 0xFFFF - block_len)
            cur += 5
            block_view = output[cur : cur + block_len].reshape(n_rows, row_bytes)
            block_view[:, 0] = 0
            block_view[:, 1:] = pixels[rb0:height]
            adler = zlib.adler32(out_mv[cur : cur + block_len], adler)
            raw_len += block_len
        payload_start = out_pos + 8
        if chunk_idx < chunks - 1:
            crc = zlib.crc32(out_mv[payload_start : payload_start + payload_len], idat_crc) & 0xFFFFFFFF
            struct.pack_into(">I", out_mv, payload_start + payload_len, crc)
            return adler, raw_len, 0
        body_crc = zlib.crc32(out_mv[payload_start : payload_start + payload_len - 4], idat_crc)
        return adler, raw_len, body_crc

    results = list(_png_pool().map(fill_chunk, chunk_specs))
    total_adler = results[0][0]
    for chunk_adler, chunk_raw_len, _ in results[1:]:
        total_adler = _adler32_combine(total_adler, chunk_adler, chunk_raw_len)
    _, out_pos, _, _, payload_len = chunk_specs[-1]
    adler_pos = out_pos + 8 + payload_len - 4
    struct.pack_into(">I", out_mv, adler_pos, total_adler & 0xFFFFFFFF)
    crc = zlib.crc32(out_mv[adler_pos : adler_pos + 4], results[-1][2]) & 0xFFFFFFFF
    struct.pack_into(">I", out_mv, adler_pos + 4, crc)
    return out_mv


def encode_png_uncompressed(image: PIL.Image.Image) -> memoryview:
    """Encode an 8-bit L/RGB/RGBA image as an uncompressed (zlib level 0) PNG.

    Every scanline uses filter type None and the zlib stream holds stored
    deflate blocks, so this decodes to exactly the pixels of ``image``.
    Single-IDAT RGB outputs and row-aligned images write directly into the final
    buffer.
    """
    color_type, channels = _UNCOMPRESSED_PNG_MODES[image.mode]
    width, height = image.size
    if image.mode == "RGB" and width and height:
        scanline_bytes = height * (1 + width * channels)
        blocks = -(-scanline_bytes // _STORED_BLOCK)
        stream_size = 2 + scanline_bytes + 5 * blocks + 4
        if stream_size <= _IDAT_CHUNK:
            return _encode_rgb_png_single_idat(image, stream_size)
    if width and height and 1 + width * channels <= _STORED_BLOCK:
        return _encode_png_row_aligned(image, color_type, channels)
    pixels = np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(height, width * channels)
    raw = np.empty((height, 1 + width * channels), dtype=np.uint8)

    def fill_rows(start: int, stop: int) -> None:
        raw[start:stop, 0] = 0
        raw[start:stop, 1:] = pixels[start:stop]

    _parallel_ranges(fill_rows, height)
    raw = raw.reshape(-1)
    size = raw.size
    blocks = max(1, -(-size // _STORED_BLOCK))
    lengths = np.full(blocks, _STORED_BLOCK, dtype=np.int64)
    lengths[-1] = size - _STORED_BLOCK * (blocks - 1)
    headers = np.zeros((blocks, 5), dtype=np.uint8)
    headers[-1, 0] = 1  # BFINAL
    headers[:, 1], headers[:, 2] = lengths & 0xFF, lengths >> 8
    headers[:, 3], headers[:, 4] = ~lengths & 0xFF, (~lengths >> 8) & 0xFF
    stream = np.empty(2 + size + 5 * blocks + 4, dtype=np.uint8)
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
    stream[-4:] = np.frombuffer(struct.pack(">I", zlib.adler32(raw)), dtype=np.uint8)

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

    list(_png_pool().map(write_chunk, range(chunks)))
    return output.data.cast("B")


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
