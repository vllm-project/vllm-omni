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
    if image.mode in _UNCOMPRESSED_PNG_MODES and not image.info:
        if compress_level == 0:
            return base64.b64encode(encode_png_uncompressed(image)).decode("utf-8")
        if compress_level == 1 and image.width * image.height >= _FAST_DEFLATE_MIN_PIXELS:
            return base64.b64encode(encode_png_fast_deflate(image)).decode("utf-8")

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

    if image.mode in _UNCOMPRESSED_PNG_MODES and not image.info:
        if save_kwargs.get("compress_level") == 0:
            # Level 0 stores the image uncompressed; PIL still runs per-row
            # adaptive filtering, which cannot shrink stored data.
            return encode_png_uncompressed(image)
        if save_kwargs.get("compress_level") == 1 and image.width * image.height >= _FAST_DEFLATE_MIN_PIXELS:
            return encode_png_fast_deflate(image)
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
_FAST_DEFLATE_MIN_PIXELS = 262_144
_PNG_THREADS = 8
_PNG_POOL: ThreadPoolExecutor | None = None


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
    """Combine two Adler-32 checksums in O(1) (RFC 1950 / zlib formula)."""
    base = 65521
    rem = len2 % base
    sum1 = adler1 & 0xFFFF
    sum2 = (rem * sum1) % base
    sum1 += (adler2 & 0xFFFF) + base - 1
    sum2 += ((adler1 >> 16) & 0xFFFF) + ((adler2 >> 16) & 0xFFFF) + base - rem
    if sum1 >= base:
        sum1 -= base
    if sum1 >= base:
        sum1 -= base
    if sum2 >= (base << 1):
        sum2 -= base << 1
    if sum2 >= base:
        sum2 -= base
    return (sum2 << 16) | sum1


def encode_png_fast_deflate(image: PIL.Image.Image) -> memoryview:
    """Encode an 8-bit L/RGB/RGBA image as a parallel level-1 lossless PNG.

    Splits scanlines across the thread pool, applies PNG Sub filtering
    (RFC 2083 filter type 1) per strip without retaining a full-image filtered
    copy, compresses each strip independently via raw deflate (``wbits=-15``,
    ``Z_SYNC_FLUSH`` / ``Z_FINISH``), merges strip Adler-32 checksums in O(1)
    via :func:`_adler32_combine`, and writes multi-IDAT chunks directly into a
    single preallocated output buffer with parallel CRC-32 checksums.
    """
    color_type, channels = _UNCOMPRESSED_PNG_MODES[image.mode]
    width, height = image.size
    if width <= 0 or height <= 0:
        with io.BytesIO() as buffer:
            image.save(buffer, format="PNG", compress_level=1)
            return memoryview(buffer.getvalue())

    pixels = np.asarray(image, dtype=np.uint8).reshape(height, width * channels)
    scan_bytes = 1 + width * channels
    n_threads = 1 if height * scan_bytes <= 256 * 1024 else max(1, min(_PNG_THREADS, height))
    step_h = -(-height // n_threads)
    ranges = [(i * step_h, min(height, (i + 1) * step_h)) for i in range(-(-height // step_h))]
    n_parts = len(ranges)

    def _encode_strip(args: tuple[int, np.ndarray]) -> tuple[bytes, int, int]:
        idx, sub = args
        dst = np.empty((sub.shape[0], scan_bytes), dtype=np.uint8)
        dst[:, 0] = 1
        dst[:, 1 : 1 + channels] = sub[:, :channels]
        if width > 1:
            np.subtract(sub[:, channels:], sub[:, :-channels], out=dst[:, 1 + channels :])
        mv = memoryview(dst).cast("B")
        adler_part = zlib.adler32(mv, 1)
        compressor = zlib.compressobj(level=1, method=zlib.DEFLATED, wbits=-15)
        flush_mode = zlib.Z_FINISH if idx == n_parts - 1 else zlib.Z_SYNC_FLUSH
        comp = compressor.compress(mv) + compressor.flush(flush_mode)
        return comp, adler_part, mv.nbytes

    strip_args = [(i, pixels[r0:r1]) for i, (r0, r1) in enumerate(ranges)]
    if n_parts == 1:
        parts = [_encode_strip(strip_args[0])]
    else:
        parts = list(_png_pool().map(_encode_strip, strip_args))
    del strip_args, pixels

    adler = parts[0][1]
    for _, adler_next, length_next in parts[1:]:
        adler = _adler32_combine(adler, adler_next, length_next)
    adler &= 0xFFFFFFFF
    compressed: list[bytes] = [p[0] for p in parts]
    del parts

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    head = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
    end = _png_chunk(b"IEND", b"")
    idat_crc0 = zlib.crc32(b"IDAT")

    chunk_specs: list[tuple[int, int, int, bool, bool]] = []
    offset = len(head)
    for idx, comp in enumerate(compressed):
        has_hdr = idx == 0
        has_trl = idx == n_parts - 1
        plen = (2 if has_hdr else 0) + len(comp) + (4 if has_trl else 0)
        chunk_specs.append((idx, offset, plen, has_hdr, has_trl))
        offset += 8 + plen + 4

    output = np.empty(offset + len(end), dtype=np.uint8)
    out_mv = output.data.cast("B")
    out_mv[: len(head)] = head
    out_mv[offset:] = end

    def _write_idat(spec: tuple[int, int, int, bool, bool]) -> None:
        idx, off, plen, has_hdr, has_trl = spec
        comp = compressed[idx]
        compressed[idx] = b""
        struct.pack_into(">I4s", out_mv, off, plen, b"IDAT")
        pos = off + 8
        if has_hdr:
            out_mv[pos : pos + 2] = b"\x78\x01"
            pos += 2
        out_mv[pos : pos + len(comp)] = comp
        pos += len(comp)
        if has_trl:
            struct.pack_into(">I", out_mv, pos, adler)
        crc = zlib.crc32(out_mv[off + 8 : off + 8 + plen], idat_crc0) & 0xFFFFFFFF
        struct.pack_into(">I", out_mv, off + 8 + plen, crc)

    if n_parts == 1:
        _write_idat(chunk_specs[0])
    else:
        list(_png_pool().map(_write_idat, chunk_specs))
    return out_mv


def encode_png_uncompressed(image: PIL.Image.Image) -> memoryview:
    """Encode an 8-bit L/RGB/RGBA image as an uncompressed (zlib level 0) PNG.

    Every scanline uses filter type None and the zlib stream holds stored
    deflate blocks, so this decodes to exactly the pixels of ``image``. The
    common single-IDAT RGB output is written directly into its final buffer.
    Larger multi-IDAT images compute Adler-32 in parallel via
    :func:`_adler32_combine` and write stored blocks directly into IDAT chunks
    without allocating an intermediate full-stream buffer.
    """
    color_type, channels = _UNCOMPRESSED_PNG_MODES[image.mode]
    width, height = image.size
    if image.mode == "RGB" and width and height:
        scanline_bytes = height * (1 + width * channels)
        blocks = -(-scanline_bytes // _STORED_BLOCK)
        stream_size = 2 + scanline_bytes + 5 * blocks + 4
        if stream_size <= _IDAT_CHUNK:
            return _encode_rgb_png_single_idat(image, stream_size)

    pixels = np.asarray(image, dtype=np.uint8).reshape(height, width * channels)
    scan_bytes = 1 + width * channels
    raw = np.empty((height, scan_bytes), dtype=np.uint8)
    pool = _png_pool()
    n_threads = max(1, min(_PNG_THREADS, max(1, height)))
    step_h = max(1, -(-height // n_threads))
    h_ranges = [(i * step_h, min(height, (i + 1) * step_h)) for i in range(-(-height // step_h))]

    def fill_and_adler(args: tuple[int, int, np.ndarray]) -> tuple[int, int]:
        start, stop, sub = args
        raw[start:stop, 0] = 0
        raw[start:stop, 1:] = sub
        part = raw[start:stop].reshape(-1)
        return zlib.adler32(memoryview(part), 1), part.size

    if h_ranges:
        fill_args = [(s, e, pixels[s:e]) for s, e in h_ranges]
        part_adlers = list(pool.map(fill_and_adler, fill_args))
        del fill_args
        adler = part_adlers[0][0]
        for a2, l2 in part_adlers[1:]:
            adler = _adler32_combine(adler, a2, l2)
        adler &= 0xFFFFFFFF
    else:
        adler = 1
    del pixels

    raw_flat = raw.reshape(-1)
    size = raw_flat.size
    blocks = max(1, -(-size // _STORED_BLOCK))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    head = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
    end = _png_chunk(b"IEND", b"")

    chunks = max(1, min(_PNG_THREADS, blocks))
    blocks_per_chunk = -(-blocks // chunks)
    chunk_specs: list[tuple[int, int, int, int, int, bool, bool, int]] = []
    offset = len(head)
    for ci in range(chunks):
        b0 = ci * blocks_per_chunk
        b1 = min(blocks, (ci + 1) * blocks_per_chunk)
        if b0 >= b1:
            break
        raw0 = b0 * _STORED_BLOCK
        raw1 = min(size, b1 * _STORED_BLOCK)
        n_blocks = b1 - b0
        has_hdr = ci == 0
        has_trl = b1 == blocks
        payload_len = (2 if has_hdr else 0) + (raw1 - raw0) + 5 * n_blocks + (4 if has_trl else 0)
        chunk_specs.append((offset, b0, b1, raw0, raw1, has_hdr, has_trl, payload_len))
        offset += 8 + payload_len + 4

    output = np.empty(offset + len(end), dtype=np.uint8)
    output[: len(head)] = np.frombuffer(head, dtype=np.uint8)
    output[offset:] = np.frombuffer(end, dtype=np.uint8)
    idat_crc = zlib.crc32(b"IDAT")

    def write_idat_chunk(spec: tuple[int, int, int, int, int, bool, bool, int]) -> None:
        off, b0, b1, raw0, raw1, has_hdr, has_trl, plen = spec
        output[off : off + 8] = np.frombuffer(struct.pack(">I", plen) + b"IDAT", dtype=np.uint8)
        payload = output[off + 8 : off + 8 + plen]
        pos = 0
        if has_hdr:
            payload[0] = 0x78
            payload[1] = 0x01
            pos = 2
        n_full = (b1 - b0) - (1 if has_trl else 0)
        if n_full > 0:
            grid = payload[pos : pos + n_full * (_STORED_BLOCK + 5)].reshape(n_full, _STORED_BLOCK + 5)
            grid[:, 0] = 0
            grid[:, 1] = _STORED_BLOCK & 0xFF
            grid[:, 2] = _STORED_BLOCK >> 8
            grid[:, 3] = (~_STORED_BLOCK) & 0xFF
            grid[:, 4] = (~_STORED_BLOCK >> 8) & 0xFF
            grid[:, 5:] = raw_flat[raw0 : raw0 + n_full * _STORED_BLOCK].reshape(n_full, _STORED_BLOCK)
            pos += n_full * (_STORED_BLOCK + 5)
        if has_trl:
            rem = raw1 - (raw0 + n_full * _STORED_BLOCK)
            payload[pos] = 1
            payload[pos + 1] = rem & 0xFF
            payload[pos + 2] = rem >> 8
            payload[pos + 3] = (~rem) & 0xFF
            payload[pos + 4] = (~rem >> 8) & 0xFF
            payload[pos + 5 : pos + 5 + rem] = raw_flat[raw0 + n_full * _STORED_BLOCK : raw1]
            pos += 5 + rem
            payload[pos : pos + 4] = np.frombuffer(struct.pack(">I", adler), dtype=np.uint8)
        crc = zlib.crc32(memoryview(payload), idat_crc) & 0xFFFFFFFF
        output[off + 8 + plen : off + 12 + plen] = np.frombuffer(struct.pack(">I", crc), dtype=np.uint8)

    list(pool.map(write_idat_chunk, chunk_specs))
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
