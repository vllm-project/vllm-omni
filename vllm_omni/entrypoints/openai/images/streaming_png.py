# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Deterministic striped uncompressed-PNG and streaming PNG+Base64 encoder."""

from __future__ import annotations

import asyncio
import ctypes
import functools
import hashlib
import os
import platform
import shutil
import stat
import struct
import subprocess
import tempfile
import threading
import uuid
import zlib
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import PIL.Image
import pybase64 as base64
from vllm.logger import init_logger

logger = init_logger(__name__)

_ADLER_BASE = 65521
_MAX_STORED_BLOCK = 32768
_MIN_MULTI_STRIPE_BYTES = 131072
_TARGET_STRIPE_BYTES = 393216
_MAX_STRIPES = 160
_MAX_PNG_DIM = 0x7FFFFFFF
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_IEND = b"\x00\x00\x00\x00IEND\xaeB`\x82"
_EMPTY_STORED_BLOCK = b"\x00\x00\x00\xff\xff"
_IDAT_CRC_INIT = zlib.crc32(b"IDAT")

UNCOMPRESSED_PNG_MODES = {"L": (0, 1), "RGB": (2, 3), "RGBA": (6, 4)}
_CHANNELS_TO_COLOR_TYPE = {1: 0, 3: 2, 4: 6}

_CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "png_b64.cpp"
_NATIVE_LOCK = threading.Lock()
_NATIVE_LIB: ctypes.CDLL | None = None
_NATIVE_LOAD_FAILED = False

_P = ctypes.c_void_p
_U32 = ctypes.c_uint32
_U64 = ctypes.c_uint64
_SZ = ctypes.c_size_t
_I = ctypes.c_int

_NATIVE_SPECS: tuple[tuple[str, list[Any], Any], ...] = (
    ("omni_png_has_arm64_simd", [], _I),
    ("omni_png_default_threads", [], _U32),
    ("omni_png_size", [_U32, _U32, _U32, _U32], _SZ),
    ("omni_png_b64_size", [_U32, _U32, _U32, _U32], _SZ),
    ("omni_png_encode", [_P, _U32, _U32, _U32, _P, _SZ, _U32, _U32], _SZ),
    ("omni_png_b64_encode", [_P, _U32, _U32, _U32, _P, _SZ, _P, _SZ, _P, _SZ, _U32, _U32], _SZ),
    ("omni_png_stream_start", [_P, _U32, _U32, _U32, _P, _SZ, _P, _SZ, _U32, _U32, ctypes.POINTER(_SZ)], _P),
    ("omni_png_stream_next", [_P, _SZ, ctypes.POINTER(_P), ctypes.POINTER(_SZ)], _I),
    ("omni_png_stream_close", [_P], None),
    ("omni_atomic_load_u64", [_P], _U64),
    ("omni_atomic_store_u64", [_P, _U64], None),
    ("omni_atomic_cas_u64", [_P, _U64, _U64], _I),
    ("omni_atomic_fetch_add_u64", [_P, _U64], _U64),
)


@dataclass(frozen=True, slots=True)
class StripeSpec:
    y0: int
    y1: int
    raw_bytes: int
    payload_bytes: int
    extra_empty_blocks: int
    png_offset: int
    png_len: int


@dataclass(frozen=True, slots=True)
class EncodePlan:
    width: int
    height: int
    color_type: int
    row_pixel_bytes: int
    row_filtered_bytes: int
    total_png_len: int
    total_b64_len: int
    stripes: tuple[StripeSpec, ...]


def resolve_stripe_count(width: int, height: int, channels: int, requested_stripes: int = 0) -> int:
    if width <= 0 or height <= 0 or channels <= 0:
        return 0
    if requested_stripes > 0:
        return min(height, _MAX_STRIPES, requested_stripes)
    total_raw = height * (1 + width * channels)
    if total_raw < _MIN_MULTI_STRIPE_BYTES:
        return 1
    target = (total_raw + _TARGET_STRIPE_BYTES - 1) // _TARGET_STRIPE_BYTES
    return min(height, max(1, min(_MAX_STRIPES, target)))


def build_png_plan(width: int, height: int, channels: int, num_stripes: int = 0) -> EncodePlan:
    if width <= 0 or height <= 0 or width > _MAX_PNG_DIM or height > _MAX_PNG_DIM:
        raise ValueError(f"Invalid PNG dimensions: {width}x{height}")
    color_type = _CHANNELS_TO_COLOR_TYPE.get(channels)
    if color_type is None:
        raise ValueError(f"Unsupported channel count {channels}; expected 1, 3, or 4")

    s_count = resolve_stripe_count(width, height, channels, num_stripes)
    row_pixel_bytes = width * channels
    row_filtered_bytes = 1 + row_pixel_bytes

    png_cursor = 33
    stripes: list[StripeSpec] = []
    for s in range(s_count):
        y0 = (height * s) // s_count
        y1 = (height * (s + 1)) // s_count
        raw_bytes = (y1 - y0) * row_filtered_bytes
        zlib_hdr = 2 if s == 0 else 0
        k_min = (raw_bytes + _MAX_STORED_BLOCK - 1) // _MAX_STORED_BLOCK
        base_payload = zlib_hdr + raw_bytes + 5 * k_min
        extra = base_payload % 3
        payload_bytes = base_payload + 5 * extra
        if payload_bytes > _MAX_PNG_DIM:
            raise ValueError(f"PNG IDAT stripe payload exceeds 2 GiB limit: {payload_bytes}")
        idat_total = 12 + payload_bytes
        stripes.append(StripeSpec(y0, y1, raw_bytes, payload_bytes, extra, png_cursor, idat_total))
        png_cursor += idat_total

    total_png_len = png_cursor + 33
    return EncodePlan(
        width=width,
        height=height,
        color_type=color_type,
        row_pixel_bytes=row_pixel_bytes,
        row_filtered_bytes=row_filtered_bytes,
        total_png_len=total_png_len,
        total_b64_len=(total_png_len // 3) * 4,
        stripes=tuple(stripes),
    )


def png_b64_encoded_size(width: int, height: int, channels: int = 3) -> int:
    return build_png_plan(width, height, channels).total_b64_len


def is_uncompressed_png_eligible(image: Any) -> bool:
    if isinstance(image, PIL.Image.Image):
        return (
            image.mode in UNCOMPRESSED_PNG_MODES
            and 0 < image.width <= _MAX_PNG_DIM
            and 0 < image.height <= _MAX_PNG_DIM
        )
    if isinstance(image, np.ndarray) and image.dtype == np.uint8:
        if image.ndim == 2:
            return 0 < image.shape[0] <= _MAX_PNG_DIM and 0 < image.shape[1] <= _MAX_PNG_DIM
        if image.ndim == 3:
            return (
                0 < image.shape[0] <= _MAX_PNG_DIM
                and 0 < image.shape[1] <= _MAX_PNG_DIM
                and image.shape[2] in _CHANNELS_TO_COLOR_TYPE
            )
    return False


def as_contiguous_hwc_uint8(image: np.ndarray | PIL.Image.Image) -> tuple[np.ndarray, int, int, int]:
    if isinstance(image, PIL.Image.Image) and image.mode not in UNCOMPRESSED_PNG_MODES:
        raise ValueError(f"Unsupported PIL mode {image.mode!r}; expected L, RGB, or RGBA")
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image buffer, got dtype={arr.dtype}")
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3 or arr.shape[2] not in _CHANNELS_TO_COLOR_TYPE:
        raise ValueError(f"Expected HWC image with C in (1, 3, 4), got shape={arr.shape}")
    h, w, c = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    if h <= 0 or w <= 0 or h > _MAX_PNG_DIM or w > _MAX_PNG_DIM:
        raise ValueError(f"Invalid PNG dimensions: {w}x{h}")
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr, h, w, c


@functools.lru_cache(maxsize=1)
def _host_supports_arm64_crc32() -> bool:
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.lower().startswith("features"):
                    _, _, rhs = line.partition(":")
                    return "crc32" in rhs.split()
    except OSError:
        pass
    return False


def _native_isa_tag(arch: str) -> str:
    if arch == "aarch64" and _host_supports_arm64_crc32():
        return "crc"
    return "scalar"


def _native_cache_dir() -> Path:
    if override := os.getenv("VLLM_OMNI_NATIVE_CACHE_DIR"):
        base = Path(override)
    elif xdg := os.getenv("XDG_CACHE_HOME"):
        base = Path(xdg) / "vllm_omni" / "native"
    else:
        base = Path.home() / ".cache" / "vllm_omni" / "native"
    try:
        base.mkdir(parents=True, exist_ok=True)
        return base
    except OSError:
        pass

    fallback = Path(tempfile.gettempdir()) / f"vllm_omni_native_{os.getuid()}"
    try:
        fallback.mkdir(mode=0o700, exist_ok=True)
        st = os.lstat(fallback)
        if stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and (st.st_mode & 0o077) == 0:
            return fallback
    except OSError:
        pass
    return Path(tempfile.mkdtemp(prefix="vllm_omni_native_"))


def _configure_native_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    for name, argtypes, restype in _NATIVE_SPECS:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


def _compile_native_lib(src_path: Path, dst_path: Path, arch: str) -> bool:
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        return False

    base_flags = ["-O3", "-std=c++17", "-shared", "-fPIC", "-pthread"]
    if arch == "aarch64" and _host_supports_arm64_crc32():
        flag_variants: tuple[list[str], ...] = (["-march=armv8-a+crc", *base_flags], base_flags)
    else:
        flag_variants = (base_flags,)

    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    for flags in flag_variants:
        try:
            proc = subprocess.run(
                [compiler, *flags, str(src_path), "-o", str(tmp_path)],
                capture_output=True,
                timeout=60,
                check=False,
            )
            if proc.returncode == 0 and tmp_path.exists():
                os.replace(tmp_path, dst_path)
                return True
        except (OSError, subprocess.SubprocessError):
            return False
        finally:
            tmp_path.unlink(missing_ok=True)
    return False


def _reset_native_png_lib_cache() -> None:
    global _NATIVE_LIB, _NATIVE_LOAD_FAILED
    with _NATIVE_LOCK:
        _NATIVE_LIB = None
        _NATIVE_LOAD_FAILED = False


def load_native_png_lib(*, allow_compile: bool = True, force_retry: bool = False) -> ctypes.CDLL | None:
    """Return the compiled C++17 PNG+Base64 library, or ``None`` if unavailable."""
    global _NATIVE_LIB, _NATIVE_LOAD_FAILED
    mode = os.getenv("VLLM_OMNI_NATIVE_PNG_B64", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return None
    if _NATIVE_LIB is not None:
        return _NATIVE_LIB
    if _NATIVE_LOAD_FAILED and not force_retry:
        return None

    arch = platform.machine().lower()
    if mode == "auto" and not (
        os.name == "posix" and platform.system() == "Linux" and arch in ("aarch64", "x86_64", "amd64")
    ):
        return None

    with _NATIVE_LOCK:
        if _NATIVE_LIB is not None:
            return _NATIVE_LIB
        if _NATIVE_LOAD_FAILED and not force_retry:
            return None
        if not _CSRC_PATH.is_file():
            _NATIVE_LOAD_FAILED = True
            return None

        src_hash = hashlib.sha256(_CSRC_PATH.read_bytes()).hexdigest()[:16]
        isa_tag = _native_isa_tag(arch)
        so_path = _native_cache_dir() / f"png_b64_{arch}_{isa_tag}_{src_hash}.so"

        if not so_path.is_file():
            if not allow_compile:
                return None
            if not _compile_native_lib(_CSRC_PATH, so_path, arch):
                _NATIVE_LOAD_FAILED = True
                logger.debug("Native streaming PNG+Base64 compilation skipped/failed; using pure Python fallback.")
                return None

        try:
            _NATIVE_LIB = _configure_native_lib(ctypes.CDLL(str(so_path)))
            _NATIVE_LOAD_FAILED = False
        except (OSError, AttributeError):
            logger.debug("Failed to load native streaming PNG+Base64 library %s; using pure Python fallback.", so_path)
            _NATIVE_LIB = None
            _NATIVE_LOAD_FAILED = True
        return _NATIVE_LIB


def _bytes_ptr(data: bytes) -> tuple[int, int, Any]:
    if not data:
        return 0, 0, None
    buf = ctypes.c_char_p(data)
    return ctypes.cast(buf, ctypes.c_void_p).value or 0, len(data), buf


class _NativePngStream:
    def __init__(
        self,
        lib: ctypes.CDLL,
        arr: np.ndarray,
        w: int,
        h: int,
        c: int,
        prefix: bytes,
        suffix: bytes,
    ) -> None:
        self._lib = lib
        self._arr = arr
        self._handle: Any = None
        self._views: list[memoryview] = []
        self._ptr = ctypes.c_void_p(0)
        self._length = ctypes.c_size_t(0)
        self._keep = (_bytes_ptr(prefix), _bytes_ptr(suffix))
        pre_ptr, pre_len, _ = self._keep[0]
        suf_ptr, suf_len, _ = self._keep[1]
        total_len = ctypes.c_size_t(0)
        self._handle = lib.omni_png_stream_start(
            arr.ctypes.data,
            w,
            h,
            c,
            pre_ptr,
            pre_len,
            suf_ptr,
            suf_len,
            0,
            0,
            ctypes.byref(total_len),
        )

    @property
    def active(self) -> bool:
        return bool(self._handle)

    def next_chunk(self, want: int, *, copy: bool) -> bytes | memoryview | None:
        rc = int(
            self._lib.omni_png_stream_next(self._handle, want, ctypes.byref(self._ptr), ctypes.byref(self._length))
        )
        if rc == 0:
            return None
        if rc < 0:
            raise RuntimeError(f"omni_png_stream_next failed with rc={rc}")
        n = int(self._length.value)
        if copy:
            return ctypes.string_at(self._ptr.value, n)
        mv = memoryview((ctypes.c_char * n).from_address(self._ptr.value))
        self._views.append(mv)
        return mv

    def close(self) -> None:
        for mv in self._views:
            mv.release()
        self._views.clear()
        if self._handle:
            handle = self._handle
            self._handle = None
            self._lib.omni_png_stream_close(handle)

    def __del__(self) -> None:
        self.close()


def _png_header_raw(plan: EncodePlan) -> bytes:
    ihdr_body = b"IHDR" + struct.pack(">IIBBBBB", plan.width, plan.height, 8, plan.color_type, 0, 0, 0)
    return _PNG_SIGNATURE + struct.pack(">I", 13) + ihdr_body + struct.pack(">I", zlib.crc32(ihdr_body) & 0xFFFFFFFF)


def _png_trailer_raw(adler32: int) -> bytes:
    idat_body = b"IDAT\x01\x00\x00\xff\xff" + struct.pack(">I", adler32 & 0xFFFFFFFF)
    return struct.pack(">I", 9) + idat_body + struct.pack(">I", zlib.crc32(idat_body) & 0xFFFFFFFF) + _PNG_IEND


def _combine_adler32_partials(plan: EncodePlan, partials: list[tuple[int, int]]) -> int:
    g_s1, g_s2 = 1, 0
    for sp, (p_s1, p_s2) in zip(plan.stripes, partials):
        g_s2 = (g_s2 + (sp.raw_bytes % _ADLER_BASE) * g_s1 + p_s2) % _ADLER_BASE
        g_s1 = (g_s1 + p_s1) % _ADLER_BASE
    return (g_s2 << 16) | g_s1


def _encode_stripe_raw_into(plan: EncodePlan, stripe_idx: int, pixels: np.ndarray, dst: np.ndarray) -> tuple[int, int]:
    sp = plan.stripes[stripe_idx]
    rows = sp.y1 - sp.y0
    raw = np.empty((rows, plan.row_filtered_bytes), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = pixels[sp.y0 : sp.y1].reshape(rows, plan.row_pixel_bytes)
    raw_flat = raw.reshape(-1)

    adler_partial = zlib.adler32(memoryview(raw_flat), 0)
    dst_mv = memoryview(dst)
    struct.pack_into(">I4s", dst_mv, 0, sp.payload_bytes, b"IDAT")
    pos = 8
    if stripe_idx == 0:
        dst_mv[pos : pos + 2] = b"\x78\x01"
        pos += 2

    full_blocks, tail_len = divmod(sp.raw_bytes, _MAX_STORED_BLOCK)
    if full_blocks:
        stride = _MAX_STORED_BLOCK + 5
        grid = dst[pos : pos + full_blocks * stride].reshape(full_blocks, stride)
        grid[:, 0] = 0
        grid[:, 1] = _MAX_STORED_BLOCK & 0xFF
        grid[:, 2] = _MAX_STORED_BLOCK >> 8
        grid[:, 3] = (~_MAX_STORED_BLOCK) & 0xFF
        grid[:, 4] = ((~_MAX_STORED_BLOCK) >> 8) & 0xFF
        grid[:, 5:] = raw_flat[: full_blocks * _MAX_STORED_BLOCK].reshape(full_blocks, _MAX_STORED_BLOCK)
        pos += full_blocks * stride

    if tail_len:
        struct.pack_into("<BHH", dst_mv, pos, 0, tail_len, 0xFFFF ^ tail_len)
        pos += 5
        dst[pos : pos + tail_len] = raw_flat[full_blocks * _MAX_STORED_BLOCK :]
        pos += tail_len

    for _ in range(sp.extra_empty_blocks):
        dst_mv[pos : pos + 5] = _EMPTY_STORED_BLOCK
        pos += 5

    struct.pack_into(">I", dst_mv, pos, zlib.crc32(dst_mv[8:pos], _IDAT_CRC_INIT) & 0xFFFFFFFF)
    return adler_partial & 0xFFFF, (adler_partial >> 16) & 0xFFFF


def _encode_stripe_b64_py(plan: EncodePlan, stripe_idx: int, pixels: np.ndarray) -> tuple[bytes, tuple[int, int]]:
    buf = np.empty(plan.stripes[stripe_idx].png_len, dtype=np.uint8)
    partial = _encode_stripe_raw_into(plan, stripe_idx, pixels, buf)
    return base64.b64encode(memoryview(buf)), partial


def _map_pool(pool: ThreadPoolExecutor | None, fn: Callable[[int], Any], indices: range) -> list[Any]:
    if pool is None or len(indices) <= 1:
        return [fn(idx) for idx in indices]
    futures: list[Future[Any]] = []
    try:
        for idx in indices:
            futures.append(pool.submit(fn, idx))
        return [f.result() for f in futures]
    except BaseException:
        for f in futures:
            f.cancel()
        wait(futures)
        raise


def _encode_stripe_batch_py(
    plan: EncodePlan, arr: np.ndarray, start: int, stop: int, pool: ThreadPoolExecutor | None
) -> list[tuple[bytes, tuple[int, int]]]:
    return _map_pool(pool, lambda idx: _encode_stripe_b64_py(plan, idx, arr), range(start, stop))


def _stripes_per_batch(plan: EncodePlan, chunk_bytes: int) -> int:
    avg_stripe_b64 = max(1, (plan.total_b64_len - 88) // max(1, len(plan.stripes)))
    return max(1, min(8, chunk_bytes // avg_stripe_b64))


def encode_png_uncompressed_fast(
    image: np.ndarray | PIL.Image.Image,
    *,
    use_native: bool | None = None,
    pool: ThreadPoolExecutor | None = None,
) -> memoryview:
    """Encode an 8-bit L/RGB/RGBA image or uint8 HWC array as uncompressed PNG bytes."""
    arr, h, w, c = as_contiguous_hwc_uint8(image)
    lib = None if use_native is False else load_native_png_lib(allow_compile=True)
    if lib is not None:
        total = int(lib.omni_png_size(w, h, c, 0))
        if total > 0:
            out = np.empty(total, dtype=np.uint8)
            if int(lib.omni_png_encode(arr.ctypes.data, w, h, c, out.ctypes.data, total, 0, 0)) == total:
                return out.data.cast("B")

    plan = build_png_plan(w, h, c)
    out = np.empty(plan.total_png_len, dtype=np.uint8)
    out_mv = memoryview(out)
    out_mv[:33] = _png_header_raw(plan)

    def _run_stripe(idx: int) -> tuple[int, int]:
        sp = plan.stripes[idx]
        return _encode_stripe_raw_into(plan, idx, arr, out[sp.png_offset : sp.png_offset + sp.png_len])

    partials = _map_pool(pool, _run_stripe, range(len(plan.stripes)))
    out_mv[-33:] = _png_trailer_raw(_combine_adler32_partials(plan, partials))
    return out.data.cast("B")


def encode_png_b64_fast(
    image: np.ndarray | PIL.Image.Image,
    *,
    use_native: bool | None = None,
    pool: ThreadPoolExecutor | None = None,
) -> str:
    """Encode an 8-bit L/RGB/RGBA image or uint8 HWC array directly to Base64 PNG ASCII."""
    arr, h, w, c = as_contiguous_hwc_uint8(image)
    lib = None if use_native is False else load_native_png_lib(allow_compile=True)
    if lib is not None:
        total = int(lib.omni_png_b64_size(w, h, c, 0))
        if total > 0:
            out_buf = bytearray(total)
            out_c = (ctypes.c_char * total).from_buffer(out_buf)
            if (
                int(lib.omni_png_b64_encode(arr.ctypes.data, w, h, c, 0, 0, 0, 0, ctypes.addressof(out_c), total, 0, 0))
                == total
            ):
                return out_buf.decode("ascii")

    return base64.b64encode(encode_png_uncompressed_fast(arr, use_native=False, pool=pool)).decode("ascii")


def iter_png_b64_chunks(
    image: np.ndarray | PIL.Image.Image,
    prefix: bytes = b"",
    suffix: bytes = b"",
    *,
    first_chunk_bytes: int = 524288,
    chunk_bytes: int = 4194304,
    use_native: bool | None = None,
    pool: ThreadPoolExecutor | None = None,
    copy_chunks: bool = True,
) -> Iterator[bytes | memoryview]:
    """Stream ``prefix + base64(uncompressed_png) + suffix`` in chunks."""
    arr, h, w, c = as_contiguous_hwc_uint8(image)
    lib = None if use_native is False else load_native_png_lib(allow_compile=True)
    if lib is not None:
        stream = _NativePngStream(lib, arr, w, h, c, prefix, suffix)
        if stream.active:
            try:
                want = first_chunk_bytes
                while (chunk := stream.next_chunk(want, copy=copy_chunks)) is not None:
                    yield chunk
                    want = chunk_bytes
            finally:
                stream.close()
            return

    plan = build_png_plan(w, h, c)
    header_b64 = base64.b64encode(_png_header_raw(plan))
    yield prefix + header_b64 if prefix else header_b64

    n_stripes = len(plan.stripes)
    partials: list[tuple[int, int]] = []
    batch_size = _stripes_per_batch(plan, chunk_bytes)
    for start in range(0, n_stripes, batch_size):
        for b64_chunk, partial in _encode_stripe_batch_py(plan, arr, start, min(n_stripes, start + batch_size), pool):
            partials.append(partial)
            yield b64_chunk

    trailer_b64 = base64.b64encode(_png_trailer_raw(_combine_adler32_partials(plan, partials)))
    yield trailer_b64 + suffix if suffix else trailer_b64


async def _run_in_thread(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    loop = asyncio.get_running_loop()
    fut = loop.run_in_executor(None, functools.partial(fn, *args, **kwargs))
    try:
        return await asyncio.shield(fut)
    except BaseException:
        while not fut.done():
            try:
                await asyncio.shield(fut)
            except BaseException:
                pass
        raise


async def async_iter_png_b64_chunks(
    image: np.ndarray | PIL.Image.Image,
    prefix: bytes = b"",
    suffix: bytes = b"",
    *,
    first_chunk_bytes: int = 524288,
    chunk_bytes: int = 4194304,
    use_native: bool | None = None,
    pool: ThreadPoolExecutor | None = None,
    copy_chunks: bool = True,
) -> AsyncIterator[bytes | memoryview]:
    """Asynchronously stream ``prefix + base64(uncompressed_png) + suffix`` in chunks."""
    arr, h, w, c = as_contiguous_hwc_uint8(image)
    lib = None if use_native is False else await _run_in_thread(load_native_png_lib, allow_compile=True)
    if lib is not None:
        stream = _NativePngStream(lib, arr, w, h, c, prefix, suffix)
        if stream.active:
            try:
                want = first_chunk_bytes
                while (chunk := await _run_in_thread(stream.next_chunk, want, copy=copy_chunks)) is not None:
                    yield chunk
                    want = chunk_bytes
            finally:
                stream.close()
            return

    plan = build_png_plan(w, h, c)
    header_b64 = base64.b64encode(_png_header_raw(plan))
    yield prefix + header_b64 if prefix else header_b64

    n_stripes = len(plan.stripes)
    partials: list[tuple[int, int]] = []
    batch_size = _stripes_per_batch(plan, chunk_bytes)
    for start in range(0, n_stripes, batch_size):
        stop = min(n_stripes, start + batch_size)
        for b64_chunk, partial in await _run_in_thread(_encode_stripe_batch_py, plan, arr, start, stop, pool):
            partials.append(partial)
            yield b64_chunk

    trailer_b64 = base64.b64encode(_png_trailer_raw(_combine_adler32_partials(plan, partials)))
    yield trailer_b64 + suffix if suffix else trailer_b64
