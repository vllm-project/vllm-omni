# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Which library owns the Sage V3 pure-MXFP4 kernels in this process: deep_symm or deepklox.

deep_symm vendors the pure-MXFP4 Sage V3 kernels in ``namespace sycl_pure``, the
namespace deepklox uses for its own copy, and the two copies can take different
arguments. SYCL names a kernel after its type, so both libraries carry the same
device kernel names (``sycl_pure::QuantizePrepackedVKernel<...>``) and the runtime
keeps one per name: the library loaded *last* owns them, and a pure-MXFP4 launch
from the other one fails with ``UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX``.

  deepklox, then deep_symm  deepklox sageattn_v3 / quantize / prequant_accumulate fail; DeepSymm MXFP4 runs
  deep_symm, then deepklox  deepklox runs (bit-identical to a deepklox-only process); DeepSymm MXFP4 fails

Only the pure-MXFP4 kernels clash; deepklox hybrid and DeepSymm's BF16 / FP8 kernels are unaffected. Both
libraries are loaded whenever a ring runs (deepklox by vLLM, deep_symm by the ring module and the ipc_ce
transport), so vllm-omni picks the owner instead:

- the deepklox Sage V3 pure ring (``VLLM_OMNI_RING_ATTN_TYPE=klox_sage_v3_pure``) needs deepklox to own them:
  ``preload_deep_symm_for_klox_pure_ring`` loads deep_symm before deepklox, at ``import vllm_omni``;
- otherwise deepklox is loaded first and deep_symm owns them, so SAGE_ATTN_3 pure calls go to DeepSymm's
  copy of the kernel (``deep_symm.ring_attn.mxfp4``) once deep_symm is loaded.

The load order comes from the dynamic linker (``dl_iterate_phdr`` walks the link map in load order).
"""

import ctypes
import logging
import os
import sys

logger = logging.getLogger(__name__)

DEEP_SYMM = "deep_symm"
DEEPKLOX = "deepklox"
# The shared objects that carry the clashing kernels (name prefixes).
_LIBS = {
    DEEP_SYMM: ("deep_symm_cpp.",),
    DEEPKLOX: ("libdeepklox_sage_bsa.so", "libdeepklox_sage_attn.so"),
}
_KLOX_PURE_RING = "klox_sage_v3_pure"


class _DlPhdrInfo(ctypes.Structure):
    _fields_ = [
        ("dlpi_addr", ctypes.c_void_p),
        ("dlpi_name", ctypes.c_char_p),
        ("dlpi_phdr", ctypes.c_void_p),
        ("dlpi_phnum", ctypes.c_uint16),
    ]


_DL_ITERATE_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(_DlPhdrInfo), ctypes.c_size_t, ctypes.c_void_p)


def _load_index() -> dict[str, int]:
    """Position in the link map (= load order) of each clashing library that is loaded."""
    names: list[str] = []

    def collect(info, _size, _data):
        name = info.contents.dlpi_name
        names.append(os.path.basename(name.decode(errors="replace")) if name else "")
        return 0

    ctypes.CDLL(None).dl_iterate_phdr(_DL_ITERATE_CB(collect), None)
    index = {}
    for owner, prefixes in _LIBS.items():
        hits = [i for i, name in enumerate(names) if name.startswith(prefixes)]
        if hits:
            index[owner] = hits[0]
    return index


_warned_unknown_klox_lib = False


def _klox_pure_ring_selected() -> bool:
    return os.environ.get("VLLM_OMNI_RING_ATTN_TYPE", "").strip().lower() == _KLOX_PURE_RING


def pure_kernel_owner() -> str | None:
    """``DEEP_SYMM`` or ``DEEPKLOX``, whichever was loaded last, or None if neither is loaded.

    If deepklox is imported but its Sage library has a name ``_LIBS`` does not know (it was renamed once
    already), the order cannot be read; fall back to the order this module sets up: deep_symm first (so
    deepklox owns the names) with the deepklox pure ring, deepklox first (so deep_symm owns them) otherwise.
    """
    global _warned_unknown_klox_lib
    index = _load_index()
    if DEEP_SYMM in index and DEEPKLOX not in index and "deepklox._C" in sys.modules:
        if not _warned_unknown_klox_lib:
            _warned_unknown_klox_lib = True
            logger.warning(
                "deepklox is loaded but none of its libraries is one of %s; assuming the load order "
                "vllm_omni set up (%s owns the Sage V3 pure-MXFP4 kernel names).",
                ", ".join(_LIBS[DEEPKLOX]),
                DEEPKLOX if _klox_pure_ring_selected() else DEEP_SYMM,
            )
        return DEEPKLOX if _klox_pure_ring_selected() else DEEP_SYMM
    if not index:
        return None
    return max(index, key=lambda owner: index[owner])


def has_deep_symm_pure() -> bool:
    """deep_symm carries the vendored pure-MXFP4 kernels (``deep_symm.ring_attn.mxfp4``)."""
    try:
        from deep_symm.ring_attn import mxfp4  # noqa: F401
    except ImportError:
        return False
    return True


def preload_deep_symm_for_klox_pure_ring() -> None:
    """Load deep_symm before deepklox when the deepklox Sage V3 pure ring is selected.

    Only the import order matters: deepklox, loaded afterwards, then owns the pure kernels, and the ipc_ce
    transport still finds deep_symm's copy-engine relay. A no-op for every other ring type and when
    deep_symm is not installed. Called from ``vllm_omni/__init__.py`` so it runs in every process that
    imports vllm-omni, before vLLM or the attention backends load deepklox.
    """
    if not _klox_pure_ring_selected():
        return
    if DEEPKLOX in _load_index():
        logger.warning(
            "VLLM_OMNI_RING_ATTN_TYPE=%s: deepklox was loaded before vllm_omni, so deep_symm cannot be "
            "loaded ahead of it; if deep_symm is loaded later the deepklox pure ring will fail.",
            _KLOX_PURE_RING,
        )
        return
    try:
        from deep_symm import _C  # noqa: F401
    except ImportError:
        pass


_deepklox_owner_checked = False


def require_deepklox_pure_owner(what: str) -> None:
    """Raise a clear error instead of ``INVALID_KERNEL_ARGUMENT_INDEX`` when ``what`` is about to launch
    deepklox's pure-MXFP4 kernels but deep_symm owns their names. Checked until deep_symm is loaded, then
    settled: deepklox is loaded by the caller, so the order cannot change after that."""
    global _deepklox_owner_checked
    if _deepklox_owner_checked:
        return
    if pure_kernel_owner() == DEEP_SYMM and has_deep_symm_pure():
        raise RuntimeError(
            f"{what}: deep_symm was loaded after deepklox, so it owns the Sage V3 pure-MXFP4 kernel names and "
            "every deepklox pure launch fails (UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX). Set "
            f"VLLM_OMNI_RING_ATTN_TYPE={_KLOX_PURE_RING} in the environment of the server so vllm_omni loads "
            "deep_symm first; see vllm_omni/platforms/xpu/sycl_pure_owner.py."
        )
    if "deep_symm_cpp" in sys.modules:
        _deepklox_owner_checked = True
