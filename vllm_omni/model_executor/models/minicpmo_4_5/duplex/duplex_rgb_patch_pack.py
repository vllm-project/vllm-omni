# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Optional native RGB patch packing for the Ascend CPU frame path."""

import ctypes
from pathlib import Path

import numpy as np


class RGBPatchPacker:
    def __init__(self, library, lookup):
        if lookup.shape != (3, 256) or lookup.dtype != np.uint16 or not lookup.flags.c_contiguous:
            raise ValueError("RGB patch packing requires three contiguous uint16 lookup tables")
        self.lookup = lookup
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.native = self.library.pack_bf16_rgb
        self.native.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t] * 3
        self.native.restype = None

    def pack(self, tile, patch_edge):
        if tile.ndim != 3 or tile.shape[2] != 3 or tile.dtype != np.uint8 or not tile.flags.c_contiguous:
            return None
        height, width = tile.shape[:2]
        if height == 0 or width == 0 or patch_edge <= 0 or height % patch_edge or width % patch_edge:
            return None
        bits = np.empty((3, patch_edge, height * width // patch_edge), dtype=np.uint16)
        self.native(tile.ctypes.data, self.lookup.ctypes.data, bits.ctypes.data, height, width, patch_edge)
        return bits
