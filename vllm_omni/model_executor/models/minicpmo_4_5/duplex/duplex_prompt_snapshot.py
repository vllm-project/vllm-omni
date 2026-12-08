# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""An immutable wire snapshot for a duplex request's complete prompt IDs."""

import sys
from array import array


def pack_duplex_prompt_ids(ids: list[int]) -> bytes | list[int]:
    """Keep a native snapshot as one metadata value through the output worker."""
    try:
        values = array("i", ids)
    except (TypeError, OverflowError):
        return list(ids)
    if values.itemsize != 4:
        return list(ids)
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def unpack_duplex_prompt_ids(value: object) -> object:
    """Decode the signed little-endian wire form, accepting old list snapshots."""
    if not isinstance(value, bytes):
        return value
    values = array("i")
    if values.itemsize != 4 or len(value) % 4:
        raise ValueError("Invalid MiniCPM-o duplex prompt token snapshot")
    values.frombytes(value)
    if sys.byteorder != "little":
        values.byteswap()
    return values.tolist()
