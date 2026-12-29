# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Base64 for realtime media with the host Python's wire semantics."""

import base64
import binascii

try:
    import pybase64
except ImportError:
    pybase64 = None

b64encode = pybase64.b64encode if pybase64 is not None else base64.b64encode


def b64decode(data: str, *, validate: bool = False) -> bytes:
    # pybase64's permissive decoder can read past padding ("AAA=A").
    # Use only its strict fast path. Let Python decide on noncanonical
    # padding, whitespace, non-ASCII input and the precise exception type.
    if pybase64 is not None and isinstance(data, str) and data.isascii():
        try:
            return pybase64.b64decode(data, validate=True)
        except (ValueError, binascii.Error):
            pass
    return base64.b64decode(data, validate=validate)
