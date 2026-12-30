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
    # Use only its strict fast path. When validate=True, an ASCII rejection
    # from pybase64 is already definitive, so fast-fail without re-scanning
    # via stdlib base64; for validate=False or non-ASCII input, let stdlib
    # handle whitespace, noncanonical padding, and non-ASCII semantics.
    if pybase64 is not None and isinstance(data, str) and data.isascii():
        try:
            return pybase64.b64decode(data, validate=True)
        except binascii.Error:
            if validate:
                raise
        except ValueError:
            if validate:
                raise binascii.Error("Invalid base64-encoded string") from None
    return base64.b64decode(data, validate=validate)
