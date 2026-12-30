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
    # Use only its strict fast path. When validate=True and the ASCII input
    # contains no "=" padding (which stdlib accepts in noncanonical forms
    # like "AAAAAAAAAAAAAAAA="), pybase64's rejection is already definitive.
    if pybase64 is not None and isinstance(data, str) and data.isascii():
        try:
            return pybase64.b64decode(data, validate=True)
        except binascii.Error:
            if validate and "=" not in data:
                raise
        except ValueError:
            if validate and "=" not in data:
                raise binascii.Error("Invalid base64-encoded string") from None
    return base64.b64decode(data, validate=validate)
