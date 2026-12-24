# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check native availability before importing fixtures from other binding tests."""

from tests.rust import require_native

native = require_native()
