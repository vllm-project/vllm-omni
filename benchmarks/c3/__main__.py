# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Portions derived from https://github.com/step-out/C3
# (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see benchmarks/c3/LICENSE).
"""CLI entrypoint for `python -m benchmarks.c3`."""

from __future__ import annotations

import sys

from benchmarks.c3.evaluate import main

if __name__ == "__main__":
    sys.exit(main())
