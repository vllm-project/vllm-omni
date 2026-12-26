# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Module entrypoint for `python -m benchmarks.duplex_computer_use`."""

from __future__ import annotations

from benchmarks.duplex_computer_use.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
