# Copyright (c) 2023 Lifelong Robot Learning
# SPDX-License-Identifier: MIT
"""LIBERO runtime with package-local data paths and no interactive configuration."""

from pathlib import Path


def get_default_path_dict(custom_location=None):
    root = Path(custom_location).resolve() if custom_location else Path(__file__).resolve().parent
    return {
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "assets": str(root / "assets"),
        "datasets": str(root / "datasets"),
    }


def get_libero_path(query_key):
    return get_default_path_dict()[query_key]
