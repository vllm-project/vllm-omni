# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3-Small model package.

Do not eagerly import heavy model modules here: both the model registry and
pipeline registry import submodules directly, and importing ``pipeline.py``
on CPU-only environments must not pull in CUDA/Triton attention layers.
"""
