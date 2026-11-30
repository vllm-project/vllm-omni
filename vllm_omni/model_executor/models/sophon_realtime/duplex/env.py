# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Find the served Sophon-Realtime directory / port and whether its thinker has a vision tower (no config plumbing
needed)."""

import os
import sys


def _argv_after(flag):
    a = sys.argv
    for i, x in enumerate(a):
        if x == flag and i + 1 < len(a):
            return a[i + 1]
        if x.startswith(flag + "="):
            return x.split("=", 1)[1]
    return None


def model_dir():
    """SOPHON_MODEL, else the positional model of `vllm serve <model>` (local dir or HF id)."""
    if os.environ.get("SOPHON_MODEL"):
        return os.environ["SOPHON_MODEL"]
    a = sys.argv
    if "serve" in a:
        i = a.index("serve")
        if i + 1 < len(a) and not a[i + 1].startswith("-"):
            return a[i + 1]
    return _argv_after("--model")


def port():
    return os.environ.get("SOPHON_PORT") or _argv_after("--port") or "8000"


def api_key():
    """The key `vllm serve` checks (``--api-key``, else ``VLLM_API_KEY``), for calls to this server's own endpoints."""
    return _argv_after("--api-key") or os.environ.get("VLLM_API_KEY") or None


def vision():
    """SOPHON_VISION=0/1 overrides; otherwise look for a vision tower in <model>/thinker/config.json (a local folder,
    or a Hugging Face id read from the hub cache at ``--revision``). Unreadable: assume the released vision model."""
    v = os.environ.get("SOPHON_VISION")
    if v is not None:
        return v == "1"
    d = model_dir()
    if not d:
        return True
    try:  # vLLM's hub helper: a local folder is read directly, a repo id from the hub cache (same as the root config)
        from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

        cfg = get_hf_file_to_dict("thinker/config.json", d, revision=_argv_after("--revision"))
    except Exception:  # noqa: BLE001
        cfg = None
    if cfg is not None:
        return "vision_config" in cfg
    return os.path.exists(os.path.join(d, "thinker", "visual.safetensors")) if os.path.isdir(d) else True
