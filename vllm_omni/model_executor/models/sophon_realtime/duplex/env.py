# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Find the served Sophon-Realtime directory / address and whether its thinker has a vision tower, from the
``vllm serve`` command line and its ``--config`` file (no config plumbing needed)."""

import os
import sys

import yaml

_IPV4_WILDCARDS = (None, "", "0.0.0.0")


def _argv_after(flag):
    a = sys.argv
    for i, x in enumerate(a):
        if x == flag and i + 1 < len(a):
            return a[i + 1]
        if x.startswith(flag + "="):
            return x.split("=", 1)[1]
    return None


def _config_file_value(name):
    """``name`` from the YAML file of ``vllm serve --config``, under its dashed or underscored spelling."""
    path = _argv_after("--config")
    if not path:
        return None
    try:
        with open(path) as f:
            data = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(data, dict):
        return None
    for key in (name, name.replace("-", "_")):
        v = data.get(key)
        if isinstance(v, list):  # e.g. ``api-key: [k1, k2]``: any listed key works, use the first non-empty one
            v = next((x for x in v if x not in (None, "")), None)
        if v is not None:
            return str(v)
    return None


def serve_arg(name):
    """A ``vllm serve`` option: the command line wins over the ``--config`` file, as in vLLM."""
    return _argv_after("--" + name) or _config_file_value(name)


def model_dir():
    """SOPHON_MODEL, else the positional model of `vllm serve <model>` (local dir or HF id)."""
    if os.environ.get("SOPHON_MODEL"):
        return os.environ["SOPHON_MODEL"]
    a = sys.argv
    if "serve" in a:
        i = a.index("serve")
        if i + 1 < len(a) and not a[i + 1].startswith("-"):
            return a[i + 1]
    return serve_arg("model")


def port():
    return os.environ.get("SOPHON_PORT") or serve_arg("port") or "8000"


def base_url():
    """This server's own address: https when it serves TLS (``--ssl-keyfile`` or a combined ``--ssl-certfile``), its
    bound host unless that is a wildcard (``::`` maps to ``::1``, so an IPv6-only listener is reached)."""
    scheme = "https" if (serve_arg("ssl-keyfile") or serve_arg("ssl-certfile")) else "http"
    host = serve_arg("host")
    host = "127.0.0.1" if host in _IPV4_WILDCARDS else ("::1" if host == "::" else host)
    host = f"[{host}]" if ":" in host else host
    return f"{scheme}://{host}:{port()}"


def uds():
    """``--uds``: the server listens on a Unix socket only, so there is no TCP address to call back."""
    return serve_arg("uds")


def api_key():
    """The key `vllm serve` checks (``--api-key``, else ``VLLM_API_KEY``), for calls to this server's own endpoints."""
    return serve_arg("api-key") or os.environ.get("VLLM_API_KEY") or None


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

        cfg = get_hf_file_to_dict("thinker/config.json", d, revision=serve_arg("revision"))
    except Exception:  # noqa: BLE001
        cfg = None
    if cfg is not None:
        return "vision_config" in cfg
    return os.path.exists(os.path.join(d, "thinker", "visual.safetensors")) if os.path.isdir(d) else True
