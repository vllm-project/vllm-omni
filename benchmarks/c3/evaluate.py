# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Portions derived from https://github.com/step-out/C3
# (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see benchmarks/c3/LICENSE).
"""CLI and evaluation pipeline for the C3 bilingual spoken dialogue benchmark on vLLM-Omni."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import re
import shlex
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
import torch
from pydantic import JsonValue

from benchmarks.c3.client import (
    DEFAULT_ASR_MODEL_ID,
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    AudioContentWireFormat,
    C3JudgeEndpointConfig,
    ModelRequestProfile,
    build_model_chat_template_kwargs,
    compute_generation_config_sha256,
    compute_judge_config_sha256,
    discover_served_model_id,
    judge_single_c3_instance,
    load_c3_judge_configs,
    resolve_bearer_headers,
    resolve_effective_model_profile,
    resolve_openai_api_url,
    run_c3_instance_generation,
    sanitize_endpoint_origin,
    validate_http_endpoint_url,
)
from benchmarks.c3.dataset import (
    C3_DATASET_ID,
    C3_DATASET_REVISION,
    C3DatasetIdentity,
    C3InstanceRecord,
    EvaluationScope,
    LanguageCode,
    LanguageSelection,
    compute_file_sha256,
    download_c3_dataset,
    load_c3_instances,
    read_json_file,
    resolve_safe_dataset_file,
    resolve_safe_output_path,
    select_subtask_specs,
    validate_c3_dataset,
    validate_safe_task_key,
    verify_c3_dataset_against_inventory,
    write_json_safe,
    write_text_atomic,
)
from benchmarks.c3.metrics import compute_language_c3_metrics, format_c3_markdown_table
from benchmarks.c3.prompts import build_c3_judge_messages, parse_c3_judge_verdict

logger = logging.getLogger(__name__)

EvaluationPhase = Literal["all", "generate", "judge", "score"]
REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parent

SENSITIVE_ENV_SEGMENTS: frozenset[str] = frozenset(
    {
        "KEY",
        "KEYS",
        "APIKEY",
        "TOKEN",
        "SECRET",
        "SECRETS",
        "PASS",
        "PASSWORD",
        "PASSWD",
        "PASSPHRASE",
        "CREDENTIAL",
        "CREDENTIALS",
        "AUTH",
        "AUTHORIZATION",
        "BEARER",
        "COOKIE",
        "COOKIES",
        "SESSIONID",
        "HEADER",
        "HEADERS",
        "JWT",
        "NETRC",
        "USERINFO",
        "CERT",
        "OAUTH",
        "OAUTH2",
        "SASL",
    }
)
SENSITIVE_FLAG_SEGMENTS: frozenset[str] = frozenset(
    {
        "key",
        "keys",
        "apikey",
        "token",
        "secret",
        "secrets",
        "pass",
        "password",
        "passwd",
        "pwd",
        "passphrase",
        "credential",
        "credentials",
        "auth",
        "authorization",
        "bearer",
        "cookie",
        "cookies",
        "sessionid",
        "header",
        "headers",
        "jwt",
        "user",
        "username",
        "login",
        "netrc",
        "cert",
        "oauth",
        "oauth2",
        "sasl",
    }
)
SAFE_KEY_FLAGS: frozenset[str] = frozenset(
    {
        "sort-key",
        "sort-keys",
        "cache-key",
        "partition-key",
        "extra-keys",
        "max-tokens",
        "max-total-tokens",
        "max-num-batched-tokens",
        "tokenizer",
        "tokenizer-mode",
        "tokenizer-revision",
        "skip-tokenizer-init",
    }
)
SAFE_ENV_NAMES: frozenset[str] = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "ASCEND_RT_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "ZE_AFFINITY_MASK",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NCCL_P2P_DISABLE",
        "NCCL_IB_DISABLE",
        "NCCL_DEBUG",
        "TORCH_CUDA_ARCH_LIST",
        "PYTHONUNBUFFERED",
        "VLLM_ATTENTION_BACKEND",
        "VLLM_WORKER_MULTIPROC_METHOD",
        "VLLM_LOGGING_LEVEL",
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
    }
)
SHELL_WRAPPER_NAMES: frozenset[str] = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish", "csh", "tcsh"})
SAFE_SERVER_EXECUTABLES: frozenset[str] = frozenset(
    {
        "env",
        "uv",
        "python",
        "python3",
        "vllm",
        "vllm-omni",
        "sgl-omni",
        "sglang_omni",
        "sglang",
        "torchrun",
    }
)
SAFE_SUBCOMMANDS: frozenset[str] = frozenset({"run", "serve", "launch"})
SAFE_BOOLEAN_FLAGS: frozenset[str] = frozenset(
    {
        "--omni",
        "--no-sync",
        "--enforce-eager",
        "--enable-prefix-caching",
        "--no-enable-prefix-caching",
        "--trust-remote-code",
        "--disable-cuda-graph",
        "--enable-metrics",
        "--enable-torch-compile",
        "--skip-server-warmup",
        "--disable-log-requests",
        "--no-enable-log-requests",
        "--skip-tokenizer-init",
        "--enable-auto-tool-choice",
    }
)
SAFE_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--model-path",
        "--model",
        "--model-name",
        "--served-model-name",
        "--deploy-config",
        "--stage-configs-path",
        "--stage-id",
        "--omni-master-address",
        "--omni-master-port",
        "--api-server-count",
        "--gpu-memory-utilization",
        "--max-model-len",
        "--max-num-seqs",
        "--max-num-batched-tokens",
        "--max-tokens",
        "--max-total-tokens",
        "--tokenizer",
        "--tokenizer-mode",
        "--tokenizer-revision",
        "--kv-cache-memory-bytes",
        "--tensor-parallel-size",
        "--pipeline-parallel-size",
        "--data-parallel-size",
        "--mm-processor-cache-gb",
        "--generation-config",
        "--port",
        "--host",
        "--tp",
        "--tp-size",
        "--dp",
        "--dp-size",
        "--pp-size",
        "--ep-size",
        "--dtype",
        "--quantization",
        "--moe-backend",
        "--attention-backend",
        "--reasoning-parser",
        "--tool-call-parser",
        "--device",
        "--seed",
        "--log-level",
        "--chat-template",
        "--config",
        "--config-path",
        "--revision",
        "--download-dir",
    }
)
CANONICAL_SENSITIVE_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "openai_api_key",
        "anthropic_api_key",
        "hf_token",
        "token",
        "access_token",
        "auth_token",
        "bearer_token",
        "secret",
        "client_secret",
        "password",
        "passwd",
        "pass",
        "passphrase",
        "credential",
        "credentials",
        "authorization",
        "header",
        "headers",
        "cookie",
        "cookies",
        "user",
        "username",
        "proxy_user",
        "cert",
    }
)
BLOCKED_LONG_CODE_FLAGS: frozenset[str] = frozenset({"c", "e", "eval", "command", "exec", "code", "script"})
SAFE_PLAIN_LONG_FLAG_RE = re.compile(r"^--[A-Za-z_][A-Za-z0-9_-]*$")
SAFE_EXECUTABLE_TOKEN_RE = re.compile(r"^(?:/[A-Za-z0-9_./-]+|[A-Za-z0-9_.-]+)$")
SAFE_SCALAR_VALUE_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
SAFE_HOST_VALUE_RE = re.compile(r"^\[?[A-Za-z0-9_.:-]+\]?$")
SAFE_ENV_VALUE_RE = re.compile(r"^[A-Za-z0-9_.,:/-]+$")
SAFE_MODULE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
EMBEDDED_URL_USERINFO_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"/\\<>]+@")
KNOWN_TOKEN_PREFIX_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,}|"
    r"github_pat_[A-Za-z0-9_]{8,}|xox[bp]-[A-Za-z0-9-]{8,}|"
    r"AKIA[0-9A-Z]{12,}|ASIA[0-9A-Z]{12,}|eyJ[A-Za-z0-9_-]{10,}\.)"
)


def configure_quiet_http_loggers() -> None:
    for logger_name in ("httpx", "httpcore"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def compute_c3_code_fingerprint() -> str:
    hasher = hashlib.sha256()
    for filename in ("dataset.py", "prompts.py", "metrics.py", "client.py", "evaluate.py"):
        file_bytes = (PACKAGE_ROOT / filename).read_bytes()
        hasher.update(filename.encode("utf-8") + b"\0" + file_bytes + b"\0")
    return hasher.hexdigest()[:12]


def _split_identifier_segments(identifier: str) -> list[str]:
    decamelized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", identifier)
    return [part for part in re.split(r"[^A-Za-z0-9]+", decamelized) if part]


def _is_sensitive_env_name(variable_name: str) -> bool:
    segments = [part.upper() for part in _split_identifier_segments(variable_name)]
    return any(part in SENSITIVE_ENV_SEGMENTS for part in segments)


def _is_sensitive_cli_flag(flag_token: str) -> bool:
    if flag_token == "-H":
        return True
    if not flag_token.startswith("--"):
        return False
    segments = [part.lower() for part in _split_identifier_segments(flag_token.lstrip("-"))]
    hyphenated = "-".join(segments)
    if hyphenated in SAFE_KEY_FLAGS:
        return False
    return any(part in SENSITIVE_FLAG_SEGMENTS for part in segments)


def _has_url_userinfo(token_value: str) -> bool:
    if EMBEDDED_URL_USERINFO_RE.search(token_value) is not None:
        return True
    if "://" not in token_value:
        return False
    try:
        parsed = urlsplit(token_value)
        return parsed.username is not None or parsed.password is not None
    except ValueError:
        return True


def _contains_embedded_credential_syntax(argument_value: str) -> bool:
    if _has_url_userinfo(argument_value):
        return True
    if re.search(r"\bBearer\s+\S+", argument_value, flags=re.IGNORECASE):
        return True
    if KNOWN_TOKEN_PREFIX_RE.search(argument_value) is not None:
        return True
    for key_match in re.finditer(r'([A-Za-z][A-Za-z0-9_.-]*)["\']*\s*(?:[:=]|->)', argument_value):
        key_id = key_match.group(1)
        if _is_sensitive_cli_flag(f"--{key_id}") or _is_sensitive_env_name(key_id):
            return True
    for xml_match in re.finditer(r"<([A-Za-z][A-Za-z0-9_.-]*)>", argument_value):
        tag_id = xml_match.group(1)
        if tag_id.upper() == "REDACTED":
            continue
        if _is_sensitive_cli_flag(f"--{tag_id}") or _is_sensitive_env_name(tag_id):
            return True
    if not any(ch.isspace() for ch in argument_value) and not argument_value.startswith("-"):
        return False
    try:
        inner_tokens = shlex.split(argument_value, posix=True)
    except ValueError:
        return True
    for sub in inner_tokens:
        is_short = sub.startswith("-") and not sub.startswith("--") and len(sub) >= 2
        if is_short and not sub[1:].isdigit():
            return True
        if sub.startswith("-") and "=" in sub:
            subflag, subval = sub.split("=", 1)
            if _is_sensitive_cli_flag(subflag) or _has_url_userinfo(subval):
                return True
        elif _is_sensitive_cli_flag(sub) or _has_url_userinfo(sub):
            return True
    return False


def _is_safe_executable_token(raw_token: str) -> bool:
    if (
        ".." in raw_token
        or SAFE_EXECUTABLE_TOKEN_RE.fullmatch(raw_token) is None
        or _has_url_userinfo(raw_token)
        or _contains_embedded_credential_syntax(raw_token)
    ):
        return False
    exe_name = Path(raw_token).name.lower()
    return (
        exe_name in SAFE_SERVER_EXECUTABLES
        or exe_name in SHELL_WRAPPER_NAMES
        or bool(re.fullmatch(r"python3\.\d+", exe_name))
    )


def _is_well_formed_sensitive_flag_name(flag_token: str) -> bool:
    if _has_url_userinfo(flag_token) or KNOWN_TOKEN_PREFIX_RE.search(flag_token) is not None:
        return False
    if SAFE_PLAIN_LONG_FLAG_RE.fullmatch(flag_token) is None:
        return False
    normalized_plain = flag_token.lstrip("-").lower().replace("-", "_")
    return normalized_plain in CANONICAL_SENSITIVE_LEAF_NAMES


def _is_safe_flag_scalar_value(flag_token: str, value_token: str) -> bool:
    lowered_flag = flag_token.lower()
    if ".." in value_token or _has_url_userinfo(value_token) or _contains_embedded_credential_syntax(value_token):
        return False
    if lowered_flag in ("--host", "--omni-master-address"):
        return "://" not in value_token and bool(SAFE_HOST_VALUE_RE.fullmatch(value_token))
    if lowered_flag == "--device":
        return bool(re.fullmatch(r"^(?:cpu|cuda(?::\d+)?|xpu(?::\d+)?|npu(?::\d+)?)$", value_token))
    return bool(SAFE_SCALAR_VALUE_RE.fullmatch(value_token))


def sanitize_launch_command(launch_command: str | None, *, nesting_depth: int = 0) -> str | None:
    """Allowlist-based, fail-closed launch command sanitizer preventing credential leaks."""
    if launch_command is None:
        return None
    stripped = launch_command.strip()
    if not stripped:
        return None
    if nesting_depth > 3:
        raise ValueError("Nested shell wrappers exceed maximum depth in --launch-command")
    if any(ch in stripped for ch in ("\n", "\r", "\x00")):
        raise ValueError("Control characters are not permitted in --launch-command")
    if "`" in stripped or "$(" in stripped:
        raise ValueError("Command substitution is not permitted in --launch-command")
    try:
        lexer = shlex.shlex(stripped, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        punct_tokens = list(lexer)
        raw_tokens = shlex.split(stripped, posix=True)
    except ValueError:
        raise ValueError("Invalid shell quoting in --launch-command") from None
    if any(pt in {";", "|", "||", "&&", "&", "(", ")"} for pt in punct_tokens):
        raise ValueError("Shell compound operators are not permitted in --launch-command")

    sanitized_tokens: list[str] = []
    executable_seen = False
    serve_positional_allowed = False
    serve_positional_consumed = False
    current_executable = ""
    index = 0
    while index < len(raw_tokens):
        token = raw_tokens[index]
        if not executable_seen:
            if (
                not token.startswith("-")
                and "=" in token
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token.split("=", 1)[0])
            ):
                env_name, env_val = token.split("=", 1)
                if _has_url_userinfo(env_val) or _contains_embedded_credential_syntax(env_val):
                    if _is_sensitive_env_name(env_name):
                        sanitized_tokens.append(f"{env_name}=<REDACTED>")
                    else:
                        raise ValueError("Embedded credentials in environment assignment are not permitted")
                elif _is_sensitive_env_name(env_name):
                    sanitized_tokens.append(f"{env_name}=<REDACTED>")
                elif env_name in SAFE_ENV_NAMES and ".." not in env_val and bool(SAFE_ENV_VALUE_RE.fullmatch(env_val)):
                    sanitized_tokens.append(token)
                else:
                    raise ValueError(
                        "Unsupported environment assignment in --launch-command; "
                        "only allowlisted runtime variables or redacted credential variables are permitted"
                    )
                index += 1
            elif token.startswith("-"):
                raise ValueError("Unexpected option before executable in --launch-command")
            else:
                if not _is_safe_executable_token(token):
                    raise ValueError("Unsupported or unsafe executable token in --launch-command")
                candidate_name = Path(token).name.lower()
                if candidate_name == "env":
                    sanitized_tokens.append(token)
                    index += 1
                elif candidate_name in SHELL_WRAPPER_NAMES:
                    if index + 3 != len(raw_tokens):
                        raise ValueError(
                            f"Shell wrapper {candidate_name} in --launch-command must have exact form "
                            f"'{candidate_name} -c|-lc <quoted-command>'"
                        )
                    wrapper_flag = raw_tokens[index + 1]
                    script_body = raw_tokens[index + 2]
                    if wrapper_flag not in ("-c", "-lc") or script_body.startswith("-"):
                        raise ValueError(f"Unsupported {candidate_name} wrapper flags in --launch-command")
                    nested_sanitized = sanitize_launch_command(script_body, nesting_depth=nesting_depth + 1)
                    assert nested_sanitized is not None
                    sanitized_tokens.extend([token, wrapper_flag, nested_sanitized])
                    index += 3
                    executable_seen = True
                    current_executable = candidate_name
                else:
                    executable_seen = True
                    current_executable = candidate_name
                    sanitized_tokens.append(token)
                    index += 1
        elif token.startswith("-") and not token.startswith("--"):
            if token == "-H":
                if index + 1 >= len(raw_tokens) or raw_tokens[index + 1].startswith("-"):
                    raise ValueError("Option -H requires a header value in --launch-command")
                sanitized_tokens.extend(["-H", "<REDACTED>"])
                index += 2
            elif token == "-m" and current_executable.startswith("python"):
                if index + 1 >= len(raw_tokens) or raw_tokens[index + 1].startswith("-"):
                    raise ValueError("Option -m requires a Python module name in --launch-command")
                mod_tok = raw_tokens[index + 1]
                if not SAFE_MODULE_NAME_RE.fullmatch(mod_tok) or _contains_embedded_credential_syntax(mod_tok):
                    raise ValueError("Invalid Python module name in --launch-command")
                sanitized_tokens.extend(["-m", mod_tok])
                index += 2
            else:
                raise ValueError("Unsupported or ambiguous short option in --launch-command; use explicit long --flags")
        elif token.startswith("--") and "=" in token:
            flag_part, value_part = token.split("=", 1)
            norm_flag = flag_part.lstrip("-").lower()
            if norm_flag in BLOCKED_LONG_CODE_FLAGS:
                raise ValueError("Inline code option is not permitted in --launch-command")
            if _is_sensitive_cli_flag(flag_part):
                if not _is_well_formed_sensitive_flag_name(flag_part):
                    raise ValueError("Malformed sensitive option name in --launch-command")
                sanitized_tokens.append(f"{flag_part}=<REDACTED>")
            elif flag_part.lower() in SAFE_VALUE_FLAGS and _is_safe_flag_scalar_value(flag_part, value_part):
                sanitized_tokens.append(token)
            else:
                raise ValueError("Unsupported option or non-scalar value in --launch-command")
            index += 1
        elif token.startswith("--"):
            norm_flag = token.lstrip("-").lower()
            if norm_flag in BLOCKED_LONG_CODE_FLAGS:
                raise ValueError("Inline code option is not permitted in --launch-command")
            if _is_sensitive_cli_flag(token):
                if not _is_well_formed_sensitive_flag_name(token):
                    raise ValueError("Malformed sensitive option name in --launch-command")
                if index + 1 >= len(raw_tokens) or raw_tokens[index + 1].startswith("-"):
                    raise ValueError("Sensitive option requires a non-flag value in --launch-command")
                sanitized_tokens.extend([token, "<REDACTED>"])
                index += 2
            elif norm_flag in {f.lstrip("-") for f in SAFE_BOOLEAN_FLAGS}:
                sanitized_tokens.append(token)
                index += 1
            elif token.lower() in SAFE_VALUE_FLAGS:
                if index + 1 >= len(raw_tokens) or raw_tokens[index + 1].startswith("-"):
                    raise ValueError("Allowlisted option requires a scalar value in --launch-command")
                val_tok = raw_tokens[index + 1]
                if not _is_safe_flag_scalar_value(token, val_tok):
                    raise ValueError("Unsafe or non-scalar option value in --launch-command")
                sanitized_tokens.extend([token, val_tok])
                index += 2
            else:
                raise ValueError("Unsupported CLI option in --launch-command")
        elif _has_url_userinfo(token) or _contains_embedded_credential_syntax(token):
            raise ValueError("Embedded credentials are not permitted in --launch-command")
        elif token in SAFE_SUBCOMMANDS:
            sanitized_tokens.append(token)
            if token == "serve":
                serve_positional_allowed = True
            index += 1
        elif _is_safe_executable_token(token):
            candidate_name = Path(token).name.lower()
            if candidate_name in SHELL_WRAPPER_NAMES:
                if index + 3 != len(raw_tokens):
                    raise ValueError(
                        f"Shell wrapper {candidate_name} in --launch-command must have exact form "
                        f"'{candidate_name} -c|-lc <quoted-command>'"
                    )
                wrapper_flag = raw_tokens[index + 1]
                script_body = raw_tokens[index + 2]
                if wrapper_flag not in ("-c", "-lc") or script_body.startswith("-"):
                    raise ValueError(f"Unsupported {candidate_name} wrapper flags in --launch-command")
                nested_sanitized = sanitize_launch_command(script_body, nesting_depth=nesting_depth + 1)
                assert nested_sanitized is not None
                sanitized_tokens.extend([token, wrapper_flag, nested_sanitized])
                index += 3
                current_executable = candidate_name
            else:
                if candidate_name.startswith("python"):
                    current_executable = candidate_name
                sanitized_tokens.append(token)
                index += 1
        elif (
            serve_positional_allowed
            and not serve_positional_consumed
            and ".." not in token
            and "://" not in token
            and bool(SAFE_SCALAR_VALUE_RE.fullmatch(token))
        ):
            serve_positional_consumed = True
            sanitized_tokens.append(token)
            index += 1
        else:
            raise ValueError("Unsupported positional argument in --launch-command")
    if not executable_seen:
        raise ValueError("Missing command executable in --launch-command")
    return shlex.join(sanitized_tokens)


@contextlib.contextmanager
def exclusive_output_dir_lock(output_dir: Path) -> Iterator[None]:
    """Acquire a non-blocking exclusive flock on `<output_dir>/.c3.lock` so concurrent processes never clobber files."""
    if output_dir.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = resolve_safe_output_path(output_dir, ".c3.lock")
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another C3 evaluation process already holds the lock on {output_dir}; "
                "wait for it to finish or choose a distinct --output-dir"
            ) from exc
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def query_package_version(distribution_name: str) -> str | None:
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_short_command(*args: str, cwd: Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            args,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def read_first_prefixed_line(file_path: str, prefix: str) -> str | None:
    target = Path(file_path)
    if not target.is_file():
        return None
    try:
        for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(prefix):
                _, _, rhs = line.partition(":")
                return rhs.strip() or line.strip()
    except OSError:
        return None
    return None


def collect_runtime_environment_snapshot() -> dict[str, JsonValue]:
    """Capture host, GPU, repository commit, and Python package versions of the current benchmark client process."""
    inventory: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        name = dist.name
        if isinstance(name, str) and name:
            inventory[name.lower()] = dist.version
    ordered_inventory: dict[str, JsonValue] = {name: inventory[name] for name in sorted(inventory)}
    package_payload = json.dumps(ordered_inventory, sort_keys=True, separators=(",", ":"))
    repo_status = run_short_command("git", "status", "--porcelain", cwd=REPO_ROOT)
    try:
        cudnn_raw = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    except (AttributeError, OSError, RuntimeError):
        cudnn_raw = None
    cudnn_version: int | None = int(cudnn_raw) if isinstance(cudnn_raw, int) else None

    return {
        "snapshot_role": "benchmark_client_process",
        "repository": {
            "commit": run_short_command("git", "rev-parse", "HEAD", cwd=REPO_ROOT),
            "branch": run_short_command("git", "branch", "--show-current", cwd=REPO_ROOT),
            "dirty": None if repo_status is None else bool(repo_status),
        },
        "host": {
            "platform": platform.platform(),
            "cpu_model": read_first_prefixed_line("/proc/cpuinfo", "model name"),
            "logical_cpus": os.cpu_count(),
            "memory_total_kib": read_first_prefixed_line("/proc/meminfo", "MemTotal"),
        },
        "gpu": {
            "nvidia_smi_csv": run_short_command(
                "nvidia-smi",
                "--query-gpu=index,name,uuid,memory.total,driver_version,pstate,"
                "power.limit,clocks.sm,clocks.mem,compute_cap",
                "--format=csv,noheader,nounits",
            ),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_cuda_build": torch.version.cuda,
            "cudnn_version": cudnn_version,
        },
        "packages": {
            name: query_package_version(name)
            for name in (
                "torch",
                "vllm",
                "vllm-omni",
                "transformers",
                "soundfile",
                "httpx",
            )
        },
        "dependency_inventory": ordered_inventory,
        "dependency_freeze_sha256": hashlib.sha256(package_payload.encode("utf-8")).hexdigest(),
    }


def validate_saved_environment_snapshot(
    raw_snapshot: JsonValue,
    *,
    manifest_label: str = "run.json",
) -> dict[str, JsonValue] | None:
    if raw_snapshot is None:
        return None
    if not isinstance(raw_snapshot, dict):
        raise ValueError(f"Malformed generation_environment in {manifest_label}: expected object or null")
    required_blocks = ("repository", "host", "gpu", "packages", "dependency_inventory")
    if not all(isinstance(raw_snapshot.get(block), dict) for block in required_blocks):
        raise ValueError(f"Malformed generation_environment structure in {manifest_label}")
    raw_freeze = raw_snapshot.get("dependency_freeze_sha256")
    if not isinstance(raw_freeze, str) or not raw_freeze:
        raise ValueError(f"Malformed generation_environment dependency_freeze_sha256 in {manifest_label}")
    out: dict[str, JsonValue] = {
        "snapshot_role": str(raw_snapshot.get("snapshot_role", "benchmark_client_process")),
        "repository": raw_snapshot["repository"],
        "host": raw_snapshot["host"],
        "gpu": raw_snapshot["gpu"],
        "packages": raw_snapshot["packages"],
        "dependency_inventory": raw_snapshot["dependency_inventory"],
        "dependency_freeze_sha256": raw_freeze,
    }
    return out


def collect_c3_provenance(
    *,
    model_id: str,
    discovered_served_model: str | None,
    model_revision: str | None,
    dataset_revision: str | None,
    launch_command: str | None,
    evaluation_input_sha256: str,
    selected_audio_sha256: str,
    is_subset_of_saved_generation: bool,
    parent_generation_selection_sha256: str | None,
    server_config: dict[str, JsonValue],
    manual_annotations_metadata: dict[str, JsonValue] | None,
    saved_generation_environment: dict[str, JsonValue] | None,
    saved_generation_environment_history: list[JsonValue] | None = None,
) -> dict[str, JsonValue]:
    scoring_env = collect_runtime_environment_snapshot()
    primary_env = saved_generation_environment if saved_generation_environment is not None else scoring_env
    if saved_generation_environment is not None:
        environment_source = "saved_generation_manifest_client"
    elif saved_generation_environment_history:
        environment_source = "partial_resume_without_initial_environment"
    else:
        environment_source = "scoring_process_fallback"

    payload: dict[str, JsonValue] = {
        "schema_version": 3,
        "environment_scope": (
            "generation_environment and scoring_environment capture the benchmark client hosts; "
            "remote/separate server settings are declared under declared_server_config and launch_command"
        ),
        "environment_source": environment_source,
        "repository": primary_env["repository"],
        "host": primary_env["host"],
        "gpu": primary_env["gpu"],
        "packages": primary_env["packages"],
        "dependency_inventory": primary_env["dependency_inventory"],
        "dependency_freeze_sha256": primary_env["dependency_freeze_sha256"],
        "generation_environment": saved_generation_environment,
        "scoring_environment": scoring_env,
        "artifacts": {
            "requested_model_id": model_id,
            "discovered_served_model_id": discovered_served_model,
            "declared_model_revision": model_revision,
            "dataset_id": C3_DATASET_ID,
            "dataset_revision": dataset_revision,
            "evaluation_input_sha256": evaluation_input_sha256,
            "selected_audio_sha256": selected_audio_sha256,
            "is_subset_of_saved_generation": is_subset_of_saved_generation,
            "parent_generation_selection_sha256": parent_generation_selection_sha256,
            "manual_annotations": manual_annotations_metadata,
        },
        "launch_command": launch_command,
        "declared_server_config": server_config,
    }
    if saved_generation_environment_history is not None:
        payload["generation_environment_history"] = saved_generation_environment_history
    return payload


def compute_selected_audio_sha256(dataset_root: Path, instances: list[C3InstanceRecord]) -> str:
    audio_map: dict[str, str] = {}
    for inst in instances:
        for rel in inst.audio_relpaths:
            if rel not in audio_map:
                audio_file = resolve_safe_dataset_file(dataset_root, rel, must_exist=True)
                audio_map[rel] = compute_file_sha256(audio_file)
    return hashlib.sha256(json.dumps(audio_map, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_single_instance_input_sha256(dataset_root: Path, inst: C3InstanceRecord) -> str:
    audio_shas = [
        compute_file_sha256(resolve_safe_dataset_file(dataset_root, rel, must_exist=True))
        for rel in inst.audio_relpaths
    ]
    canonical = {
        "key": inst.key,
        "language": inst.language,
        "category": inst.category,
        "instance_index": inst.instance_index,
        "audio_relpaths": list(inst.audio_relpaths),
        "audio_sha256": audio_shas,
        "user_turn_texts": list(inst.user_turn_texts),
        "reference": inst.reference,
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def compute_selected_instances_sha256(
    dataset_root: Path,
    instances: list[C3InstanceRecord],
) -> tuple[str, str, dict[str, str]]:
    """Return `(selected_instances_sha256, selected_audio_sha256, per_instance_input_sha256)`."""
    selected_audio_sha = compute_selected_audio_sha256(dataset_root, instances)
    per_instance_shas = {inst.key: compute_single_instance_input_sha256(dataset_root, inst) for inst in instances}
    combined = {
        "instance_input_sha256": per_instance_shas,
        "selected_audio_sha256": selected_audio_sha,
    }
    return (
        hashlib.sha256(json.dumps(combined, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
        selected_audio_sha,
        per_instance_shas,
    )


def compute_prediction_sha256(turns: list[str] | tuple[str, ...]) -> str:
    return hashlib.sha256(json.dumps(list(turns), ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True, kw_only=True)
class C3EvalConfig:
    dataset_root: Path
    output_dir: Path
    phase: EvaluationPhase = "all"
    language: LanguageSelection = "all"
    scope: EvaluationScope = "automatic"
    mini: bool = False
    max_instances_per_subtask: int | None = None
    categories_filter: tuple[str, ...] | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    model: str | None = None
    model_profile: ModelRequestProfile = "auto"
    model_revision: str | None = None
    launch_command: str | None = None
    audio_wire_format: AudioContentWireFormat = "audio_url"
    system_prompt: str | None = None
    modalities: tuple[str, ...] | None = ("text",)
    enable_thinking: bool | None = None
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int | None = 42
    max_concurrency: int = 4
    warmup_requests: int = 1
    request_timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS
    retain_generated_audio: bool = True
    allow_truncated_generations: bool = False
    asr_base_url: str | None = None
    asr_model: str = DEFAULT_ASR_MODEL_ID
    asr_api_key_env: str | None = None
    judge_config_path: Path | None = None
    manual_annotations_path: Path | None = None
    strict_dataset_checksums: bool = True
    trust_env: bool = False

    def __post_init__(self) -> None:
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if self.warmup_requests < 0:
            raise ValueError("warmup_requests must be >= 0")
        if not math.isfinite(self.request_timeout_seconds) or self.request_timeout_seconds <= 0.0:
            raise ValueError("request_timeout_seconds must be finite and positive")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError("temperature must be finite and >= 0.0")
        if self.max_tokens < 16:
            raise ValueError("max_tokens must be >= 16")
        if self.output_dir.expanduser().is_symlink():
            raise ValueError(f"output_dir must not be a symlink: {self.output_dir}")
        resolved_ds = self.dataset_root.expanduser().resolve()
        resolved_out = self.output_dir.expanduser().resolve()
        if resolved_out == resolved_ds or resolved_out.is_relative_to(resolved_ds):
            raise ValueError("output_dir must be outside dataset_root")
        if self.scope == "partial" and not (
            self.mini or self.max_instances_per_subtask is not None or bool(self.categories_filter)
        ):
            raise ValueError(
                "--scope partial requires at least one subset selector "
                "(--mini, --categories, or --max-instances-per-subtask)"
            )
        selected_specs = select_subtask_specs(
            language=self.language,
            scope=self.scope,
            categories_filter=self.categories_filter,
        )
        if (
            self.phase in ("all", "generate")
            and not self.retain_generated_audio
            and any(spec.requires_manual_audio_judgment for spec in selected_specs)
        ):
            raise ValueError(
                "--no-retain-audio is incompatible with the selected subtasks: "
                "the selection includes manual audio-generation tasks"
            )
        if self.phase in ("all", "generate"):
            if not self.base_url:
                raise ValueError(f"--base-url is required for phase={self.phase!r}")
            validate_http_endpoint_url(self.base_url, "base_url")
        elif self.base_url:
            validate_http_endpoint_url(self.base_url, "base_url")
        if self.asr_base_url:
            validate_http_endpoint_url(self.asr_base_url, "asr_base_url")
        if self.phase == "judge" and self.judge_config_path is None:
            raise ValueError("--judge-config is required for phase='judge'")
        if self.launch_command is not None:
            sanitize_launch_command(self.launch_command)


@dataclass(frozen=True, kw_only=True)
class GeneratePhaseResult:
    predictions_by_key: dict[str, dict[str, JsonValue]]
    failed_instances: dict[str, str] = field(default_factory=dict)


def _effective_scope_for_selection(config: C3EvalConfig) -> EvaluationScope:
    if config.mini or config.max_instances_per_subtask is not None or config.categories_filter:
        return "partial"
    return config.scope


def _is_compatible_saved_manifest(
    saved: dict[str, JsonValue],
    current: dict[str, JsonValue],
) -> bool:
    ignored = {
        "max_concurrency",
        "concurrency_history",
        "warmup_requests",
        "request_timeout_seconds",
        "code_fingerprint",
        "generation_environment",
        "generation_environment_history",
    }
    comp_saved = {k: v for k, v in saved.items() if k not in ignored}
    comp_curr = {k: v for k, v in current.items() if k not in ignored}
    return comp_saved == comp_curr


def _recompute_and_verify_manifest_generation_config_sha256(
    manifest: dict[str, JsonValue],
    *,
    source_label: str,
) -> str:
    """Validate `run.json` generation fields and recompute canonical `generation_config_sha256`."""
    raw_model = manifest.get("model")
    raw_disc = manifest.get("discovered_model")
    raw_req_prof = manifest.get("requested_model_profile")
    raw_eff_prof = manifest.get("effective_model_profile")
    raw_tpl = manifest.get("effective_chat_template_kwargs")
    raw_rev = manifest.get("model_revision")
    raw_launch = manifest.get("launch_command")
    raw_base = manifest.get("base_url")
    raw_ep_sha = manifest.get("endpoint_sha256")
    raw_wire = manifest.get("audio_wire_format")
    raw_sys = manifest.get("system_prompt")
    raw_sys_sha = manifest.get("system_prompt_sha256")
    raw_mod = manifest.get("modalities")
    raw_think = manifest.get("enable_thinking")
    raw_temp = manifest.get("temperature")
    raw_max_tok = manifest.get("max_tokens")
    raw_seed = manifest.get("seed")
    raw_retain = manifest.get("retain_generated_audio")
    raw_allow_trunc = manifest.get("allow_truncated_generations")
    raw_asr_base = manifest.get("asr_base_url")
    raw_asr_mod = manifest.get("asr_model")
    stored_gen_sha = manifest.get("generation_config_sha256")

    if (
        not isinstance(raw_model, str)
        or not raw_model.strip()
        or (raw_disc is not None and not isinstance(raw_disc, str))
        or raw_req_prof not in ("auto", "standard", "minicpm_o", "qwen3_omni")
        or raw_eff_prof not in ("standard", "minicpm_o", "qwen3_omni")
        or (raw_tpl is not None and not isinstance(raw_tpl, dict))
        or (raw_rev is not None and not isinstance(raw_rev, str))
        or (raw_launch is not None and not isinstance(raw_launch, str))
        or not isinstance(raw_base, str)
        or not raw_base.strip()
        or not isinstance(raw_ep_sha, str)
        or len(raw_ep_sha) != 64
        or raw_wire not in ("audio_url", "input_audio")
        or (raw_sys is not None and not isinstance(raw_sys, str))
        or (raw_sys_sha is not None and (not isinstance(raw_sys_sha, str) or len(raw_sys_sha) != 64))
        or (raw_mod is not None and (not isinstance(raw_mod, list) or not all(isinstance(x, str) for x in raw_mod)))
        or (raw_think is not None and type(raw_think) is not bool)
        or not isinstance(raw_temp, int | float)
        or type(raw_temp) is bool
        or type(raw_max_tok) is not int
        or raw_max_tok < 16
        or (raw_seed is not None and type(raw_seed) is not int)
        or type(raw_retain) is not bool
        or type(raw_allow_trunc) is not bool
        or (raw_asr_base is not None and not isinstance(raw_asr_base, str))
        or (raw_asr_mod is not None and not isinstance(raw_asr_mod, str))
        or not isinstance(stored_gen_sha, str)
        or len(stored_gen_sha) != 64
    ):
        raise ValueError(f"Generation manifest {source_label} has malformed or missing identity/configuration fields")

    canonical_base = sanitize_endpoint_origin(raw_base)
    if raw_base != canonical_base:
        raise ValueError(
            f"Generation manifest {source_label} has non-canonical base_url {raw_base!r} (expected {canonical_base!r})"
        )
    expected_ep_sha = hashlib.sha256(
        resolve_openai_api_url(canonical_base, "/chat/completions").encode("utf-8")
    ).hexdigest()
    if raw_ep_sha != expected_ep_sha:
        raise ValueError(
            f"Modified base_url in {source_label}: recomputed endpoint_sha256 {expected_ep_sha} != stored {raw_ep_sha}"
        )

    expected_sys_sha = hashlib.sha256(raw_sys.encode("utf-8")).hexdigest() if raw_sys else None
    if raw_sys_sha != expected_sys_sha:
        raise ValueError(f"Inconsistent system_prompt_sha256 in {source_label}")

    if raw_launch is not None and sanitize_launch_command(raw_launch) != raw_launch:
        raise ValueError(f"Unsanitized launch_command in {source_label}")
    if raw_asr_base is not None and sanitize_endpoint_origin(raw_asr_base) != raw_asr_base:
        raise ValueError(f"Non-canonical asr_base_url in {source_label}")

    assert isinstance(raw_req_prof, str) and raw_req_prof in ("auto", "standard", "minicpm_o", "qwen3_omni")
    assert isinstance(raw_eff_prof, str) and raw_eff_prof in ("standard", "minicpm_o", "qwen3_omni")
    assert isinstance(raw_wire, str) and raw_wire in ("audio_url", "input_audio")
    expected_eff_prof = resolve_effective_model_profile(raw_req_prof, raw_model)  # type: ignore[arg-type]
    if raw_eff_prof != expected_eff_prof:
        raise ValueError(f"Inconsistent effective_model_profile in {source_label}")
    expected_tpl = build_model_chat_template_kwargs(expected_eff_prof, raw_mod, enable_thinking=raw_think)
    if raw_tpl != expected_tpl:
        raise ValueError(f"Inconsistent effective_chat_template_kwargs in {source_label}")

    recomputed = compute_generation_config_sha256(
        model=raw_model,
        discovered_model=raw_disc,
        requested_model_profile=raw_req_prof,
        effective_model_profile=raw_eff_prof,
        effective_chat_template_kwargs=raw_tpl,
        model_revision=raw_rev,
        launch_command=raw_launch,
        base_url=canonical_base,
        endpoint_sha256=raw_ep_sha,
        audio_wire_format=raw_wire,
        system_prompt=raw_sys,
        system_prompt_sha256=raw_sys_sha,
        modalities=raw_mod,
        enable_thinking=raw_think,
        temperature=float(raw_temp),
        max_tokens=raw_max_tok,
        seed=raw_seed,
        retain_generated_audio=raw_retain,
        allow_truncated_generations=raw_allow_trunc,
        asr_base_url=raw_asr_base,
        asr_model=raw_asr_mod,
    )
    if recomputed != stored_gen_sha:
        raise ValueError(
            f"Inconsistent generation metadata in {source_label}: "
            f"recomputed generation_config_sha256 {recomputed} != stored {stored_gen_sha}"
        )
    return recomputed


def _load_and_verify_saved_run_manifest_for_offline_phase(
    run_manifest_path: Path,
    config: C3EvalConfig,
    *,
    dataset_root: Path,
    selected_instances: list[C3InstanceRecord],
) -> dict[str, JsonValue]:
    if not run_manifest_path.is_file():
        raise ValueError(
            f"Missing required generation manifest {run_manifest_path} for phase={config.phase!r}; "
            "run --phase generate first"
        )
    raw = read_json_file(run_manifest_path)
    if not isinstance(raw, dict) or raw.get("schema_version") != 2:
        raise ValueError(f"Malformed or unsupported generation manifest in {run_manifest_path}")

    _recompute_and_verify_manifest_generation_config_sha256(raw, source_label=str(run_manifest_path))

    for digest_field in ("selected_instances_sha256", "selected_audio_sha256", "endpoint_sha256"):
        d_val = raw.get(digest_field)
        if not isinstance(d_val, str) or len(d_val) != 64:
            raise ValueError(f"Malformed {digest_field} in {run_manifest_path}")

    saved_keys = raw.get("selected_instance_keys")
    saved_inst_shas = raw.get("instance_input_sha256")
    if (
        not isinstance(saved_keys, list)
        or not saved_keys
        or not all(isinstance(k, str) for k in saved_keys)
        or not isinstance(saved_inst_shas, dict)
    ):
        raise ValueError(f"Malformed selected_instance_keys or instance_input_sha256 in {run_manifest_path}")
    saved_key_set: set[str] = {str(k) for k in saved_keys}
    selected_key_set: set[str] = {inst.key for inst in selected_instances}
    missing_from_manifest = sorted(selected_key_set - saved_key_set)
    if missing_from_manifest:
        raise ValueError(
            f"Selected instances {missing_from_manifest[:5]} were not part of generation manifest {run_manifest_path}"
        )

    # Verify per-instance input SHA-256 (reference JSON + audio bytes) so post-generation edits are rejected!
    curr_sel_sha, _, curr_inst_shas = compute_selected_instances_sha256(dataset_root, selected_instances)
    for k, curr_digest in curr_inst_shas.items():
        saved_digest = saved_inst_shas.get(k)
        if not isinstance(saved_digest, str) or saved_digest != curr_digest:
            raise ValueError(
                f"Evaluation input (reference JSON or audio) for {k!r} changed after generation in {run_manifest_path}"
            )
    if selected_key_set == saved_key_set and raw.get("selected_instances_sha256") != curr_sel_sha:
        raise ValueError(f"Selected evaluation input digest mismatch against generation manifest {run_manifest_path}")

    # Reject any conflicting generation-identity CLI overrides on judge/score (including null saved launch_command)!
    saved_model = raw.get("model")
    if not isinstance(saved_model, str) or not saved_model:
        raise ValueError(f"Malformed model in {run_manifest_path}")
    if config.model is not None and config.model != saved_model:
        raise ValueError(f"Requested --model={config.model!r} conflicts with saved run.json model={saved_model!r}")
    saved_rev = raw.get("model_revision")
    if config.model_revision is not None and saved_rev != config.model_revision:
        raise ValueError(
            f"Requested --model-revision={config.model_revision!r} conflicts with saved run.json ({saved_rev!r})"
        )
    saved_base_url = raw.get("base_url")
    if config.base_url is not None:
        sanitized_cli_base = sanitize_endpoint_origin(config.base_url)
        if saved_base_url != sanitized_cli_base:
            raise ValueError(
                f"Requested --base-url={sanitized_cli_base!r} conflicts with saved run.json ({saved_base_url!r})"
            )
    if config.launch_command is not None:
        sanitized_cli_launch = sanitize_launch_command(config.launch_command)
        saved_launch = raw.get("launch_command")
        if sanitized_cli_launch != saved_launch:
            raise ValueError(
                f"Requested --launch-command conflicts with immutable saved run.json launch_command={saved_launch!r}"
            )

    return raw


def _load_validated_predictions(
    predictions_path: Path,
    instances_by_key: dict[str, C3InstanceRecord],
    *,
    dataset_root: Path,
    output_root: Path,
    allow_truncated_generations: bool = False,
    expected_manifest: dict[str, JsonValue] | None = None,
) -> dict[str, dict[str, JsonValue]]:
    if not predictions_path.is_file():
        return {}
    raw = read_json_file(predictions_path)
    if not isinstance(raw, dict):
        raise ValueError(f"{predictions_path} must contain a JSON object keyed by instance key")
    expected_gen_sha: str | None = None
    expected_eff_prof: str | None = None
    expected_mod_list: list[JsonValue] | None = None
    expected_think: bool | None = None
    if expected_manifest is not None:
        raw_gsha = expected_manifest.get("generation_config_sha256")
        if not isinstance(raw_gsha, str) or len(raw_gsha) != 64:
            raise ValueError(f"Missing generation_config_sha256 in manifest for {predictions_path}")
        expected_gen_sha = raw_gsha
        expected_eff_prof = str(expected_manifest["effective_model_profile"])
        raw_emod = expected_manifest.get("modalities")
        expected_mod_list = list(raw_emod) if isinstance(raw_emod, list) else None
        raw_ethink = expected_manifest.get("enable_thinking")
        expected_think = raw_ethink if type(raw_ethink) is bool else None

    validated: dict[str, dict[str, JsonValue]] = {}
    for key, entry in raw.items():
        validate_safe_task_key(key)
        if not isinstance(entry, dict) or entry.get("schema_version") != 2:
            raise ValueError(f"Prediction entry {key!r} in {predictions_path} must be a schema_version=2 JSON object")
        if entry.get("key") != key:
            raise ValueError(f"Prediction key mismatch: outer {key!r} != inner {entry.get('key')!r}")
        if expected_gen_sha is not None:
            row_gsha = entry.get("generation_config_sha256")
            if row_gsha != expected_gen_sha:
                raise ValueError(
                    f"Prediction {key!r} generation_config_sha256={row_gsha!r} conflicts with "
                    f"run.json generation_config_sha256={expected_gen_sha!r}"
                )
            assert expected_eff_prof is not None
            if entry.get("effective_model_profile") != expected_eff_prof:
                raise ValueError(f"Prediction {key!r} effective_model_profile conflicts with run.json")
            if entry.get("effective_enable_thinking") != expected_think:
                raise ValueError(f"Prediction {key!r} effective_enable_thinking conflicts with run.json")
            is_manual = bool(entry.get("requires_manual_audio_judgment", False))
            inst_expected_mod: list[JsonValue] | None = (
                ["text", "audio"] if (is_manual and expected_mod_list == ["text"]) else expected_mod_list
            )
            if entry.get("effective_modalities") != inst_expected_mod:
                raise ValueError(f"Prediction {key!r} effective_modalities conflicts with run.json")
            expected_row_tpl = build_model_chat_template_kwargs(
                expected_eff_prof,  # type: ignore[arg-type]
                inst_expected_mod,
                enable_thinking=expected_think,
            )
            if entry.get("effective_chat_template_kwargs") != expected_row_tpl:
                raise ValueError(f"Prediction {key!r} effective_chat_template_kwargs conflicts with run.json")
        turns = entry.get("assistant_turns")
        if not isinstance(turns, list) or not turns or not all(isinstance(t, str) and t.strip() for t in turns):
            raise ValueError(f"Prediction entry {key!r} has invalid assistant_turns")
        if entry.get("final_answer") != turns[-1]:
            raise ValueError(f"Prediction entry {key!r} has inconsistent final_answer vs assistant_turns[-1]")
        finish_reasons = entry.get("finish_reasons")
        if not isinstance(finish_reasons, list) or len(finish_reasons) != len(turns):
            raise ValueError(f"Prediction entry {key!r} has missing or mismatched finish_reasons")
        derived_truncated: list[int] = []
        for turn_i, fr in enumerate(finish_reasons):
            if fr == "length":
                if not allow_truncated_generations:
                    raise ValueError(f"Prediction {key!r} turn {turn_i} was truncated (finish_reason='length')")
                derived_truncated.append(turn_i)
            elif fr not in (None, "stop", "eos"):
                raise ValueError(f"Prediction {key!r} turn {turn_i} has invalid finish_reason={fr!r}")
        stored_truncated = entry.get("truncated_turns")
        if not isinstance(stored_truncated, list) or stored_truncated != derived_truncated:
            raise ValueError(
                f"Prediction {key!r} has missing or inconsistent truncated_turns={stored_truncated!r} "
                f"vs finish_reasons={finish_reasons!r}"
            )

        if key in instances_by_key:
            inst = instances_by_key[key]
            if (
                entry.get("language") != inst.language
                or entry.get("category") != inst.category
                or entry.get("data_id") != inst.data_id
                or entry.get("instance_index") != inst.instance_index
            ):
                raise ValueError(f"Prediction metadata mismatch for {key!r}")
            expected_audio_rels = [str(r) for r in inst.audio_relpaths]
            if entry.get("audio_relpaths") != expected_audio_rels:
                raise ValueError(f"Prediction audio_relpaths mismatch for {key!r}")
            if len(turns) != len(inst.audio_relpaths):
                raise ValueError(f"Prediction {key!r} turn count {len(turns)} != expected {len(inst.audio_relpaths)}")
            recorded_shas = entry.get("input_audio_sha256")
            if (
                not isinstance(recorded_shas, list)
                or len(recorded_shas) != len(inst.audio_relpaths)
                or not all(isinstance(s, str) and len(s) == 64 for s in recorded_shas)
            ):
                raise ValueError(f"Prediction {key!r} missing required input_audio_sha256 list")
            expected_shas = [
                compute_file_sha256(resolve_safe_dataset_file(dataset_root, rel, must_exist=True))
                for rel in inst.audio_relpaths
            ]
            if recorded_shas != expected_shas:
                raise ValueError(f"Source audio SHA-256 mismatch for saved prediction {key!r}")

            retained_rels = entry.get("retained_audio_relpaths")
            retained_shas = entry.get("retained_audio_sha256")
            if inst.requires_manual_audio_judgment and (not isinstance(retained_rels, list) or not retained_rels):
                raise ValueError(f"Manual speech-generation prediction {key!r} lacks retained generated audio")
            if retained_rels is not None or retained_shas is not None:
                if (
                    not isinstance(retained_rels, list)
                    or not isinstance(retained_shas, list)
                    or len(retained_rels) != len(retained_shas)
                ):
                    raise ValueError(f"Malformed retained audio metadata on {key!r}")
                for r_rel, r_sha in zip(retained_rels, retained_shas, strict=True):
                    if not isinstance(r_rel, str) or not isinstance(r_sha, str) or len(r_sha) != 64:
                        raise ValueError(f"Invalid retained audio entry on {key!r}")
                    wav_file = resolve_safe_output_path(output_root, r_rel)
                    if not wav_file.is_file() or compute_file_sha256(wav_file) != r_sha:
                        raise ValueError(f"Retained generated audio missing or modified for {key!r}: {r_rel}")

        validated[key] = entry
    return validated


def _load_failure_ledger(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    raw = read_json_file(path)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"Invalid failure entry in {path}")
        out[k] = v
    return out


async def run_c3_generate_phase(
    config: C3EvalConfig,
    instances: list[C3InstanceRecord],
    *,
    dataset_root: Path,
    output_dir: Path,
    transport: httpx.AsyncBaseTransport | None = None,
) -> GeneratePhaseResult:
    assert config.base_url is not None
    run_manifest_path = resolve_safe_output_path(output_dir, "run.json")
    predictions_path = resolve_safe_output_path(output_dir, "predictions.json")
    failures_path = resolve_safe_output_path(output_dir, "failures.json")

    headers = resolve_bearer_headers(config.api_key_env)
    chat_url = resolve_openai_api_url(config.base_url, "/chat/completions")

    timeout = httpx.Timeout(config.request_timeout_seconds)
    async with httpx.AsyncClient(
        timeout=timeout,
        trust_env=config.trust_env,
        transport=transport,
    ) as http_client:
        discovered_model = await discover_served_model_id(
            http_client,
            config.base_url,
            headers=headers,
        )
        effective_model = config.model if (config.model and config.model.strip()) else (discovered_model or "default")
        effective_profile = resolve_effective_model_profile(config.model_profile, effective_model)
        modalities_json: list[JsonValue] | None = (
            [str(m) for m in config.modalities] if config.modalities is not None else None
        )
        effective_tpl_kwargs = build_model_chat_template_kwargs(
            effective_profile,
            modalities_json,
            enable_thinking=config.enable_thinking,
        )
        categories_json: list[JsonValue] | None = (
            [str(c) for c in config.categories_filter] if config.categories_filter is not None else None
        )
        selected_inst_sha, selected_audio_sha, per_inst_shas = await asyncio.to_thread(
            compute_selected_instances_sha256,
            dataset_root,
            instances,
        )
        selected_keys_json: list[JsonValue] = [inst.key for inst in instances]
        per_inst_shas_json: dict[str, JsonValue] = dict(per_inst_shas)
        sanitized_launch = sanitize_launch_command(config.launch_command)
        sanitized_base_url = sanitize_endpoint_origin(config.base_url)
        endpoint_sha = hashlib.sha256(chat_url.encode("utf-8")).hexdigest()
        sys_prompt_sha = (
            hashlib.sha256(config.system_prompt.encode("utf-8")).hexdigest() if config.system_prompt else None
        )
        sanitized_asr_base = sanitize_endpoint_origin(config.asr_base_url) if config.asr_base_url else None
        effective_asr_model = config.asr_model if config.asr_base_url else None
        gen_cfg_sha = compute_generation_config_sha256(
            model=effective_model,
            discovered_model=discovered_model,
            requested_model_profile=config.model_profile,
            effective_model_profile=effective_profile,
            effective_chat_template_kwargs=effective_tpl_kwargs,
            model_revision=config.model_revision,
            launch_command=sanitized_launch,
            base_url=sanitized_base_url,
            endpoint_sha256=endpoint_sha,
            audio_wire_format=config.audio_wire_format,
            system_prompt=config.system_prompt,
            system_prompt_sha256=sys_prompt_sha,
            modalities=modalities_json,
            enable_thinking=config.enable_thinking,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            seed=config.seed,
            retain_generated_audio=config.retain_generated_audio,
            allow_truncated_generations=config.allow_truncated_generations,
            asr_base_url=sanitized_asr_base,
            asr_model=effective_asr_model,
        )
        manifest_template: dict[str, JsonValue] = {
            "schema_version": 2,
            "model": effective_model,
            "discovered_model": discovered_model,
            "requested_model_profile": config.model_profile,
            "effective_model_profile": effective_profile,
            "effective_chat_template_kwargs": effective_tpl_kwargs,
            "model_revision": config.model_revision,
            "launch_command": sanitized_launch,
            "base_url": sanitized_base_url,
            "endpoint_sha256": endpoint_sha,
            "generation_config_sha256": gen_cfg_sha,
            "language": config.language,
            "scope": _effective_scope_for_selection(config),
            "requested_scope": config.scope,
            "mini": config.mini,
            "max_instances_per_subtask": config.max_instances_per_subtask,
            "categories_filter": categories_json,
            "audio_wire_format": config.audio_wire_format,
            "system_prompt": config.system_prompt,
            "system_prompt_sha256": sys_prompt_sha,
            "modalities": modalities_json,
            "enable_thinking": config.enable_thinking,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "seed": config.seed,
            "retain_generated_audio": config.retain_generated_audio,
            "allow_truncated_generations": config.allow_truncated_generations,
            "max_concurrency": config.max_concurrency,
            "warmup_requests": config.warmup_requests,
            "request_timeout_seconds": config.request_timeout_seconds,
            "asr_base_url": sanitized_asr_base,
            "asr_model": effective_asr_model,
            "code_fingerprint": compute_c3_code_fingerprint(),
            "selected_instance_keys": selected_keys_json,
            "instance_input_sha256": per_inst_shas_json,
            "selected_instances_sha256": selected_inst_sha,
            "selected_audio_sha256": selected_audio_sha,
        }

        if predictions_path.is_file() and not run_manifest_path.is_file():
            raise ValueError(f"Existing {predictions_path} lacks {run_manifest_path}; choose a new --output-dir")

        existing_manifest: dict[str, JsonValue] | None = None
        prior_env_history: list[JsonValue] = []
        saved_initial_env: dict[str, JsonValue] | None = None
        if run_manifest_path.is_file():
            loaded = await asyncio.to_thread(read_json_file, run_manifest_path)
            if not isinstance(loaded, dict):
                raise ValueError(f"Malformed generation manifest in {run_manifest_path}")
            _recompute_and_verify_manifest_generation_config_sha256(loaded, source_label=str(run_manifest_path))
            if not _is_compatible_saved_manifest(loaded, manifest_template):
                raise ValueError(f"Run configuration in {run_manifest_path} changed; choose a new --output-dir")
            existing_manifest = loaded
            if isinstance(existing_manifest.get("code_fingerprint"), str):
                manifest_template["code_fingerprint"] = existing_manifest["code_fingerprint"]
            saved_initial_env = validate_saved_environment_snapshot(
                existing_manifest.get("generation_environment"),
                manifest_label=str(run_manifest_path),
            )
            raw_hist = existing_manifest.get("generation_environment_history")
            if raw_hist is not None:
                if not isinstance(raw_hist, list):
                    raise ValueError(f"Malformed generation_environment_history in {run_manifest_path}")
                for item in raw_hist:
                    val_item = validate_saved_environment_snapshot(item, manifest_label=str(run_manifest_path))
                    if val_item is not None and val_item not in prior_env_history:
                        prior_env_history.append(val_item)
            if saved_initial_env is not None and saved_initial_env not in prior_env_history:
                prior_env_history.insert(0, saved_initial_env)

        instances_by_key = {inst.key: inst for inst in instances}
        saved_predictions = await asyncio.to_thread(
            _load_validated_predictions,
            predictions_path,
            instances_by_key,
            dataset_root=dataset_root,
            output_root=output_dir,
            allow_truncated_generations=config.allow_truncated_generations,
            expected_manifest=manifest_template,
        )
        pending = [inst for inst in instances if inst.key not in saved_predictions]

        if not pending:
            if existing_manifest is None:
                cur_env = await asyncio.to_thread(collect_runtime_environment_snapshot)
                manifest_template["concurrency_history"] = [config.max_concurrency]
                manifest_template["generation_environment"] = cur_env if not saved_predictions else None
                if saved_predictions:
                    manifest_template["generation_environment_history"] = [cur_env]
                await asyncio.to_thread(write_json_safe, output_dir, "run.json", manifest_template)
            if failures_path.is_file():
                await asyncio.to_thread(failures_path.unlink)
            return GeneratePhaseResult(
                predictions_by_key={inst.key: saved_predictions[inst.key] for inst in instances},
                failed_instances={},
            )

        cur_env = await asyncio.to_thread(collect_runtime_environment_snapshot)
        if saved_initial_env is not None:
            primary_gen_env: dict[str, JsonValue] | None = saved_initial_env
        elif not saved_predictions:
            primary_gen_env = cur_env
        else:
            primary_gen_env = None
        if cur_env not in prior_env_history:
            prior_env_history.append(cur_env)
        manifest_template["generation_environment"] = primary_gen_env
        if len(prior_env_history) > 1 or primary_gen_env is None:
            manifest_template["generation_environment_history"] = prior_env_history

        conc_hist: list[int] = []
        if existing_manifest is not None:
            raw_ch = existing_manifest.get("concurrency_history")
            if isinstance(raw_ch, list):
                for c in raw_ch:
                    if type(c) is int and c >= 1 and c not in conc_hist:
                        conc_hist.append(c)
        if config.max_concurrency not in conc_hist:
            conc_hist.append(config.max_concurrency)
        manifest_template["concurrency_history"] = [int(c) for c in conc_hist]
        await asyncio.to_thread(write_json_safe, output_dir, "run.json", manifest_template)

        # Excluded warmup requests (failed warmup aborts before measurement per BENCH-INV-002!)
        if config.warmup_requests > 0 and not saved_predictions:
            warmup_inst = next((x for x in pending if not x.requires_manual_audio_judgment), pending[0])
            for _ in range(config.warmup_requests):
                _ = await run_c3_instance_generation(
                    warmup_inst,
                    dataset_root=dataset_root,
                    output_root=output_dir,
                    http_client=http_client,
                    chat_completions_url=chat_url,
                    headers=headers,
                    served_model=effective_model,
                    model_profile=config.model_profile,
                    wire_format=config.audio_wire_format,
                    system_prompt=config.system_prompt,
                    modalities=config.modalities,
                    enable_thinking=config.enable_thinking,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    seed=config.seed,
                    retain_generated_audio=config.retain_generated_audio,
                    persist_artifacts=False,
                    allow_truncated_generations=config.allow_truncated_generations,
                    generation_config_sha256=gen_cfg_sha,
                    asr_base_url=config.asr_base_url,
                    asr_model=config.asr_model,
                    asr_api_key_env=config.asr_api_key_env,
                )

        failed_ledger = await asyncio.to_thread(_load_failure_ledger, failures_path)
        for k in list(failed_ledger):
            if k in saved_predictions or k not in instances_by_key:
                failed_ledger.pop(k, None)

        semaphore = asyncio.Semaphore(config.max_concurrency)
        checkpoint_lock = asyncio.Lock()

        async def _process_one(inst: C3InstanceRecord) -> None:
            async with semaphore:
                try:
                    pred = await run_c3_instance_generation(
                        inst,
                        dataset_root=dataset_root,
                        output_root=output_dir,
                        http_client=http_client,
                        chat_completions_url=chat_url,
                        headers=headers,
                        served_model=effective_model,
                        model_profile=config.model_profile,
                        wire_format=config.audio_wire_format,
                        system_prompt=config.system_prompt,
                        modalities=config.modalities,
                        enable_thinking=config.enable_thinking,
                        temperature=config.temperature,
                        max_tokens=config.max_tokens,
                        seed=config.seed,
                        retain_generated_audio=config.retain_generated_audio,
                        allow_truncated_generations=config.allow_truncated_generations,
                        generation_config_sha256=gen_cfg_sha,
                        asr_base_url=config.asr_base_url,
                        asr_model=config.asr_model,
                        asr_api_key_env=config.asr_api_key_env,
                    )
                except Exception as exc:
                    async with checkpoint_lock:
                        failed_ledger[inst.key] = f"{type(exc).__name__}: {exc}"
                        snap_fail: dict[str, JsonValue] = dict(failed_ledger)
                        await asyncio.to_thread(write_json_safe, output_dir, "failures.json", snap_fail)
                    logger.warning("C3 generation failed on %s: %s", inst.key, exc)
                    return

                async with checkpoint_lock:
                    saved_predictions[inst.key] = pred
                    failed_ledger.pop(inst.key, None)
                    snap_preds: dict[str, JsonValue] = dict(saved_predictions)
                    await asyncio.to_thread(write_json_safe, output_dir, "predictions.json", snap_preds)
                    if failed_ledger:
                        snap_fail2: dict[str, JsonValue] = dict(failed_ledger)
                        await asyncio.to_thread(write_json_safe, output_dir, "failures.json", snap_fail2)
                    elif failures_path.is_file():
                        await asyncio.to_thread(failures_path.unlink)

        await asyncio.gather(*(_process_one(inst) for inst in pending))
        selected_preds = {inst.key: saved_predictions[inst.key] for inst in instances if inst.key in saved_predictions}
        selected_fails = {k: v for k, v in failed_ledger.items() if k in instances_by_key and k not in selected_preds}
        return GeneratePhaseResult(predictions_by_key=selected_preds, failed_instances=selected_fails)


def _verify_judge_metadata_fingerprint(
    *,
    jname: JsonValue,
    jmodel: JsonValue,
    jrev: JsonValue,
    jthink: JsonValue,
    jprof: JsonValue,
    jtpl: JsonValue,
    jdec: JsonValue,
    jep: JsonValue,
    stored_sha: JsonValue,
    source_label: str,
    context_id: str,
) -> str:
    if (
        not isinstance(jname, str)
        or not jname.strip()
        or not isinstance(jmodel, str)
        or not jmodel.strip()
        or (jrev is not None and not isinstance(jrev, str))
        or (jthink is not None and type(jthink) is not bool)
        or jprof not in ("standard", "qwen3")
        or (jtpl is not None and not isinstance(jtpl, dict))
        or not isinstance(jdec, dict)
        or not isinstance(jep, str)
        or len(jep) != 64
        or not isinstance(stored_sha, str)
        or len(stored_sha) != 64
    ):
        raise ValueError(f"Judge metadata ({context_id}) in {source_label} has malformed or missing fields")

    if set(jdec.keys()) != {"temperature", "max_tokens", "seed"}:
        raise ValueError(f"Judge metadata ({context_id}) in {source_label} has malformed decoding keys")
    raw_temp = jdec.get("temperature")
    raw_max_tok = jdec.get("max_tokens")
    raw_seed = jdec.get("seed")
    if (
        not isinstance(raw_temp, int | float)
        or type(raw_temp) is bool
        or type(raw_max_tok) is not int
        or raw_max_tok < 16
        or (raw_seed is not None and type(raw_seed) is not int)
    ):
        raise ValueError(f"Judge metadata ({context_id}) in {source_label} has invalid decoding values")

    expected_tpl: dict[str, JsonValue] | None = (
        {"enable_thinking": jthink} if (jprof == "qwen3" and jthink is not None) else None
    )
    if jtpl != expected_tpl:
        raise ValueError(f"Judge metadata ({context_id}) in {source_label} has inconsistent chat_template_kwargs")

    recomputed = compute_judge_config_sha256(
        name=jname,
        model=jmodel,
        model_revision=jrev,
        endpoint_sha256=jep,
        effective_profile=str(jprof),
        enable_thinking=jthink,
        chat_template_kwargs=jtpl,
        temperature=float(raw_temp),
        max_tokens=raw_max_tok,
        seed=raw_seed,
    )
    if recomputed != stored_sha:
        raise ValueError(
            f"Tampered judge metadata for ({context_id}) in {source_label}: "
            f"recomputed config_sha256 {recomputed} != stored {stored_sha}"
        )
    return recomputed


def _recompute_and_verify_row_judge_config_sha256(
    row: dict[str, JsonValue],
    *,
    source_label: str,
) -> str:
    """Recompute canonical `judge_config_sha256` from a judgment row's metadata fields."""
    if row.get("schema_version") != 2:
        raise ValueError(f"Judgment row in {source_label} must have schema_version=2")
    return _verify_judge_metadata_fingerprint(
        jname=row.get("judge_name"),
        jmodel=row.get("judge_model"),
        jrev=row.get("judge_model_revision"),
        jthink=row.get("judge_enable_thinking"),
        jprof=row.get("judge_effective_profile"),
        jtpl=row.get("judge_chat_template_kwargs"),
        jdec=row.get("judge_decoding"),
        jep=row.get("judge_endpoint_sha256"),
        stored_sha=row.get("judge_config_sha256"),
        source_label=source_label,
        context_id=f"{row.get('key')!r}, {row.get('judge_name')!r}",
    )


def _recompute_and_verify_manifest_judge_entry(
    entry: dict[str, JsonValue],
    *,
    source_label: str,
) -> str:
    """Recompute canonical `endpoint_sha256` and `config_sha256` from a `judge_manifest.json` judge entry."""
    raw_base = entry.get("base_url")
    if not isinstance(raw_base, str) or not raw_base.strip():
        raise ValueError(f"Judge manifest entry in {source_label} missing valid base_url")
    canonical_base = sanitize_endpoint_origin(raw_base)
    if raw_base != canonical_base:
        raise ValueError(
            f"Judge manifest entry ({entry.get('name')!r}) in {source_label} has non-canonical base_url "
            f"{raw_base!r} (expected {canonical_base!r})"
        )
    expected_ep_sha = hashlib.sha256(
        resolve_openai_api_url(canonical_base, "/chat/completions").encode("utf-8")
    ).hexdigest()
    stored_ep_sha = entry.get("endpoint_sha256")
    if stored_ep_sha != expected_ep_sha:
        raise ValueError(
            f"Tampered judge manifest base_url for ({entry.get('name')!r}) in {source_label}: "
            f"recomputed endpoint_sha256 {expected_ep_sha} != stored {stored_ep_sha}"
        )
    raw_mc = entry.get("max_concurrency")
    if type(raw_mc) is not int or raw_mc < 1:
        raise ValueError(f"Judge manifest entry in {source_label} has invalid max_concurrency")
    return _verify_judge_metadata_fingerprint(
        jname=entry.get("name"),
        jmodel=entry.get("model"),
        jrev=entry.get("model_revision"),
        jthink=entry.get("enable_thinking"),
        jprof=entry.get("effective_profile"),
        jtpl=entry.get("chat_template_kwargs"),
        jdec=entry.get("decoding"),
        jep=stored_ep_sha,
        stored_sha=entry.get("config_sha256"),
        source_label=source_label,
        context_id=f"manifest::{entry.get('name')!r}",
    )


def _read_validated_judge_manifest_sync(
    output_dir: Path,
) -> tuple[dict[str, dict[str, JsonValue]], list[str]]:
    manifest_path = resolve_safe_output_path(output_dir, "judge_manifest.json")
    existing_judges: dict[str, dict[str, JsonValue]] = {}
    ordered_names: list[str] = []
    if manifest_path.is_file():
        raw = read_json_file(manifest_path)
        if not isinstance(raw, dict) or raw.get("schema_version") != 1:
            raise ValueError(f"Malformed judge_manifest.json in {output_dir}")
        raw_judges = raw.get("judges")
        if not isinstance(raw_judges, list):
            raise ValueError(f"Malformed judge_manifest.json in {output_dir}")
        for entry in raw_judges:
            if not isinstance(entry, dict):
                raise ValueError(f"Malformed judge entry in {manifest_path}")
            _recompute_and_verify_manifest_judge_entry(entry, source_label=str(manifest_path))
            jname = str(entry["name"])
            if jname in existing_judges:
                raise ValueError(f"Duplicate judge {jname!r} in {manifest_path}")
            existing_judges[jname] = entry
            ordered_names.append(jname)
    return existing_judges, ordered_names


def _load_or_update_judge_manifest_sync(
    output_dir: Path,
    judge_configs: tuple[C3JudgeEndpointConfig, ...],
) -> tuple[tuple[str, ...], list[JsonValue]]:
    """Persist and validate the authoritative judge roster in `judge_manifest.json` before issuing requests."""
    manifest_path = resolve_safe_output_path(output_dir, "judge_manifest.json")
    existing_judges, ordered_names = _read_validated_judge_manifest_sync(output_dir)

    if judge_configs:
        for cfg in judge_configs:
            pub = cfg.to_public_metadata()
            if cfg.name in existing_judges:
                if existing_judges[cfg.name].get("config_sha256") != cfg.config_sha256:
                    raise ValueError(
                        f"Judge {cfg.name!r} configuration conflicts with saved {manifest_path} "
                        "(model, revision, endpoint, thinking, or decoding changed)"
                    )
            else:
                existing_judges[cfg.name] = pub
                ordered_names.append(cfg.name)

        judges_list_json: list[JsonValue] = [existing_judges[n] for n in ordered_names]
        write_json_safe(
            output_dir,
            "judge_manifest.json",
            {"schema_version": 1, "judges": judges_list_json},
        )
        active_names = tuple(cfg.name for cfg in judge_configs)
        active_meta: list[JsonValue] = [existing_judges[cfg.name] for cfg in judge_configs]
        return active_names, active_meta

    return tuple(ordered_names), [existing_judges[n] for n in ordered_names]


def _load_validated_verdict_rows(
    judgments_path: Path,
    instances_by_key: dict[str, C3InstanceRecord],
    predictions_by_key: dict[str, dict[str, JsonValue]],
    *,
    expected_judge_configs: tuple[C3JudgeEndpointConfig, ...] = (),
    manifest_judge_shas: dict[str, str] | None = None,
) -> list[dict[str, JsonValue]]:
    if not judgments_path.is_file():
        return []
    raw = read_json_file(judgments_path)
    if not isinstance(raw, list):
        raise ValueError(f"{judgments_path} must contain a JSON array")
    cfg_by_name = {j.name: j for j in expected_judge_configs}
    validated_rows: list[dict[str, JsonValue]] = []
    seen_pairs: set[tuple[str, str]] = set()
    observed_cfg_sha_by_judge: dict[str, str] = {}

    for idx, row in enumerate(raw):
        if not isinstance(row, dict):
            raise ValueError(f"Judgment row #{idx} in {judgments_path} must be a JSON object")
        key = row.get("key")
        judge_name = row.get("judge_name")
        if not isinstance(key, str) or not isinstance(judge_name, str) or not judge_name.strip():
            raise ValueError(f"Judgment row #{idx} missing key or judge_name")
        validate_safe_task_key(key)
        pair = (key, judge_name)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate judgment entry for ({key!r}, {judge_name!r}) in {judgments_path}")
        seen_pairs.add(pair)

        # Global judge config & termination verification BEFORE instance-selection filtering:
        fr = row.get("finish_reason")
        if fr == "length":
            raise ValueError(
                f"Cached judgment ({key!r}, {judge_name!r}) hit max_tokens truncation (finish_reason='length')"
            )
        if fr not in ("stop", "eos"):
            raise ValueError(f"Cached judgment ({key!r}, {judge_name!r}) has invalid finish_reason={fr!r}")

        row_cfg_sha = _recompute_and_verify_row_judge_config_sha256(row, source_label=str(judgments_path))
        if judge_name in observed_cfg_sha_by_judge and observed_cfg_sha_by_judge[judge_name] != row_cfg_sha:
            raise ValueError(f"Mixed judge configurations under the same judge_name={judge_name!r} in {judgments_path}")
        observed_cfg_sha_by_judge[judge_name] = row_cfg_sha

        if judge_name in cfg_by_name and row_cfg_sha != cfg_by_name[judge_name].config_sha256:
            raise ValueError(
                f"Cached judgment ({key!r}, {judge_name!r}) judge_config_sha256 conflicts with supplied --judge-config "
                "(model, revision, endpoint, thinking, or decoding changed)"
            )
        if manifest_judge_shas is not None and judge_name in manifest_judge_shas:
            if row_cfg_sha != manifest_judge_shas[judge_name]:
                raise ValueError(f"Cached judgment ({key!r}, {judge_name!r}) conflicts with saved judge_manifest.json")

        if key not in instances_by_key:
            validated_rows.append(row)
            continue

        inst = instances_by_key[key]
        if inst.requires_manual_audio_judgment:
            raise ValueError(f"Manual audio-generation task {key!r} must not appear in automatic LLM {judgments_path}")
        if key not in predictions_by_key:
            raise ValueError(f"Judgment {key!r} has no matching prediction in predictions.json")

        pred_turns_raw = predictions_by_key[key].get("assistant_turns")
        assert isinstance(pred_turns_raw, list)
        pred_turns = tuple(str(t) for t in pred_turns_raw)
        expected_pred_sha = compute_prediction_sha256(pred_turns)
        if row.get("prediction_sha256") != expected_pred_sha:
            raise ValueError(f"Stale judgment for {key!r}: prediction_sha256 does not match predictions.json")
        _, expected_prompt_sha = build_c3_judge_messages(inst, pred_turns)
        if row.get("prompt_sha256") != expected_prompt_sha:
            raise ValueError(f"Prompt SHA-256 mismatch for judgment ({key!r}, {judge_name!r})")

        raw_verdict = row.get("raw_verdict")
        if not isinstance(raw_verdict, str):
            raise ValueError(f"Missing raw_verdict string for ({key!r}, {judge_name!r})")
        parsed_bool = parse_c3_judge_verdict(raw_verdict, inst.language)
        if type(row.get("correct")) is not bool or row.get("correct") != parsed_bool:
            raise ValueError(f"Inconsistent boolean 'correct' vs raw_verdict for ({key!r}, {judge_name!r})")
        validated_rows.append(row)
    return validated_rows


def _load_validated_manual_annotations(
    manual_path: Path,
    instances_by_key: dict[str, C3InstanceRecord],
    predictions_by_key: dict[str, dict[str, JsonValue]],
) -> tuple[dict[str, bool], dict[str, JsonValue]]:
    """Load and bind human audio annotations strictly to `requires_manual_audio_judgment` instances & audio SHA-256."""
    if manual_path.expanduser().is_symlink():
        raise ValueError(f"Manual annotations path must not be a symlink: {manual_path}")
    resolved_manual = manual_path.expanduser().resolve()
    file_sha256 = compute_file_sha256(resolved_manual)
    raw = read_json_file(resolved_manual)
    if not isinstance(raw, dict):
        raise ValueError(f"Manual annotations file {resolved_manual} must be a JSON object")

    annotator_id = raw.get("annotator") if isinstance(raw.get("annotator"), str) else "unspecified"
    entries_obj = raw.get("annotations") if isinstance(raw.get("annotations"), dict) else raw
    assert isinstance(entries_obj, dict)

    out: dict[str, bool] = {}
    for key, entry in entries_obj.items():
        if key in ("annotator", "schema_version", "notes") and not isinstance(entry, dict):
            continue
        if key not in instances_by_key:
            raise ValueError(f"Manual annotation key {key!r} is not in the selected evaluation scope")
        inst = instances_by_key[key]
        if not inst.requires_manual_audio_judgment:
            raise ValueError(
                f"Manual annotation key {key!r} targets an automatic LLM-judged task; "
                "--manual-annotations is restricted strictly to phonological speech-generation tasks"
            )
        if key not in predictions_by_key:
            raise ValueError(f"Manual annotation {key!r} has no generated prediction in predictions.json")

        pred_entry = predictions_by_key[key]
        retained_shas = pred_entry.get("retained_audio_sha256")
        if not isinstance(retained_shas, list) or not retained_shas or not isinstance(retained_shas[0], str):
            raise ValueError(f"Prediction {key!r} has no verified retained_audio_sha256 for manual annotation")

        if not isinstance(entry, dict):
            raise ValueError(
                f"Manual annotation entry {key!r} must be an object "
                "{'audio_sha256': '<64-hex>', 'verdict': bool | str}"
            )
        declared_audio_sha = entry.get("audio_sha256")
        if declared_audio_sha != retained_shas[0]:
            raise ValueError(
                f"Manual annotation audio_sha256 mismatch for {key!r}: "
                f"expected {retained_shas[0]!r}, got {declared_audio_sha!r}"
            )
        raw_verdict = entry.get("verdict")
        if type(raw_verdict) is bool:
            out[key] = raw_verdict
        elif isinstance(raw_verdict, str):
            out[key] = parse_c3_judge_verdict(raw_verdict, inst.language)
        else:
            raise ValueError(f"Manual annotation 'verdict' for {key!r} must be bool or C3 verdict string")

    meta: dict[str, JsonValue] = {
        "file_sha256": file_sha256,
        "annotator": annotator_id,
        "validated_count": len(out),
    }
    return out, meta


def _extract_authoritative_judges_metadata_from_rows(
    verdict_rows: list[dict[str, JsonValue]],
    judge_names: tuple[str, ...],
) -> list[JsonValue]:
    by_name: dict[str, dict[str, JsonValue]] = {}
    for row in verdict_rows:
        jname = str(row.get("judge_name", ""))
        if jname and jname in judge_names and jname not in by_name:
            by_name[jname] = {
                "name": jname,
                "model": row.get("judge_model"),
                "model_revision": row.get("judge_model_revision"),
                "enable_thinking": row.get("judge_enable_thinking"),
                "effective_profile": row.get("judge_effective_profile"),
                "chat_template_kwargs": row.get("judge_chat_template_kwargs"),
                "decoding": row.get("judge_decoding"),
                "endpoint_sha256": row.get("judge_endpoint_sha256"),
                "config_sha256": row.get("judge_config_sha256"),
            }
    return [by_name[jn] for jn in judge_names if jn in by_name]


async def run_c3_judge_phase(
    config: C3EvalConfig,
    instances: list[C3InstanceRecord],
    predictions_by_key: dict[str, dict[str, JsonValue]],
    judge_configs: tuple[C3JudgeEndpointConfig, ...],
    *,
    output_dir: Path,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[dict[str, JsonValue]], dict[str, str]]:
    judgments_path = resolve_safe_output_path(output_dir, "judgments.json")
    judge_failures_path = resolve_safe_output_path(output_dir, "judge_failures.json")
    instances_by_key = {inst.key: inst for inst in instances}

    # Validate existing judge_manifest.json & judgments.json globally FIRST (read-only),
    # then persist updated judge_manifest.json BEFORE issuing any HTTP requests!
    existing_manifest_map, _ = await asyncio.to_thread(_read_validated_judge_manifest_sync, output_dir)
    existing_manifest_shas = {
        jn: str(meta["config_sha256"])
        for jn, meta in existing_manifest_map.items()
        if isinstance(meta.get("config_sha256"), str)
    }
    existing_rows = await asyncio.to_thread(
        _load_validated_verdict_rows,
        judgments_path,
        instances_by_key,
        predictions_by_key,
        expected_judge_configs=judge_configs,
        manifest_judge_shas=existing_manifest_shas if existing_manifest_shas else None,
    )
    await asyncio.to_thread(_load_or_update_judge_manifest_sync, output_dir, judge_configs)
    indexed_rows: dict[tuple[str, str], dict[str, JsonValue]] = {
        (str(r["key"]), str(r["judge_name"])): r for r in existing_rows
    }
    judge_failures = await asyncio.to_thread(_load_failure_ledger, judge_failures_path)

    checkpoint_lock = asyncio.Lock()
    timeout = httpx.Timeout(config.request_timeout_seconds)
    async with httpx.AsyncClient(
        timeout=timeout,
        trust_env=config.trust_env,
        transport=transport,
    ) as http_client:
        for jcfg in judge_configs:
            sem = asyncio.Semaphore(jcfg.max_concurrency)
            pending_insts = [
                inst
                for inst in instances
                if (not inst.requires_manual_audio_judgment)
                and (inst.key in predictions_by_key)
                and ((inst.key, jcfg.name) not in indexed_rows)
            ]

            async def _judge_one(inst: C3InstanceRecord, cfg: C3JudgeEndpointConfig = jcfg) -> None:
                fail_id = f"{cfg.name}::{inst.key}"
                pred_turns_raw = predictions_by_key[inst.key]["assistant_turns"]
                assert isinstance(pred_turns_raw, list)
                pred_turns = tuple(str(t) for t in pred_turns_raw)
                pred_sha = compute_prediction_sha256(pred_turns)
                async with sem:
                    try:
                        verdict_row = await judge_single_c3_instance(
                            inst,
                            pred_turns,
                            prediction_sha256=pred_sha,
                            judge_cfg=cfg,
                            http_client=http_client,
                        )
                    except Exception as exc:
                        async with checkpoint_lock:
                            judge_failures[fail_id] = f"{type(exc).__name__}: {exc}"
                            snap_f: dict[str, JsonValue] = dict(judge_failures)
                            await asyncio.to_thread(write_json_safe, output_dir, "judge_failures.json", snap_f)
                        logger.warning("C3 judge %s failed on %s: %s", cfg.name, inst.key, exc)
                        return

                    async with checkpoint_lock:
                        indexed_rows[(inst.key, cfg.name)] = verdict_row
                        judge_failures.pop(fail_id, None)
                        ordered_rows: list[JsonValue] = [indexed_rows[pair] for pair in sorted(indexed_rows)]
                        await asyncio.to_thread(write_json_safe, output_dir, "judgments.json", ordered_rows)
                        if judge_failures:
                            snap_f2: dict[str, JsonValue] = dict(judge_failures)
                            await asyncio.to_thread(write_json_safe, output_dir, "judge_failures.json", snap_f2)
                        elif judge_failures_path.is_file():
                            await asyncio.to_thread(judge_failures_path.unlink)

            if pending_insts:
                await asyncio.gather(*(_judge_one(inst) for inst in pending_insts))

    selected_rows = [indexed_rows[pair] for pair in sorted(indexed_rows) if pair[0] in instances_by_key]
    active_judge_names = {jcfg.name for jcfg in judge_configs}
    selected_judge_failures = {
        fid: reason
        for fid, reason in judge_failures.items()
        if "::" in fid
        and fid.split("::", 1)[0] in active_judge_names
        and fid.split("::", 1)[1] in instances_by_key
        and (fid.split("::", 1)[1], fid.split("::", 1)[0]) not in indexed_rows
    }
    return selected_rows, selected_judge_failures


async def run_c3_evaluation(
    config: C3EvalConfig,
    *,
    generation_transport: httpx.AsyncBaseTransport | None = None,
    judge_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, JsonValue]:
    if config.output_dir.expanduser().is_symlink():
        raise ValueError(f"output_dir must not be a symlink: {config.output_dir}")
    dataset_root = config.dataset_root.expanduser().resolve()
    output_dir = config.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with exclusive_output_dir_lock(output_dir):
        return await _run_c3_evaluation_locked(
            config,
            dataset_root=dataset_root,
            output_dir=output_dir,
            generation_transport=generation_transport,
            judge_transport=judge_transport,
        )


async def _run_c3_evaluation_locked(
    config: C3EvalConfig,
    *,
    dataset_root: Path,
    output_dir: Path,
    generation_transport: httpx.AsyncBaseTransport | None = None,
    judge_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, JsonValue]:
    effective_scope = _effective_scope_for_selection(config)

    instances = await asyncio.to_thread(
        load_c3_instances,
        dataset_root,
        language=config.language,
        scope=config.scope,
        mini=config.mini,
        max_instances_per_subtask=config.max_instances_per_subtask,
        categories_filter=config.categories_filter,
        enforce_expected_counts=(effective_scope != "partial"),
    )
    identity: C3DatasetIdentity = await asyncio.to_thread(
        verify_c3_dataset_against_inventory,
        dataset_root,
        instances=instances,
        verify_audio_headers=True,
    )
    if config.strict_dataset_checksums and not identity.matches_pinned_revision:
        raise ValueError(
            f"Selected C3 files under {dataset_root} failed pinned SHA-256 verification "
            f"(json_match={identity.json_digests_match_pinned}, "
            f"audio_verified={identity.verified_audio_count}/{identity.expected_audio_count})"
        )

    judge_configs: tuple[C3JudgeEndpointConfig, ...] = (
        await asyncio.to_thread(load_c3_judge_configs, config.judge_config_path)
        if config.judge_config_path is not None
        else ()
    )

    instances_by_key = {inst.key: inst for inst in instances}
    run_manifest_path = resolve_safe_output_path(output_dir, "run.json")
    predictions_path = resolve_safe_output_path(output_dir, "predictions.json")
    failures_path = resolve_safe_output_path(output_dir, "failures.json")
    judgments_path = resolve_safe_output_path(output_dir, "judgments.json")
    judge_failures_path = resolve_safe_output_path(output_dir, "judge_failures.json")

    if config.phase in ("all", "generate"):
        gen_res = await run_c3_generate_phase(
            config,
            instances,
            dataset_root=dataset_root,
            output_dir=output_dir,
            transport=generation_transport,
        )
        predictions_by_key = gen_res.predictions_by_key
        failed_generations = gen_res.failed_instances
        saved_manifest = await asyncio.to_thread(read_json_file, run_manifest_path)
        assert isinstance(saved_manifest, dict)
    else:
        saved_manifest = await asyncio.to_thread(
            _load_and_verify_saved_run_manifest_for_offline_phase,
            run_manifest_path,
            config,
            dataset_root=dataset_root,
            selected_instances=instances,
        )
        saved_allow_trunc = bool(saved_manifest.get("allow_truncated_generations", False))
        all_saved_preds = await asyncio.to_thread(
            _load_validated_predictions,
            predictions_path,
            instances_by_key,
            dataset_root=dataset_root,
            output_root=output_dir,
            allow_truncated_generations=saved_allow_trunc,
            expected_manifest=saved_manifest,
        )
        predictions_by_key = {k: v for k, v in all_saved_preds.items() if k in instances_by_key}
        raw_fails = await asyncio.to_thread(_load_failure_ledger, failures_path)
        failed_generations = {
            k: v for k, v in raw_fails.items() if k in instances_by_key and k not in predictions_by_key
        }

    if config.phase == "generate":
        missing_keys = sorted(set(instances_by_key) - set(predictions_by_key))
        is_gen_complete = (not missing_keys) and (not failed_generations)
        missing_json: list[JsonValue] = [k for k in missing_keys]
        failed_json: dict[str, JsonValue] = dict(failed_generations)
        return {
            "status": "complete" if is_gen_complete else "incomplete",
            "phase": "generate",
            "instances_selected": len(instances),
            "instances_generated": len(predictions_by_key),
            "missing_instances": missing_json,
            "failed_instances": failed_json,
            "predictions_path": str(predictions_path),
        }

    if not predictions_by_key:
        raise RuntimeError(f"No valid C3 predictions available in {predictions_path}")

    should_run_judge = config.phase == "judge" or (config.phase == "all" and bool(judge_configs))
    if config.phase == "all" and not judge_configs:
        logger.warning(
            "--phase all without --judge-config skips LLM judging; scores will remain pending "
            "(and CLI exit status will be 2) unless prior validated judgments exist in %s",
            output_dir,
        )
    if should_run_judge:
        verdict_rows, failed_judgments = await run_c3_judge_phase(
            config,
            instances,
            predictions_by_key,
            judge_configs,
            output_dir=output_dir,
            transport=judge_transport,
        )
        if config.phase == "judge":
            auto_inst_keys = {inst.key for inst in instances if not inst.requires_manual_audio_judgment}
            manual_inst_keys = {inst.key for inst in instances if inst.requires_manual_audio_judgment}
            resolved_pairs = {(str(r["key"]), str(r["judge_name"])) for r in verdict_rows}
            expected_auto_pairs = {(k, j.name) for k in auto_inst_keys for j in judge_configs}
            missing_auto_pairs = len(expected_auto_pairs - resolved_pairs)
            is_auto_j_complete = (missing_auto_pairs == 0) and (not failed_judgments)
            is_full_j_complete = is_auto_j_complete and (len(manual_inst_keys) == 0)
            j_fail_json: dict[str, JsonValue] = dict(failed_judgments)
            return {
                "status": "complete" if is_full_j_complete else "incomplete",
                "automatic_judging_complete": is_auto_j_complete,
                "pending_manual_audio_instances": len(manual_inst_keys),
                "phase": "judge",
                "judgments_recorded": len(verdict_rows),
                "failed_judgments": j_fail_json,
                "judgments_path": str(judgments_path),
            }
    # Read-only load and verification of `judge_manifest.json` (offline scoring NEVER mutates `judge_manifest.json`):
    manifest_path = resolve_safe_output_path(output_dir, "judge_manifest.json")
    manifest_map, manifest_ordered = await asyncio.to_thread(_read_validated_judge_manifest_sync, output_dir)
    if judge_configs:
        for cfg in judge_configs:
            if cfg.name in manifest_map and manifest_map[cfg.name].get("config_sha256") != cfg.config_sha256:
                raise ValueError(
                    f"Judge {cfg.name!r} configuration conflicts with saved {manifest_path} "
                    "(model, revision, endpoint, thinking, or decoding changed)"
                )
    manifest_judge_names = tuple(manifest_ordered)
    manifest_judges_meta: list[JsonValue] = [manifest_map[n] for n in manifest_ordered]
    manifest_sha_map: dict[str, str] = {
        str(m["name"]): str(m["config_sha256"])
        for m in manifest_judges_meta
        if isinstance(m, dict) and isinstance(m.get("name"), str) and isinstance(m.get("config_sha256"), str)
    }

    all_rows_for_roster: list[dict[str, JsonValue]] = []
    if not should_run_judge:
        all_rows_for_roster = await asyncio.to_thread(
            _load_validated_verdict_rows,
            judgments_path,
            instances_by_key,
            predictions_by_key,
            expected_judge_configs=judge_configs,
            manifest_judge_shas=manifest_sha_map if manifest_sha_map else None,
        )
        verdict_rows = [r for r in all_rows_for_roster if str(r["key"]) in instances_by_key]

    raw_j_fails = await asyncio.to_thread(_load_failure_ledger, judge_failures_path)
    # Active judge priority:
    # 1. Explicit `--judge-config` -> exact requested judges in caller order.
    # 2. Config-free offline scoring -> union of `judge_manifest.json`, all validated rows in `judgments.json`,
    #    and all entries in `judge_failures.json` (preserving manifest order first, then sorted legacy judges),
    #    so recreating a partial manifest never drops a legacy judge from `judgments.json` / `judge_failures.json`.
    if judge_configs:
        judge_names = tuple(j.name for j in judge_configs)
    else:
        global_verdict_judges = {str(r["judge_name"]) for r in all_rows_for_roster}
        global_failed_judges = {
            fid.split("::", 1)[0] for fid in raw_j_fails if "::" in fid and fid.split("::", 1)[0].strip()
        }
        extra_discovered = sorted((global_verdict_judges | global_failed_judges) - set(manifest_judge_names))
        merged_roster = list(manifest_judge_names) + extra_discovered
        judge_names = tuple(merged_roster) if merged_roster else ("unjudged",)

    active_judge_set = set(judge_names)
    resolved_active_pairs = {
        (str(r["key"]), str(r["judge_name"])) for r in verdict_rows if str(r["judge_name"]) in active_judge_set
    }
    failed_judgments = {
        fid: reason
        for fid, reason in raw_j_fails.items()
        if "::" in fid
        and fid.split("::", 1)[0] in active_judge_set
        and fid.split("::", 1)[1] in instances_by_key
        and (fid.split("::", 1)[1], fid.split("::", 1)[0]) not in resolved_active_pairs
    }

    verdicts_by_key: dict[str, dict[str, bool]] = {}
    for row in verdict_rows:
        k = str(row["key"])
        jname = str(row["judge_name"])
        if jname in active_judge_set:
            verdicts_by_key.setdefault(k, {})[jname] = bool(row["correct"])

    manual_meta: dict[str, JsonValue] | None = None
    if config.manual_annotations_path is not None:
        manual_verdicts, manual_meta = await asyncio.to_thread(
            _load_validated_manual_annotations,
            config.manual_annotations_path,
            instances_by_key,
            predictions_by_key,
        )
        for m_key, m_bool in manual_verdicts.items():
            for jname in judge_names:
                verdicts_by_key.setdefault(m_key, {})[jname] = m_bool

    all_langs: tuple[LanguageCode, LanguageCode] = ("english", "chinese")
    present_languages: list[LanguageCode] = [
        lang for lang in all_langs if any(inst.language == lang for inst in instances)
    ]
    language_summaries: dict[str, dict[str, JsonValue]] = {}
    total_pending_judgments = 0
    for lang in present_languages:
        lang_summary = compute_language_c3_metrics(
            language=lang,
            selected_instances=instances,
            verdicts_by_key=verdicts_by_key,
            judge_names=judge_names,
            scope=effective_scope,
        )
        language_summaries[lang] = lang_summary
        micro_blk = lang_summary.get("micro_accuracy")
        if isinstance(micro_blk, dict):
            pend_val = micro_blk.get("pending_judgments")
            if type(pend_val) is int:
                total_pending_judgments += pend_val

    bilingual_macro: float | None = None
    if len(present_languages) == 2:
        en_macro_blk = language_summaries["english"]["macro_accuracy"]
        zh_macro_blk = language_summaries["chinese"]["macro_accuracy"]
        assert isinstance(en_macro_blk, dict) and isinstance(zh_macro_blk, dict)
        en_val = en_macro_blk.get("mean_accuracy")
        zh_val = zh_macro_blk.get("mean_accuracy")
        if isinstance(en_val, int | float) and isinstance(zh_val, int | float):
            bilingual_macro = round((float(en_val) + float(zh_val)) / 2.0, 4)

    missing_gen_keys = sorted(set(instances_by_key) - set(predictions_by_key))
    truncated_instance_keys: list[str] = []
    for k, p in sorted(predictions_by_key.items()):
        frs = p.get("finish_reasons")
        trunc_val = p.get("truncated_turns")
        has_fr_len = isinstance(frs, list) and any(fr == "length" for fr in frs)
        has_trunc = isinstance(trunc_val, list) and len(trunc_val) > 0
        if has_fr_len or has_trunc:
            truncated_instance_keys.append(k)
    is_complete = (
        (not missing_gen_keys)
        and (not failed_generations)
        and (total_pending_judgments == 0)
        and (not failed_judgments)
    )

    # Immutable generation identity from saved run.json (Finding #1)
    authoritative_model = str(saved_manifest["model"])
    discovered_served = (
        str(saved_manifest["discovered_model"]) if isinstance(saved_manifest.get("discovered_model"), str) else None
    )
    authoritative_model_rev = (
        str(saved_manifest["model_revision"]) if isinstance(saved_manifest.get("model_revision"), str) else None
    )
    raw_saved_launch = saved_manifest.get("launch_command")
    authoritative_launch = sanitize_launch_command(raw_saved_launch) if isinstance(raw_saved_launch, str) else None
    raw_saved_base_url = saved_manifest.get("base_url")
    authoritative_base_url = (
        sanitize_endpoint_origin(raw_saved_base_url)
        if isinstance(raw_saved_base_url, str) and raw_saved_base_url
        else None
    )

    saved_gen_env = validate_saved_environment_snapshot(
        saved_manifest.get("generation_environment"),
        manifest_label=str(run_manifest_path),
    )
    raw_env_hist = saved_manifest.get("generation_environment_history")
    saved_gen_env_hist: list[JsonValue] | None = None
    if raw_env_hist is not None:
        if not isinstance(raw_env_hist, list):
            raise ValueError(f"Malformed generation_environment_history in {run_manifest_path}")
        val_hist: list[JsonValue] = [
            v
            for v in (
                validate_saved_environment_snapshot(item, manifest_label=str(run_manifest_path))
                for item in raw_env_hist
            )
            if v is not None
        ]
        if val_hist:
            saved_gen_env_hist = val_hist

    # Reconstruct authoritative judge metadata from validated rows + judge_manifest.json + supplied --judge-config:
    source_rows_for_meta = all_rows_for_roster if all_rows_for_roster else verdict_rows
    row_meta_by_name = {
        str(m["name"]): m
        for m in _extract_authoritative_judges_metadata_from_rows(source_rows_for_meta, judge_names)
        if isinstance(m, dict) and isinstance(m.get("name"), str)
    }
    manifest_meta_by_name = {
        str(m["name"]): m for m in manifest_judges_meta if isinstance(m, dict) and isinstance(m.get("name"), str)
    }
    supplied_meta_by_name = {cfg.name: cfg.to_public_metadata() for cfg in judge_configs}
    judges_meta: list[JsonValue] = []
    for jn in judge_names:
        if jn in row_meta_by_name:
            judges_meta.append(row_meta_by_name[jn])
        elif jn in manifest_meta_by_name:
            judges_meta.append(manifest_meta_by_name[jn])
        elif jn in supplied_meta_by_name:
            judges_meta.append(supplied_meta_by_name[jn])
        elif jn != "unjudged":
            judges_meta.append({"name": jn, "status": "incomplete_no_manifest"})

    eval_input_sha, eval_audio_sha, _ = await asyncio.to_thread(
        compute_selected_instances_sha256,
        dataset_root,
        instances,
    )
    parent_sel_sha = (
        str(saved_manifest["selected_instances_sha256"])
        if isinstance(saved_manifest.get("selected_instances_sha256"), str)
        else None
    )
    raw_saved_keys = saved_manifest.get("selected_instance_keys")
    saved_key_set = {str(x) for x in raw_saved_keys} if isinstance(raw_saved_keys, list) else set(instances_by_key)
    is_subset = set(instances_by_key) < saved_key_set

    server_decl: dict[str, JsonValue] = {
        "base_url": authoritative_base_url,
        "requested_model_profile": saved_manifest.get("requested_model_profile"),
        "effective_model_profile": saved_manifest.get("effective_model_profile"),
        "effective_chat_template_kwargs": saved_manifest.get("effective_chat_template_kwargs"),
        "audio_wire_format": saved_manifest.get("audio_wire_format"),
        "system_prompt": saved_manifest.get("system_prompt"),
        "system_prompt_sha256": saved_manifest.get("system_prompt_sha256"),
        "modalities": saved_manifest.get("modalities"),
        "enable_thinking": saved_manifest.get("enable_thinking"),
        "temperature": saved_manifest.get("temperature"),
        "max_tokens": saved_manifest.get("max_tokens"),
        "seed": saved_manifest.get("seed"),
        "allow_truncated_generations": saved_manifest.get("allow_truncated_generations", False),
        "max_concurrency": saved_manifest.get("max_concurrency"),
        "concurrency_history": saved_manifest.get("concurrency_history"),
        "warmup_requests": saved_manifest.get("warmup_requests"),
        "judges": judges_meta,
    }
    provenance = await asyncio.to_thread(
        collect_c3_provenance,
        model_id=authoritative_model,
        discovered_served_model=discovered_served,
        model_revision=authoritative_model_rev,
        dataset_revision=C3_DATASET_REVISION if identity.matches_pinned_revision else None,
        launch_command=authoritative_launch,
        evaluation_input_sha256=eval_input_sha,
        selected_audio_sha256=eval_audio_sha,
        is_subset_of_saved_generation=is_subset,
        parent_generation_selection_sha256=parent_sel_sha,
        server_config=server_decl,
        manual_annotations_metadata=manual_meta,
        saved_generation_environment=saved_gen_env,
        saved_generation_environment_history=saved_gen_env_hist,
    )

    incomplete_langs: set[str] = set()
    for mk in missing_gen_keys:
        if mk in instances_by_key:
            incomplete_langs.add(instances_by_key[mk].language)
    for fk in failed_generations:
        if fk in instances_by_key:
            incomplete_langs.add(instances_by_key[fk].language)
    for fjk in failed_judgments:
        if "::" in fjk:
            ik = fjk.split("::", 1)[1]
            if ik in instances_by_key:
                incomplete_langs.add(instances_by_key[ik].language)

    markdown_table = format_c3_markdown_table(
        language_summaries,
        scope=effective_scope,
        judge_names=judge_names,
        is_complete=is_complete,
        incomplete_languages=frozenset(incomplete_langs),
        selected_count=len(instances),
        generated_count=len(predictions_by_key),
        failed_generation_count=len(failed_generations),
        pending_judge_count=total_pending_judgments,
        failed_judge_count=len(failed_judgments),
    )

    lang_json: dict[str, JsonValue] = {k: v for k, v in language_summaries.items()}
    missing_gen_json: list[JsonValue] = [k for k in missing_gen_keys]
    trunc_gen_json: list[JsonValue] = [k for k in truncated_instance_keys]
    failed_gen_json: dict[str, JsonValue] = dict(failed_generations)
    failed_j_json: dict[str, JsonValue] = dict(failed_judgments)

    summary_payload: dict[str, JsonValue] = {
        "benchmark": "c3",
        "status": "complete" if is_complete else "incomplete",
        "model": authoritative_model,
        "scope": effective_scope,
        "mini": config.mini,
        "bilingual_mean_macro_accuracy": bilingual_macro,
        "coverage": {
            "instances_selected": len(instances),
            "instances_generated": len(predictions_by_key),
            "truncated_generations": trunc_gen_json,
            "missing_generations": missing_gen_json,
            "failed_generations": failed_gen_json,
            "pending_judgments": total_pending_judgments,
            "failed_judgments": failed_j_json,
            "manual_annotations_applied": manual_meta["validated_count"] if manual_meta else 0,
        },
        "languages": lang_json,
        "provenance": provenance,
    }

    suffix = "" if is_complete else " [PARTIAL / INCOMPLETE]"
    await asyncio.to_thread(
        write_text_atomic,
        output_dir,
        "RESULTS.md",
        f"# C3 Benchmark Evaluation ({authoritative_model}){suffix}\n\n{markdown_table}",
    )
    summary_json_path = await asyncio.to_thread(write_json_safe, output_dir, "c3_results.json", summary_payload)
    print(markdown_table, end="")
    print(f"Saved summary to {summary_json_path}")
    return summary_payload


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="C3 bilingual spoken dialogue benchmark (ambiguity & context dependency) for vLLM-Omni.",
    )
    subparsers = parser.add_subparsers(dest="command")

    prep = subparsers.add_parser(
        "prepare",
        help="Download and verify the pinned ChengqianMa/C3 dataset from Hugging Face.",
    )
    prep.add_argument("--dataset-root", type=Path, required=True, help="Target directory for the C3 dataset.")
    prep.add_argument(
        "--language",
        choices=("all", "english", "chinese"),
        default="all",
        help="Language split(s) to download (default: all).",
    )
    prep.add_argument(
        "--scope",
        choices=("automatic", "single_turn", "full"),
        default="automatic",
        help="Dataset scope to download (default: automatic = 1,045 LLM-judged instances; full = all 1,079).",
    )
    prep.add_argument(
        "--mini", action="store_true", help="Download only the 2-per-subtask smoke subset (42 auto instances)."
    )
    prep.add_argument(
        "--hf-token-env", type=str, default=None, help="Optional env var name holding a Hugging Face token."
    )

    val = subparsers.add_parser(
        "validate",
        help="Verify a local C3 dataset directory and audio SHA-256 inventory.",
    )
    val.add_argument("--dataset-root", type=Path, required=True, help="Local C3 dataset root directory.")
    val.add_argument("--language", choices=("all", "english", "chinese"), default="all")
    val.add_argument("--scope", choices=("automatic", "single_turn", "full"), default="automatic")
    val.add_argument("--mini", action="store_true", help="Validate only the --mini smoke subset.")

    run_p = subparsers.add_parser(
        "run",
        help="Run C3 audio-chat generation, OpenAI-compatible LLM judging, and accuracy scoring.",
    )
    run_p.add_argument("--dataset-root", type=Path, required=True, help="Local C3 dataset root directory.")
    run_p.add_argument("--output-dir", type=Path, required=True, help="Output directory (outside dataset-root).")
    run_p.add_argument(
        "--phase",
        choices=("all", "generate", "judge", "score"),
        default="all",
        help=(
            "Pipeline phase (default: all = generate -> judge -> score; "
            "pass --judge-config in 'all'/'judge' mode to run LLM judging)."
        ),
    )
    run_p.add_argument("--language", choices=("all", "english", "chinese"), default="all")
    run_p.add_argument(
        "--scope",
        choices=("automatic", "single_turn", "full", "partial"),
        default="automatic",
        help=(
            "Evaluation scope (default: automatic = 21 auto subtasks / 1,045 instances; "
            "'partial' requires --mini, --categories, or --max-instances-per-subtask and "
            "includes manual audio-generation subtasks unless filtered out)."
        ),
    )
    run_p.add_argument(
        "--mini",
        action="store_true",
        help=(
            "Cap each selected subtask to 2 instances "
            "(42 instances under default --scope automatic; sets effective scope=partial)."
        ),
    )
    run_p.add_argument("--max-instances-per-subtask", type=int, default=None)
    run_p.add_argument(
        "--categories",
        type=str,
        default=None,
        help=(
            "Optional comma-separated C3 category paths "
            "(e.g. /ambiguity/phonological/pause,/context-dependency/multi-turn)."
        ),
    )
    run_p.add_argument(
        "--base-url", type=str, default=None, help="vLLM-Omni server base URL (e.g. http://127.0.0.1:8091)."
    )
    run_p.add_argument(
        "--api-key-env", type=str, default=None, help="Optional env var name for model server Bearer key."
    )
    run_p.add_argument(
        "--model", type=str, default=None, help="Served model name (auto-discovered via /v1/models when omitted)."
    )
    run_p.add_argument(
        "--model-profile",
        choices=("auto", "standard", "minicpm_o", "qwen3_omni"),
        default="auto",
        help="Explicit model request profile independent of served model alias (default: auto).",
    )
    run_p.add_argument("--model-revision", type=str, default=None)
    run_p.add_argument(
        "--launch-command", type=str, default=None, help="Optional allowlisted server launch command for provenance."
    )
    run_p.add_argument("--audio-wire-format", choices=("audio_url", "input_audio"), default="audio_url")
    run_p.add_argument("--system-prompt", type=str, default=None)
    run_p.add_argument(
        "--modalities",
        type=str,
        default="text",
        help="Comma-separated output modalities for /v1/chat/completions (default: 'text'; pass 'none' to omit field).",
    )
    run_p.add_argument(
        "--enable-thinking",
        choices=("auto", "true", "false"),
        default="auto",
        help="Optional chat_template_kwargs.enable_thinking control for MiniCPM-o / Qwen3-Omni (default: auto/unset).",
    )
    run_p.add_argument("--temperature", type=float, default=0.0)
    run_p.add_argument("--max-tokens", type=int, default=1024)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--max-concurrency", type=int, default=4)
    run_p.add_argument(
        "--warmup", type=int, default=1, help="Excluded warmup requests before measurement (default: 1)."
    )
    run_p.add_argument("--request-timeout-seconds", type=float, default=DEFAULT_HTTP_TIMEOUT_SECONDS)
    run_p.add_argument(
        "--no-retain-audio", action="store_true", help="Do not save optional model audio outputs to disk."
    )
    run_p.add_argument(
        "--allow-truncated-generations",
        action="store_true",
        help="Accept finish_reason='length' model outputs while recording truncated_turns (rejected by default).",
    )
    run_p.add_argument(
        "--asr-base-url",
        type=str,
        default=None,
        help="Optional OpenAI-compatible ASR endpoint if model returns audio only.",
    )
    run_p.add_argument("--asr-model", type=str, default=DEFAULT_ASR_MODEL_ID)
    run_p.add_argument("--asr-api-key-env", type=str, default=None)
    run_p.add_argument(
        "--judge-config",
        type=Path,
        default=None,
        help="Path to JSON judge endpoint config (single judge or {'judges': [...]}).",
    )
    run_p.add_argument(
        "--manual-annotations",
        type=Path,
        default=None,
        help="Optional JSON file of audio-bound manual verdicts for scope=full.",
    )
    run_p.add_argument(
        "--no-strict-checksums",
        action="store_true",
        help="Allow custom/synthetic C3 fixtures whose hashes differ from pinned release.",
    )
    run_p.add_argument(
        "--trust-env", action="store_true", help="Allow httpx to inherit HTTP(S)_PROXY environment variables."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_quiet_http_loggers()
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "prepare":
        identity = download_c3_dataset(
            args.dataset_root,
            language=args.language,
            scope=args.scope,
            mini=args.mini,
            hf_token_env=args.hf_token_env,
        )
        print(
            f"Prepared C3 dataset at {identity.dataset_root} "
            f"(verified {identity.verified_audio_count}/{identity.expected_audio_count} audio files)."
        )
        return 0

    if args.command == "validate":
        identity = validate_c3_dataset(
            args.dataset_root,
            language=args.language,
            scope=args.scope,
            mini=args.mini,
            strict_checksums=True,
            verify_audio_headers=True,
        )
        print(
            f"Validated C3 dataset at {identity.dataset_root} "
            f"(verified {identity.verified_audio_count}/{identity.expected_audio_count} audio files)."
        )
        return 0

    raw_mod = args.modalities.strip()
    parsed_modalities: tuple[str, ...] | None = (
        None
        if raw_mod.lower() in ("", "none", "default")
        else tuple(m.strip() for m in raw_mod.split(",") if m.strip())
    )
    parsed_categories: tuple[str, ...] | None = (
        tuple(c.strip() for c in args.categories.split(",") if c.strip()) if args.categories else None
    )
    parsed_enable_thinking: bool | None = None if args.enable_thinking == "auto" else (args.enable_thinking == "true")

    eval_cfg = C3EvalConfig(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        phase=args.phase,
        language=args.language,
        scope=args.scope,
        mini=args.mini,
        max_instances_per_subtask=args.max_instances_per_subtask,
        categories_filter=parsed_categories,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        model=args.model,
        model_profile=args.model_profile,
        model_revision=args.model_revision,
        launch_command=args.launch_command,
        audio_wire_format=args.audio_wire_format,
        system_prompt=args.system_prompt,
        modalities=parsed_modalities,
        enable_thinking=parsed_enable_thinking,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        max_concurrency=args.max_concurrency,
        warmup_requests=args.warmup,
        request_timeout_seconds=args.request_timeout_seconds,
        retain_generated_audio=(not args.no_retain_audio),
        allow_truncated_generations=args.allow_truncated_generations,
        asr_base_url=args.asr_base_url,
        asr_model=args.asr_model,
        asr_api_key_env=args.asr_api_key_env,
        judge_config_path=args.judge_config,
        manual_annotations_path=args.manual_annotations,
        strict_dataset_checksums=(not args.no_strict_checksums),
        trust_env=args.trust_env,
    )
    result = asyncio.run(run_c3_evaluation(eval_cfg))
    return 0 if result.get("status") == "complete" else 2
