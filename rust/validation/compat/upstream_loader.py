# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Bounded, read-only loader for the pinned vLLM-Omni reference sources.

Nothing from upstream is imported as a package (that would pull in torch/vllm).
Instead, named classes, functions and methods are lifted from the pinned files
with ``ast`` and compiled against an explicit namespace of fakes.  Code objects
keep the upstream filename and line numbers, so tracebacks point at upstream.

The checkout location must be given explicitly in ``$OMNI_SRC``; there is no
default.  Before any file is parsed, its bytes are hashed as a git blob and
compared with ``git ls-tree <PINNED_COMMIT>`` of that checkout (read-only).  The
commit object itself must be present; ``HEAD``/``FETCH_HEAD`` and other
ephemeral checkout metadata are deliberately not consulted.  The exact bytes
that were verified are the bytes that get parsed.  A missing commit, a changed
blob or a missing symbol raises :class:`UpstreamDriftError`.

``$OMNI_COMPARE_HEAD`` selects a different source commit for an explicit
differential check: ``1`` resolves ``HEAD`` of ``$OMNI_SRC`` once, and a full
40-hex commit id names that commit.  The same blob verification then applies
to that commit's tree.  Unset or empty means the pinned commit; any other
value raises :class:`UpstreamDriftError`.
"""

from __future__ import annotations
import __future__ as _future

import ast
import hashlib
import linecache
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

PINNED_COMMIT = "1729151118ce95b3afc69bbd3cee8d4f0759d5b9"

MESSAGES = "vllm_omni/distributed/omni_coordinator/messages.py"
LOAD_BALANCER = "vllm_omni/distributed/omni_coordinator/load_balancer.py"
HUB_CLIENT = "vllm_omni/distributed/omni_coordinator/omni_coord_client_for_hub.py"
COORDINATOR = "vllm_omni/distributed/omni_coordinator/omni_coordinator.py"
SCHED_COORDINATOR = "vllm_omni/core/sched/omni_scheduling_coordinator.py"
STAGE_POOL = "vllm_omni/engine/stage_pool.py"
ORCHESTRATOR = "vllm_omni/engine/orchestrator.py"
USED_FILES = (MESSAGES, LOAD_BALANCER, HUB_CLIENT, COORDINATOR, STAGE_POOL, ORCHESTRATOR)
GRAPH_POLICY = "vllm_omni/engine/_python_graph_policy.py"
OPTIONAL_FILES = (SCHED_COORDINATOR, GRAPH_POLICY)
COMPARE_ENV = "OMNI_COMPARE_HEAD"


class UpstreamDriftError(RuntimeError):
    """The pinned sources are missing, modified, or lack an extracted symbol."""


def omni_src() -> Path:
    """Root of the pinned upstream checkout, from ``$OMNI_SRC`` (required)."""
    value = os.environ.get("OMNI_SRC")
    if not value:
        raise UpstreamDriftError(
            f"OMNI_SRC is not set; point it at a vllm-omni checkout that contains commit {PINNED_COMMIT}"
        )
    root = Path(value)
    if not root.is_dir():
        raise UpstreamDriftError(f"OMNI_SRC={value!r} is not a directory")
    return root


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)


_SOURCE: str | None = None
_PINNED: dict[str, str] | None = None
_BYTES: dict[str, bytes] = {}


def compare_mode() -> bool:
    """Whether ``$OMNI_COMPARE_HEAD`` requests a non-pinned source commit."""
    return bool(os.environ.get(COMPARE_ENV))


def source_commit() -> str:
    """Full id of the commit whose tree verifies the sources (default: the pin)."""
    global _SOURCE
    if _SOURCE is None:
        value = os.environ.get(COMPARE_ENV, "")
        if not value:
            commit = PINNED_COMMIT
        elif value == "1" or (len(value) == 40 and all(c in "0123456789abcdef" for c in value)):
            root = omni_src()
            rev = "HEAD" if value == "1" else value
            out = _git(root, "rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}")
            commit = out.stdout.strip()
            if out.returncode != 0 or len(commit) != 40:
                raise UpstreamDriftError(f"{COMPARE_ENV}={value!r}: cannot resolve {rev} in OMNI_SRC={root}")
        else:
            raise UpstreamDriftError(f"{COMPARE_ENV}={value!r}: expected 1 or a full 40-hex commit id")
        _SOURCE = commit
    return _SOURCE


def _pinned_blobs() -> dict[str, str]:
    """``{rel: blob}`` for USED_FILES and present OPTIONAL_FILES of :func:`source_commit`."""
    global _PINNED
    if _PINNED is None:
        root = omni_src()
        commit = source_commit()
        probe = _git(root, "cat-file", "-e", f"{commit}^{{commit}}")
        if probe.returncode != 0:
            raise UpstreamDriftError(f"commit {commit} not found in OMNI_SRC={root}: {probe.stderr.strip()}")
        out = _git(root, "ls-tree", commit, "--", *USED_FILES, *OPTIONAL_FILES)
        if out.returncode != 0:
            raise UpstreamDriftError(f"git ls-tree failed: {out.stderr.strip()}")
        pinned = {}
        for line in out.stdout.splitlines():
            meta, path = line.split("\t", 1)
            pinned[path] = meta.split()[2]
        missing = [rel for rel in USED_FILES if rel not in pinned]
        if missing:
            raise UpstreamDriftError(f"commit {commit} lacks {missing}")
        _PINNED = pinned
    return _PINNED


def _verified_bytes(rel: str) -> bytes:
    """Bytes of ``rel`` in OMNI_SRC, after checking they equal the source commit's blob."""
    if rel not in _BYTES:
        expected = _pinned_blobs().get(rel)
        if expected is None:
            raise UpstreamDriftError(f"{rel} is not a tracked file of {source_commit()}")
        path = omni_src() / rel
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise UpstreamDriftError(f"cannot read {rel}: {exc}") from exc
        actual = _git_blob_sha1(data)
        if actual != expected:
            raise UpstreamDriftError(f"{rel}: blob {actual} != {source_commit()[:12]} {expected}")
        _BYTES[rel] = data
    return _BYTES[rel]


def verify_pin() -> dict[str, str]:
    """Check every used file against :func:`source_commit`'s tree.

    Returns ``{relative_path: git_blob_sha1}`` for provenance records,
    including any optional file that was already parsed.
    """
    rels = sorted({*USED_FILES, *_BYTES})
    return {rel: _git_blob_sha1(_verified_bytes(rel)) for rel in rels}


_TREES: dict[str, ast.Module] = {}


def _upstream_filename(rel: str) -> str:
    return f"<OMNI_SRC>/{rel}"


def _tree(rel: str) -> ast.Module:
    if rel not in _TREES:
        data = _verified_bytes(rel)
        name = _upstream_filename(rel)
        text = data.decode("utf-8")
        linecache.cache[name] = (len(data), None, text.splitlines(keepends=True), name)
        _TREES[rel] = ast.parse(data, filename=name)
    return _TREES[rel]


def _compile_into(rel: str, nodes: list[ast.stmt], namespace: dict[str, Any]) -> None:
    module = ast.Module(body=nodes, type_ignores=[])
    code = compile(
        module,
        _upstream_filename(rel),
        "exec",
        flags=_future.annotations.compiler_flag,
        dont_inherit=True,
    )
    name = namespace.setdefault("__name__", f"omni_compat_upstream_{len(sys.modules)}")
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        sys.modules[name] = module
    module.__dict__.update(namespace)
    exec(code, module.__dict__)  # noqa: S102 - pinned, hash-verified upstream code
    namespace.update(module.__dict__)


def references_name(rel: str, name: str) -> bool:
    """Whether verified ``rel`` loads the global or local ``name`` anywhere."""
    return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(_tree(rel)))


def extract_toplevel(rel: str, names: list[str], namespace: dict[str, Any]) -> None:
    """Define the named top-level classes/functions of ``rel`` in ``namespace``."""
    found = {
        node.name: node
        for node in _tree(rel).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    missing = [n for n in names if n not in found]
    if missing:
        raise UpstreamDriftError(f"{rel}: missing top-level {missing}")
    _compile_into(rel, [found[n] for n in names], namespace)


def extract_methods(
    rel: str,
    class_name: str,
    methods: list[str],
    namespace: dict[str, Any],
    optional: tuple[str, ...] = (),
) -> type:
    """Build a class holding only the named upstream methods of ``class_name``.

    Decorators (``@property``, ``@staticmethod``) are kept. Class attributes
    and every other method are deliberately left out, so any unexpected call
    into non-extracted upstream code fails loudly with AttributeError.
    ``optional`` names are added only when the source defines them; a call to
    an absent one still fails with AttributeError.
    """
    cls = next(
        (n for n in _tree(rel).body if isinstance(n, ast.ClassDef) and n.name == class_name),
        None,
    )
    if cls is None:
        raise UpstreamDriftError(f"{rel}: missing class {class_name}")
    found = {n.name: n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    missing = [m for m in methods if m not in found]
    if missing:
        raise UpstreamDriftError(f"{rel}: {class_name} missing methods {missing}")
    shell = ast.ClassDef(
        name=class_name,
        bases=[],
        keywords=[],
        body=[found[m] for m in [*methods, *(m for m in optional if m in found)]],
        decorator_list=[],
        **({"type_params": []} if "type_params" in ast.ClassDef._fields else {}),
    )
    ast.copy_location(shell, cls)
    _compile_into(rel, [shell], namespace)
    return namespace[class_name]
