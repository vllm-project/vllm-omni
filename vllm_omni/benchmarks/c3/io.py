# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Symlink-safe atomic file I/O, incremental JSONL journaling, and exclusive directory locking for C3."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat as stat_mod
import sys
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from uuid import uuid4

from pydantic import JsonValue

SUPPORTS_DIR_FD: bool = (
    hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and all(fn in os.supports_dir_fd for fn in (os.open, os.mkdir, os.stat, os.rename, os.unlink))
)

__all__ = [
    "SUPPORTS_DIR_FD",
    "append_jsonl_record",
    "c3_output_lock",
    "compute_file_sha256",
    "read_json_file",
    "read_jsonl_records",
    "resolve_safe_output_path",
    "unlink_safe_output_path",
    "write_bytes_atomic",
    "write_json_atomic",
    "write_json_safe",
    "write_text_atomic",
]


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json_file(path: Path) -> JsonValue:
    try:
        with path.open("r", encoding="utf-8") as handle:
            loaded: JsonValue = json.load(handle)
        return loaded
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON file {path} at line {exc.lineno} column {exc.colno}") from None


def read_jsonl_records(path: Path) -> list[JsonValue]:
    if not path.is_file():
        return []
    records: list[JsonValue] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                item: JsonValue = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL record in {path} at line {line_no} column {exc.colno}") from None
            records.append(item)
    return records


def resolve_safe_output_path(output_root: Path, relative_posix_path: str) -> Path:
    """Resolve a descendant path inside ``output_root``, rejecting traversal and symlinks in every component."""
    if not relative_posix_path or relative_posix_path.startswith(("/", "\\")) or "\\" in relative_posix_path:
        raise ValueError(f"Invalid relative output path: {relative_posix_path!r}")
    pure = PurePosixPath(relative_posix_path)
    if any(part in ("", ".", "..") for part in pure.parts):
        raise ValueError(f"Path traversal segment rejected in output path: {relative_posix_path!r}")
    expanded_root = output_root.expanduser()
    if expanded_root.is_symlink():
        raise ValueError(f"Output directory itself must not be a symlink: {output_root}")
    resolved_root = expanded_root.resolve()
    cursor = resolved_root
    for part in pure.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"Symlink component rejected inside output directory: {relative_posix_path!r}")
    resolved_target = resolved_root.joinpath(*pure.parts).resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise ValueError(f"Output path escapes output_dir: {relative_posix_path!r}")
    return resolved_target


def _open_nofollow_subdir_chain(
    output_root: Path,
    dir_parts: tuple[str, ...],
    *,
    create_missing: bool = True,
) -> int:
    expanded_root = output_root.expanduser()
    if expanded_root.is_symlink():
        raise ValueError(f"Output directory itself must not be a symlink: {output_root}")
    if create_missing:
        expanded_root.mkdir(parents=True, exist_ok=True)
    elif not expanded_root.exists():
        raise FileNotFoundError(str(expanded_root))
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        current_fd = os.open(str(expanded_root), dir_flags)
    except OSError as exc:
        raise ValueError(f"Cannot safely open output root {output_root}: {exc}") from exc

    try:
        for part in dir_parts:
            if create_missing:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, 0o755, dir_fd=current_fd)
            try:
                next_fd = os.open(part, dir_flags, dir_fd=current_fd)
            except FileNotFoundError:
                if not create_missing:
                    raise
                raise ValueError(f"Missing directory component inside output tree at {part!r}") from None
            except OSError as exc:
                raise ValueError(
                    f"Symlink or non-directory component rejected inside output tree at {part!r}: {exc}"
                ) from exc
            os.close(current_fd)
            current_fd = next_fd
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def _write_all_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])


def write_bytes_atomic(output_root: Path, relative_posix_path: str, data: bytes) -> Path:
    """Atomically write ``data`` inside ``output_root`` using descriptor-anchored ``O_NOFOLLOW`` traversal."""
    target = resolve_safe_output_path(output_root, relative_posix_path)
    pure = PurePosixPath(relative_posix_path)
    leaf_name = pure.parts[-1]
    temp_name = f".{leaf_name}.{os.getpid()}.{uuid4().hex}.tmp"

    if not SUPPORTS_DIR_FD:
        target.parent.mkdir(parents=True, exist_ok=True)
        for parent in (target, *target.parents):
            if parent.is_symlink():
                raise ValueError(f"Symlink component rejected inside output directory: {relative_posix_path!r}")
            if parent == output_root.expanduser().resolve():
                break
        tmp_path = target.parent / temp_name
        file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        tmp_fd = os.open(str(tmp_path), file_flags, 0o644)
        try:
            try:
                _write_all_fd(tmp_fd, data)
            finally:
                os.close(tmp_fd)
            if target.is_symlink():
                raise ValueError(f"Symlink component rejected inside output directory: {relative_posix_path!r}")
            os.replace(str(tmp_path), str(target))
        finally:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        return target

    parent_fd = _open_nofollow_subdir_chain(output_root, pure.parts[:-1])
    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        try:
            st = os.stat(leaf_name, dir_fd=parent_fd, follow_symlinks=False)
            if stat_mod.S_ISLNK(st.st_mode):
                raise ValueError(f"Symlink component rejected inside output directory: {relative_posix_path!r}")
        except FileNotFoundError:
            pass

        tmp_fd = os.open(temp_name, file_flags, 0o644, dir_fd=parent_fd)
        try:
            _write_all_fd(tmp_fd, data)
        finally:
            os.close(tmp_fd)
        os.replace(temp_name, leaf_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_name, dir_fd=parent_fd)
        os.close(parent_fd)
    return target


def write_text_atomic(output_root: Path, relative_posix_path: str, content: str) -> Path:
    return write_bytes_atomic(output_root, relative_posix_path, content.encode("utf-8"))


def write_json_safe(output_root: Path, relative_posix_path: str, payload: JsonValue) -> Path:
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    return write_bytes_atomic(output_root, relative_posix_path, encoded)


def write_json_atomic(path: Path, payload: JsonValue) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Refusing to write JSON through symlink path: {path}")
    write_json_safe(path.parent, path.name, payload)


def append_jsonl_record(output_root: Path, relative_posix_path: str, payload: JsonValue) -> Path:
    target = resolve_safe_output_path(output_root, relative_posix_path)
    line_bytes = (json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode(
        "utf-8"
    )
    pure = PurePosixPath(relative_posix_path)
    leaf_name = pure.parts[-1]

    if not SUPPORTS_DIR_FD:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise ValueError(f"Symlink component rejected inside output directory: {relative_posix_path!r}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
        fd = os.open(str(target), flags, 0o644)
        try:
            _write_all_fd(fd, line_bytes)
        finally:
            os.close(fd)
        return target

    parent_fd = _open_nofollow_subdir_chain(output_root, pure.parts[:-1])
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    try:
        try:
            fd = os.open(leaf_name, flags, 0o644, dir_fd=parent_fd)
        except OSError as exc:
            raise ValueError(
                f"Symlink or inaccessible journal rejected inside output directory: {relative_posix_path!r}"
            ) from exc
        try:
            _write_all_fd(fd, line_bytes)
        finally:
            os.close(fd)
    finally:
        os.close(parent_fd)
    return target


def unlink_safe_output_path(output_root: Path, relative_posix_path: str) -> None:
    target = resolve_safe_output_path(output_root, relative_posix_path)
    pure = PurePosixPath(relative_posix_path)
    leaf_name = pure.parts[-1]
    if not SUPPORTS_DIR_FD:
        with contextlib.suppress(FileNotFoundError):
            target.unlink()
        return
    try:
        parent_fd = _open_nofollow_subdir_chain(output_root, pure.parts[:-1], create_missing=False)
    except FileNotFoundError:
        return
    try:
        with contextlib.suppress(FileNotFoundError):
            st = os.stat(leaf_name, dir_fd=parent_fd, follow_symlinks=False)
            if stat_mod.S_ISLNK(st.st_mode):
                raise ValueError(f"Symlink component rejected inside output directory: {relative_posix_path!r}")
            os.unlink(leaf_name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


@contextlib.contextmanager
def c3_output_lock(
    output_dir: Path,
    *,
    lock_filename: str = ".c3.lock",
) -> Iterator[None]:
    """Acquire a non-blocking exclusive file lock on ``<output_dir>/<lock_filename>`` with ``O_NOFOLLOW`` protection."""
    expanded = output_dir.expanduser()
    if expanded.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {output_dir}")
    expanded.mkdir(parents=True, exist_ok=True)
    lock_target = resolve_safe_output_path(expanded, lock_filename)
    pure_lock = PurePosixPath(lock_filename)
    lock_leaf = pure_lock.parts[-1]

    lock_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    if SUPPORTS_DIR_FD:
        parent_fd = _open_nofollow_subdir_chain(expanded, pure_lock.parts[:-1])
        try:
            try:
                fd = os.open(lock_leaf, lock_flags, 0o600, dir_fd=parent_fd)
            except OSError as exc:
                raise ValueError(f"Refusing to open symlinked or invalid lock file in {output_dir}: {exc}") from exc
        finally:
            os.close(parent_fd)
    else:
        lock_target.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_target), lock_flags, 0o600)

    if sys.platform == "win32":
        import msvcrt

        locked = False
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                locked = True
            except OSError as exc:
                raise RuntimeError(
                    f"Another C3 benchmark process already holds the lock on {output_dir}; "
                    "wait for it to finish or choose a distinct --c3-output-dir"
                ) from exc
            yield
        finally:
            if locked:
                with contextlib.suppress(OSError):
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            os.close(fd)
    else:
        import fcntl

        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"Another C3 benchmark process already holds the lock on {output_dir}; "
                    "wait for it to finish or choose a distinct --c3-output-dir"
                ) from exc
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
