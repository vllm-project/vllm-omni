# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Download one URL, retrying and resuming a partial file with HTTP Range.

The NPU comparison image pulls the vLLM CPU wheel from GitHub Releases. A
one-shot ``urlretrieve`` raises ``ContentTooShortError`` when that transfer
ends early, and the next build starts over. This keeps the bytes already on
disk and continues from ``Range: bytes=<have>-``.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ATTEMPTS = 8
TIMEOUT_SECONDS = 120
CHUNK = 1024 * 1024
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")


class DownloadError(RuntimeError):
    """The URL was not fully stored and verified."""


def download(
    url: str,
    dest: Path,
    *,
    sha256: str | None = None,
    size: int | None = None,
    attempts: int = ATTEMPTS,
    timeout: float = TIMEOUT_SECONDS,
) -> None:
    """Store ``url`` at ``dest``. A known sha256 or size is checked before returning."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    if sha256 is not None and (len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256)):
        raise ValueError("sha256 must be 64 lowercase hex characters")
    if size is not None and size < 0:
        raise ValueError("size must be non-negative")
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            if not _matches(dest, sha256=sha256, size=size):
                _transfer(url, dest, timeout=timeout, size=size)
            _verify(dest, sha256=sha256, size=size)
            return
        except Exception as exc:
            last_error = exc
            # A full-length file that still fails the check is corrupt. A short
            # file is a partial download and stays so the next attempt can resume.
            if dest.exists() and size is not None and dest.stat().st_size == size:
                dest.unlink()
            elif dest.exists() and size is None and isinstance(exc, DownloadError) and "sha256" in str(exc):
                dest.unlink()
            if attempt == attempts:
                break
            time.sleep(min(2 ** (attempt - 1), 30))
    raise DownloadError(f"Download failed after {attempts} attempts: {last_error}") from last_error


def _matches(dest: Path, *, sha256: str | None, size: int | None) -> bool:
    if sha256 is None and size is None:
        return False
    if not dest.exists():
        return False
    try:
        _verify(dest, sha256=sha256, size=size)
    except DownloadError:
        return False
    return True


def _verify(dest: Path, *, sha256: str | None, size: int | None) -> None:
    if not dest.is_file():
        raise DownloadError(f"Missing download {dest}")
    actual = dest.stat().st_size
    if size is not None and actual != size:
        raise DownloadError(f"Downloaded {actual} bytes, expected {size}")
    if sha256 is None:
        return
    digest = hashlib.sha256()
    with dest.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise DownloadError(f"sha256 mismatch for {dest.name}")


def _transfer(url: str, dest: Path, *, timeout: float, size: int | None) -> None:
    existing = dest.stat().st_size if dest.exists() else 0
    if size is not None and existing > size:
        dest.unlink()
        existing = 0
    if size is not None and existing == size:
        return
    headers = {"User-Agent": "vllm-omni-comparison-download"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=timeout)  # noqa: S310
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and _range_already_complete(exc.headers, existing, size):
            return
        if exc.code == 416 and dest.exists():
            dest.unlink()
        raise
    with response:
        status = getattr(response, "status", None) or response.getcode()
        if status not in (200, 206):
            raise DownloadError(f"Unexpected HTTP {status}")
        try:
            total = _declared_total(response, status, existing, size)
        except DownloadError:
            if status == 206 and dest.exists():
                dest.unlink()
            raise
        mode = "ab" if status == 206 else "wb"
        with dest.open(mode) as handle:
            while True:
                try:
                    chunk = response.read(CHUNK)
                except http.client.IncompleteRead as exc:
                    if exc.partial:
                        handle.write(exc.partial)
                        handle.flush()
                    raise DownloadError("connection closed before the response finished") from exc
                if not chunk:
                    break
                handle.write(chunk)
        if total is not None and dest.exists() and dest.stat().st_size < total:
            raise DownloadError(f"Short read {dest.stat().st_size} < {total}")


def _range_already_complete(headers, existing: int, size: int | None) -> bool:
    header = headers.get("Content-Range", "") if headers is not None else ""
    match = re.fullmatch(r"bytes \*/(\d+)", header.strip())
    if match is None:
        return size is not None and existing == size
    total = int(match.group(1))
    if size is not None and total != size:
        return False
    return existing == total


def _declared_total(response, status: int, existing: int, size: int | None) -> int | None:
    if status == 206:
        header = response.headers.get("Content-Range", "")
        match = _CONTENT_RANGE.fullmatch(header.strip())
        if match is None or int(match.group(1)) != existing:
            raise DownloadError(f"Unexpected Content-Range {header!r}")
        total = None if match.group(3) == "*" else int(match.group(3))
    else:
        length = response.headers.get("Content-Length")
        total = int(length) if length is not None else None
    if size is not None and total is not None and total != size:
        raise DownloadError(f"Remote size {total} does not match the published size {size}")
    return size if size is not None else total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sha256", help="Lowercase sha256 of the complete file")
    parser.add_argument("--size", type=int, help="Exact size of the complete file in bytes")
    parser.add_argument("--attempts", type=int, default=ATTEMPTS)
    args = parser.parse_args(argv)
    try:
        download(args.url, args.output, sha256=args.sha256, size=args.size, attempts=args.attempts)
    except (DownloadError, ValueError, OSError, urllib.error.URLError) as exc:
        print(f"resume download failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
