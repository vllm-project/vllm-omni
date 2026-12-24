# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stream the packer's checksummed inventory as a relocatable tar on stdout."""

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path


class _Reader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size):
        block = self.stream.read(size)
        self.digest.update(block)
        return block


def export_snapshot(root: Path, output):
    """Dereference each listed file once, emitting no paths to the source machine."""
    manifest = json.loads((root / "checksums.json").read_text())
    config = (root / "config.json").read_bytes()
    if hashlib.sha256(config).hexdigest() != manifest.get("config.json"):
        raise ValueError("Invalid config checksum")
    config = json.dumps({**json.loads(config), "staging_links": False}, indent=2).encode()
    manifest["config.json"] = hashlib.sha256(config).hexdigest()

    def add_bytes(name, data):
        info = tarfile.TarInfo(name)
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))

    with tarfile.open(fileobj=output, mode="w|", bufsize=1024 * 1024) as archive:
        archive.copybufsize = 1024 * 1024
        for name, digest in sorted(manifest.items()):
            if name == "config.json":
                add_bytes(name, config)
                continue
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or path.as_posix() != name or name == "checksums.json":
                raise ValueError(f"Invalid manifest entry: {name}")
            with (root / name).open("rb") as stream:
                info = tarfile.TarInfo(name)
                info.size = os.fstat(stream.fileno()).st_size
                reader = _Reader(stream)
                archive.addfile(info, reader)
                if reader.digest.hexdigest() != digest:
                    raise ValueError(f"Invalid checksum: {name}")
        # A partial export never has a final manifest.
        add_bytes("checksums.json", json.dumps(manifest, indent=2, sort_keys=True).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    if sys.stdout.isatty():
        parser.error("Redirect stdout to a file or pipe")
    export_snapshot(args.snapshot, sys.stdout.buffer)
