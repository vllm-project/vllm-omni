# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage NPU build inputs during packaging. Never fetch dependencies on a worker."""

import os
import shutil
import subprocess
import tempfile
from itertools import chain
from pathlib import Path

CATLASS_URL = "https://gitcode.com/cann/catlass.git"
CATLASS_TAG = "v2.3.0"
FILES = (
    "LICENSE",
    "LICENSE-APACHE",
    "Third_Party_Open_Source_Software_Notice",
    "Third_Party_Open_Source_Software_List.yaml",
)


def prepare_catlass(destination: Path) -> None:
    """Copy the CATLASS headers, licenses and notices into the NPU package."""
    override = os.getenv("CATLASS_ROOT")
    marker = destination / "CATLASS_VERSION"
    if destination.exists():
        if not marker.is_file() or destination.is_symlink():
            raise ValueError(f"Refusing to replace unmanaged CATLASS directory {destination}")
        if not override and marker.read_text().strip() == CATLASS_TAG:
            if all((destination / name).is_file() for name in (*FILES, "include/catlass/catlass.hpp")):
                return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as checkout, tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        if override:
            source = Path(override).expanduser().resolve()
        else:
            source = Path(checkout) / "upstream"
            try:
                subprocess.check_call(
                    ["git", "clone", "--depth", "1", "--no-checkout", "--branch", CATLASS_TAG, CATLASS_URL, str(source)]
                )
                subprocess.check_call(
                    ["git", "-C", str(source), "checkout", f"refs/tags/{CATLASS_TAG}", "--", "include", *FILES]
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(f"Cannot fetch CATLASS {CATLASS_TAG}. For offline builds set CATLASS_ROOT.") from exc

        for name in (*FILES, "include/catlass/catlass.hpp"):
            if not (source / name).is_file():
                raise ValueError(f"CATLASS_ROOT is missing required file {name}")
        staged = Path(tmp) / "package"
        headers = (p for p in (source / "include").rglob("*") if p.suffix in (".h", ".hpp"))
        for path in chain(headers, (source / name for name in FILES)):
            output = staged / path.relative_to(source)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, output)
        (staged / marker.name).write_text("local" if override else CATLASS_TAG)
        if destination.exists():
            destination.rename(Path(tmp) / "previous")
        staged.rename(destination)
