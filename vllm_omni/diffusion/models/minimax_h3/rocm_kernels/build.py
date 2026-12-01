# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build the checked-in gfx950 assembly without importing torch or using a GPU.

Run this file directly before starting workers. The optional model backend
loads only a previously built artifact; it never invokes a compiler.
"""

import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

SOURCE = Path(__file__).with_name("sp8_attention_gfx950.s")
SECTION_HASHES = {
    ".text": "c6e41ca079bd86b6af4240de8b7cdd9c71652ade6947187a2cd8ff8def2d8de8",
    ".rodata": "c5f4f01fd9433bab437cffc702257896549e123f71ff9c80f3989cfd9cbb5b78",
    ".note": "2d9d9fe2eda1ff75112acfa8ea4ecf440156bca0659cb9a993830ae8a237f828",
}


def validate_code_object(path: Path) -> dict[str, str]:
    """Reject a build with different instructions, descriptor or argument ABI."""
    data = path.read_bytes()
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != 224:
        raise ValueError("SP8 attention requires a little-endian ELF64 AMDGPU code object")
    offset = struct.unpack_from("<Q", data, 40)[0]
    size, count, names_index = struct.unpack_from("<HHH", data, 58)
    if size != 64 or names_index >= count or offset + count * size > len(data):
        raise ValueError("Invalid SP8 attention ELF section table")
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, offset + index * size) for index in range(count)]
    names_header = headers[names_index]
    names = data[names_header[4] : names_header[4] + names_header[5]]
    actual = {}
    for header in headers:
        name = names[header[0] : names.index(b"\0", header[0])].decode()
        if name not in SECTION_HASHES:
            continue
        start, length = header[4:6]
        if start + length > len(data):
            raise ValueError(f"Truncated SP8 attention section {name}")
        actual[name] = hashlib.sha256(data[start : start + length]).hexdigest()
    if actual != SECTION_HASHES:
        raise ValueError(f"SP8 attention build differs from the qualified instructions/ABI: {actual}")
    return actual


def find_clang() -> str:
    candidates = []
    for variable in ("ROCM_HOME", "ROCM_PATH"):
        if root := os.environ.get(variable):
            candidates.extend((Path(root) / "llvm/bin/clang", Path(root) / "lib/llvm/bin/clang"))
    candidates.append(Path("/opt/rocm/llvm/bin/clang"))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    if compiler := shutil.which("clang"):
        return compiler
    raise FileNotFoundError("ROCm LLVM clang with gfx950 assembly support is required")


def default_output() -> Path:
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return cache / "vllm-omni/minimax_h3/sp8_attention" / source_hash / "attention.co"


def build(output: Path | None = None, *, clang: str | None = None) -> Path:
    """Compile normal assembly source; never read or modify dependency binaries."""
    import fcntl

    if output is None:
        output = default_output()
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(output.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.is_file():
            validate_code_object(output)
            return output
        compiler = clang or find_clang()
        with tempfile.TemporaryDirectory(prefix=".sp8-build-", dir=output.parent) as temporary:
            target = Path(temporary) / "attention.co"
            subprocess.run(
                [
                    compiler,
                    "-target",
                    "amdgcn-amd-amdhsa",
                    "-mcpu=gfx950",
                    "-x",
                    "assembler",
                    "-nostdlib",
                    str(SOURCE),
                    "-o",
                    str(target),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            validate_code_object(target)
            target.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--clang")
    arguments = parser.parse_args()
    print(build(arguments.output, clang=arguments.clang))
