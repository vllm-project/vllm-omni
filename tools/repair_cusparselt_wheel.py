# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Correct the platform tag in NVIDIA's cuSPARSELt 0.8.1 ARM64 wheel."""

import csv
import hashlib
import platform
from binascii import b2a_base64
from importlib.metadata import distribution


def repair_cusparselt_wheel() -> None:
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        return

    dist = distribution("nvidia-cusparselt-cu13")
    if dist.version != "0.8.1":
        return

    wheel_entry = next(entry for entry in dist.files or () if entry.name == "WHEEL")
    wheel_path = dist.locate_file(wheel_entry)
    wheel = wheel_path.read_bytes()
    old_tag = b"Tag: py3-none-manylinux2014_sbsa"
    if [line for line in wheel.splitlines() if line.startswith(b"Tag:")] != [old_tag]:
        return

    library = dist.locate_file("nvidia/cusparselt/lib/libcusparseLt.so.0")
    with library.open("rb") as stream:
        header = stream.read(20)
    if not header.startswith(b"\x7fELF\x02\x01") or int.from_bytes(header[18:20], "little") != 183:
        raise RuntimeError("Expected an AArch64 cuSPARSELt shared library")

    repaired = wheel.replace(old_tag, b"Tag: py3-none-manylinux2014_aarch64", 1)
    digest = b2a_base64(hashlib.sha256(repaired).digest(), newline=False).decode()
    digest = digest.rstrip("=").replace("+", "-").replace("/", "_")
    record = wheel_path.with_name("RECORD")
    with record.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    [wheel_row] = [row for row in rows if row[0] == wheel_entry.as_posix()]
    wheel_row[1:] = [f"sha256={digest}", str(len(repaired))]
    wheel_path.write_bytes(repaired)
    with record.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)
    print("Corrected cuSPARSELt 0.8.1 wheel metadata for AArch64")


if __name__ == "__main__":
    repair_cusparselt_wheel()
