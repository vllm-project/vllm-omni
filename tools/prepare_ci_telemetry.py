# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Validate the native target's CUDA dependency and telemetry exceptions."""

import csv
import hashlib
import importlib.metadata as metadata
import platform
import subprocess
import sys
from binascii import b2a_base64
from pathlib import Path

import regex as re
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def repair_cusparselt_wheel() -> None:
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        return

    dist = metadata.distribution("nvidia-cusparselt-cu13")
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


def check_runtime() -> None:
    """Keep pip check strict except for pinned LMCache 0.5.6 compatibility bounds."""
    pins = Path(__file__).resolve().parents[1] / "requirements/cuda-runtime.txt"
    expected = dict(line.split("==") for line in pins.read_text().splitlines() if line and not line.startswith("#"))
    if {name: metadata.version(name) for name in expected} != expected:
        raise RuntimeError("Telemetry runtime versions differ from the native target lock")
    if metadata.version("lmcache") != "0.5.6":
        raise RuntimeError(f"Expected lmcache==0.5.6, found {metadata.version('lmcache')}")
    result = subprocess.run(["uv", "pip", "check", "--python", sys.executable], capture_output=True, text=True)
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    if result.returncode == 0:
        return
    limits = {
        "numpy": Requirement("numpy<=2.2.6"),
        "opentelemetry-api": Requirement("opentelemetry-api>=1.20.0,<=1.40.0"),
        "opentelemetry-exporter-prometheus": Requirement("opentelemetry-exporter-prometheus>=0.50b0,<=0.61b0"),
    }
    actual_requires = [Requirement(raw) for raw in metadata.requires("lmcache") or ()]
    if result.returncode != 1:
        raise RuntimeError("pip check failed outside the pinned LMCache exceptions")
    if any(sum(str(req) == str(limit) for req in actual_requires) != 1 for limit in limits.values()):
        raise RuntimeError("LMCache metadata differs from the pinned target exceptions")
    waived: set[str] = set()
    base_waived: set[str] = set()
    has_nixl_cu13 = any(
        canonicalize_name(dist.metadata["Name"]) == "nixl-cu13"
        for dist in metadata.distributions()
        if dist.metadata["Name"]
    )
    for line in (result.stdout + result.stderr).splitlines():
        match = re.fullmatch(r"The package `lmcache` requires `([^`]+)`, but `([^`]+)` is installed", line)
        if match:
            req = Requirement(match[1])
            name = canonicalize_name(req.name)
            if name in limits and str(req) == str(limits[name]) and match[2] == expected[name]:
                waived.add(name)
                continue
        if re.fullmatch(
            r"The package `(?:voxcpm|vllm-omni)` requires `datasets(?:>=3,<4|==3\.3\.0)`, but `5\.2\.0` is installed",
            line,
        ):
            base_waived.add("datasets-py314")
            continue
        if re.fullmatch(
            r"The package `torch` requires `nvidia-nccl-cu13==2\.30\.7 ; sys_platform == 'linux'`, "
            r"but `2\.32\.3` is installed",
            line,
        ):
            base_waived.add("torch-nccl")
            continue
        if has_nixl_cu13 and re.fullmatch(
            r"The package `nixl` requires `nixl-cu12==[^`]+`, but it's not installed", line
        ):
            base_waived.add("nixl-cu12")
            continue
        if re.fullmatch(r"The package `lmcache` requires Python `[^`]+`, but `\S+` is installed", line):
            continue
        if re.fullmatch(
            r"Using Python \S+ environment at: .+|Checked \d+ packages? in \S+|Found \d+ incompatibilit(?:y|ies)", line
        ):
            continue
        raise RuntimeError(f"Unexpected pip check output: {line}")
    if waived != set(limits):
        raise RuntimeError(f"pip check waived {sorted(waived)}, expected {sorted(limits)}")
    print(
        f"WAIVED: LMCache 0.5.6 bounds ({sorted(waived)}) and v0.36.0 base overrides ({sorted(base_waived)}); "
        "all other pip checks remain strict"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-runtime", "--repair-cusparselt"]:
        repair_cusparselt_wheel()
    elif sys.argv[1:] != ["--check-runtime"]:
        raise RuntimeError("Expected --check-runtime [--repair-cusparselt]")
    check_runtime()
