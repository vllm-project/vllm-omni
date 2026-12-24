# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The CUDA runtime gate must verify release wheel build commits."""

import importlib
import runpy
import sys
from itertools import takewhile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".buildkite/cuda/scripts/check_vllm_runtime.py"
DOCKERFILE = ROOT / "docker/Dockerfile.ci"
CUDNN_REQUIREMENTS = ROOT / "requirements/cudnn-runtime.txt"
VERSION_PREFIX = "ARG VLLM_VERSION="
COMMIT_PREFIX = "ARG VLLM_PRECOMPILED_WHEEL_COMMIT="
HEX = set("0123456789abcdef")


def _dockerfile_arg(prefix: str) -> str:
    """Return the value of the single Dockerfile.ci line starting with exactly ``prefix``."""
    values = [line[len(prefix) :] for line in DOCKERFILE.read_text().splitlines() if line.startswith(prefix)]
    assert len(values) == 1, f"Expected exactly one {prefix!r} line in {DOCKERFILE}, found {values}"
    return values[0]


def _pinned_vllm() -> tuple[str, str]:
    """Read the pinned vLLM (version, sha) from the two ARG lines the runtime gate reads."""
    version = _dockerfile_arg(VERSION_PREFIX)
    sha = _dockerfile_arg(COMMIT_PREFIX)
    assert version and not any(char.isspace() for char in version), f"Malformed vLLM version pin: {version!r}"
    # The runtime gate only accepts a full 40-character lowercase hex commit.
    assert len(sha) == 40 and set(sha) <= HEX, f"vLLM commit pin must be 40 lowercase hex chars: {sha!r}"
    return version, sha


def _pinned_cudnn() -> int:
    """Read the pinned cuDNN from the requirements file as torch reports it (9.25.1 -> 92501)."""
    lines = [line.strip() for line in CUDNN_REQUIREMENTS.read_text().splitlines()]
    pins = [line for line in lines if line and not line.startswith("#") and "==" in line]
    assert len(pins) == 1, f"Expected exactly one cuDNN pin, found {pins}"
    major, minor, patch = (int(part) for part in pins[0].split("==", 1)[1].split()[0].split(".")[:3])
    return major * 10000 + minor * 100 + patch


VERSION, SHA = _pinned_vllm()
CUDNN = _pinned_cudnn()
# Every digit differs, so no prefix of WRONG_SHA can match the pinned build.
WRONG_SHA = "".join(format(15 - int(digit, 16), "x") for digit in SHA)
GOOD = f"g{SHA[:9]}"
BASE = "".join(takewhile(lambda char: char.isdigit() or char == ".", VERSION)).rstrip(".")
# Package versions another build of the same commit could advertise; the
# pinned one (an RC or the final release) is the only accepted variant.
WRONG_VERSIONS = [
    version
    for version in (
        BASE,
        f"{BASE}rc0",
        f"{BASE}rc1",
        f"{BASE}rc2",
        f"{BASE}rc3",
        f"{BASE}.dev1+{GOOD}",
        f"{BASE}.post1",
    )
    if version != VERSION
]
PREAMBLE = "# Private runtime pin\n\n"

COMMIT_ERROR = (AssertionError, r"Expected vLLM (?!version)")
VERSION_ERROR = (AssertionError, r"Expected vLLM version")
CUDNN_ERROR = (AssertionError, r"Expected cuDNN")
ABI_ERROR = (ImportError, r"undefined symbol:.*c10_cuda_check_implementation")


def _case(case_id, expected, *, commit=GOOD, version=VERSION, cudnn=CUDNN, preamble="", abi=False):
    return pytest.param(commit, abi, version, cudnn, preamble, expected, id=case_id)


@pytest.mark.parametrize(
    "commit,lmcache_abi_error,version,cudnn,cudnn_preamble,expected",
    [
        _case("accepted-9-char", None),
        _case("accepted-8-char", None, commit=f"g{SHA[:8]}"),
        _case("accepted-cudnn-preamble", None, preamble=PREAMBLE),
        *(_case(f"wrong-version-{version}", VERSION_ERROR, version=version) for version in WRONG_VERSIONS),
        _case("wrong-version-first", VERSION_ERROR, version=WRONG_VERSIONS[0], cudnn=CUDNN + 1, abi=True),
        _case("wrong-sha-same-version", COMMIT_ERROR, commit=f"g{WRONG_SHA[:9]}"),
        _case("short-7-char-prefix", COMMIT_ERROR, commit=f"g{SHA[:7]}"),
        _case("missing-commit", COMMIT_ERROR, commit=None),
        _case("malformed-commit", COMMIT_ERROR, commit="unknown"),
        _case("wrong-sha-first", COMMIT_ERROR, commit=f"g{WRONG_SHA[:9]}", cudnn=CUDNN + 1, abi=True),
        _case("wrong-sha-wrong-version", COMMIT_ERROR, commit=f"g{WRONG_SHA[:9]}", version=WRONG_VERSIONS[0]),
        _case("cudnn-mismatch", CUDNN_ERROR, cudnn=CUDNN + 1),
        _case("cudnn-mismatch-preamble", CUDNN_ERROR, cudnn=CUDNN + 1, preamble=PREAMBLE),
        _case("cudnn-mismatch-before-abi", CUDNN_ERROR, cudnn=CUDNN + 1, abi=True),
        _case("lmcache-abi", ABI_ERROR, abi=True),
        _case("lmcache-abi-preamble", ABI_ERROR, preamble=PREAMBLE, abi=True),
    ],
)
def test_release_wheel_commit_check(monkeypatch, commit, lmcache_abi_error, version, cudnn, cudnn_preamble, expected):
    # Source and package identities are independent: RC and final wheels can
    # share a commit, and a different build can advertise the final version.
    if cudnn_preamble:
        original_read_text = Path.read_text

        def read_text(path, *args, **kwargs):
            text = original_read_text(path, *args, **kwargs)
            return cudnn_preamble + text if path.name == "cudnn-runtime.txt" else text

        monkeypatch.setattr(Path, "read_text", read_text)
    fake_vllm = ModuleType("vllm")
    vars(fake_vllm)["__version__"] = version
    fake_version = ModuleType("vllm._version")
    vars(fake_version)["__commit_id__"] = commit
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm._version", fake_version)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            __version__="2.14.0",
            version=SimpleNamespace(cuda="13.0"),
            backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: cudnn)),
            cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "test GPU"),
        ),
    )
    for name in ("flashinfer", "vllm._C_stable_libtorch", "lmcache.cuda_ops"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    if lmcache_abi_error:
        original_import = importlib.import_module

        def import_module(name: str) -> ModuleType:
            if name == "lmcache.cuda_ops":
                raise ImportError("undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb")
            return original_import(name)

        monkeypatch.setattr(importlib, "import_module", import_module)
    main = runpy.run_path(str(SCRIPT))["main"]
    if expected is None:
        main()
    else:
        error, message = expected
        with pytest.raises(error, match=message):
            main()


@pytest.mark.parametrize(
    "version,commit,expected_error",
    [
        ("0.35.0", "g4cc0dd4cb", None),
        ("0.35.0rc3", "g4cc0dd4cb", "Expected vLLM version"),
        ("0.35.0", "gdeadbeef0", "Expected vLLM"),
    ],
)
def test_benchmark_client_checks_identity_and_imports_without_cuda(monkeypatch, version, commit, expected_error):
    fake_vllm = ModuleType("vllm")
    vars(fake_vllm)["__version__"] = version
    fake_version = ModuleType("vllm._version")
    vars(fake_version)["__commit_id__"] = commit
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm._version", fake_version)
    # Accessing the default gate's GPU or cuDNN APIs would fail on this object.
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    imported = []
    # vLLM 0.34: public package re-exports CustomDataset; pd lives on the submodule.
    expected_modules = [
        "vllm_omni.benchmarks.patch.patch",
        "tests.dfx.perf.scripts.run_benchmark",
        "pandas",
        "vllm.benchmarks.datasets",
        "vllm.benchmarks.datasets.datasets",
    ]

    def import_module(name):
        assert name in expected_modules
        imported.append(name)
        module = ModuleType(name)
        if name == "pandas":
            module.read_json = lambda *_args, **_kwargs: None
        if name == "vllm.benchmarks.datasets":
            module.CustomDataset = type("CustomDataset", (), {})
        if name == "vllm.benchmarks.datasets.datasets":
            module.pd = SimpleNamespace(read_json=lambda *_args, **_kwargs: None)
        return module

    monkeypatch.setattr(importlib, "import_module", import_module)
    main = runpy.run_path(str(SCRIPT))["main"]
    if expected_error:
        with pytest.raises(AssertionError, match=expected_error):
            main(benchmark_client=True)
        assert imported == []
    else:
        main(benchmark_client=True)
        assert imported == expected_modules


def test_benchmark_client_fails_when_client_import_is_incompatible(monkeypatch):
    fake_vllm = ModuleType("vllm")
    vars(fake_vllm)["__version__"] = "0.35.0"
    fake_version = ModuleType("vllm._version")
    vars(fake_version)["__commit_id__"] = "g4cc0dd4cb"
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm._version", fake_version)
    monkeypatch.setattr(sys, "path", sys.path.copy())

    def import_module(name):
        raise ImportError(f"benchmark API unavailable: {name}")

    monkeypatch.setattr(importlib, "import_module", import_module)
    main = runpy.run_path(str(SCRIPT))["main"]
    with pytest.raises(ImportError, match="benchmark API unavailable"):
        main(benchmark_client=True)


def _install_benchmark_client_identity(monkeypatch) -> None:
    fake_vllm = ModuleType("vllm")
    vars(fake_vllm)["__version__"] = "0.35.0"
    fake_version = ModuleType("vllm._version")
    vars(fake_version)["__commit_id__"] = "g4cc0dd4cb"
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm._version", fake_version)
    monkeypatch.setattr(sys, "path", sys.path.copy())


def test_benchmark_client_fails_when_pandas_is_missing(monkeypatch):
    _install_benchmark_client_identity(monkeypatch)

    def import_module(name):
        if name == "pandas":
            raise ModuleNotFoundError("No module named 'pandas'")
        return ModuleType(name)

    monkeypatch.setattr(importlib, "import_module", import_module)
    main = runpy.run_path(str(SCRIPT))["main"]
    with pytest.raises(ImportError, match=r"Please install vllm\[bench\] for bench support"):
        main(benchmark_client=True)


def test_benchmark_client_fails_when_custom_dataset_pandas_is_a_placeholder(monkeypatch):
    _install_benchmark_client_identity(monkeypatch)

    class _Placeholder:
        def __getattr__(self, key):
            raise ImportError("Please install vllm[bench] for bench support")

    def import_module(name):
        module = ModuleType(name)
        if name == "pandas":
            module.read_json = lambda *_args, **_kwargs: None
        if name == "vllm.benchmarks.datasets":
            module.CustomDataset = type("CustomDataset", (), {})
            # A usable binding on the public package still leaves the
            # implementation module's placeholder as the bench failure.
            module.pd = SimpleNamespace(read_json=lambda *_args, **_kwargs: None)
        if name == "vllm.benchmarks.datasets.datasets":
            module.pd = _Placeholder()
        return module

    monkeypatch.setattr(importlib, "import_module", import_module)
    main = runpy.run_path(str(SCRIPT))["main"]
    with pytest.raises(ImportError, match=r"Please install vllm\[bench\] for bench support"):
        main(benchmark_client=True)
