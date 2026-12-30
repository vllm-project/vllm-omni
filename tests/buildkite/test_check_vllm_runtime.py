# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The CUDA runtime gate must verify release wheel build commits."""

import importlib
import importlib.util
import runpy
import subprocess
import sys
import sysconfig
import venv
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
    _mock_runtime(monkeypatch, commit, version, cudnn)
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


def _mock_runtime(monkeypatch, commit, version, cudnn):
    monkeypatch.setattr(sysconfig, "get_path", lambda name: str(ROOT))
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: importlib.util.spec_from_file_location(name, ROOT / name / "__init__.py"),
    )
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


@pytest.mark.parametrize("status", [0, 1])
def test_buildkite_checkout_uses_installed_wheel(tmp_path, status):
    checkout = tmp_path / "checkout"
    source = checkout / "vllm_omni"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("raise AssertionError('imported checkout')\n")
    env = tmp_path / "env"
    venv.EnvBuilder(with_pip=False).create(env)
    python = env / "bin/python3"
    purelib = subprocess.check_output(
        [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
    ).strip()
    package = Path(purelib) / "vllm_omni"
    package.mkdir()
    (package / "__init__.py").write_text("installed = True\n")
    result = subprocess.run(
        [
            "bash",
            "-ec",
            """
            . "$1"
            python3 -c "import vllm_omni; assert vllm_omni.installed"
            test vllm_omni -ef "$2"
            touch timings.json
            cd ..
            exit "$3"
            """,
            "test",
            SCRIPT.with_name("use_omni_wheel.sh"),
            package,
            str(status),
        ],
        cwd=checkout,
        env={"PATH": f"{python.parent}:/usr/bin:/bin", "BUILDKITE_BUILD_CHECKOUT_PATH": str(checkout)},
    )
    assert result.returncode == status
    assert (checkout / "timings.json").is_file()
    assert not source.is_symlink()
    assert "imported checkout" in (source / "__init__.py").read_text()


def test_cuda_runtime_rejects_shadowed_wheel(monkeypatch, tmp_path):
    _mock_runtime(monkeypatch, GOOD, VERSION, CUDNN)
    main = runpy.run_path(str(SCRIPT))["main"]
    other = tmp_path / "vllm_omni" / "__init__.py"
    other.parent.mkdir()
    other.touch()
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: importlib.util.spec_from_file_location(name, other))
    with pytest.raises(RuntimeError, match="from the installed wheel"):
        main()

    monkeypatch.setattr(sysconfig, "get_path", lambda name: str(tmp_path))
    with pytest.raises(RuntimeError, match="test tree shadows"):
        main()


def test_sparse_runtime_checks_each_gpu_and_required_operators(monkeypatch):
    _mock_runtime(monkeypatch, GOOD, VERSION, CUDNN)
    torch = sys.modules["torch"]
    capabilities = [(9, 0)]
    vars(torch)["accelerator"] = SimpleNamespace(device_count=lambda: len(capabilities))
    torch.cuda.get_device_capability = capabilities.__getitem__
    operator = "flashinfer.sparse.VariableBlockSparseAttentionWrapper"
    sparse = ModuleType("flashinfer.sparse")
    monkeypatch.setitem(sys.modules, "flashinfer.sparse", sparse)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--sm90-gpus", "2", "--require-callable", operator])

    with pytest.raises(AssertionError, match="at least 2 GPUs"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    capabilities.append((8, 9))
    with pytest.raises(AssertionError, match="SM90 on GPU 1"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    capabilities[1] = (9, 0)
    with pytest.raises(AttributeError, match="VariableBlockSparseAttentionWrapper"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    vars(sparse)["VariableBlockSparseAttentionWrapper"] = None
    with pytest.raises(AssertionError, match="to be callable"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    vars(sparse)["VariableBlockSparseAttentionWrapper"] = object
    runpy.run_path(str(SCRIPT), run_name="__main__")
