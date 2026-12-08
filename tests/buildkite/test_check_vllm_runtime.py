# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The CUDA runtime gate must verify release wheel build commits."""

import importlib
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SCRIPT = Path(__file__).resolve().parents[2] / ".buildkite/cuda/scripts/check_vllm_runtime.py"


@pytest.mark.parametrize(
    "commit",
    [
        "g9950ce36a",
        "g62d4bc3c7",
        "g4ba787ec9",
        "g61cbf5429",
        "gcbafc4690",
        "g4135590ff",
        "g82eb574d9",
        "gdeadbeef0",
        None,
        "g5df6",
    ],
)
@pytest.mark.parametrize("lmcache_abi_error", [False, True])
@pytest.mark.parametrize("version", ["0.34.0", "0.34.0rc3", "0.34.0.dev1+g62d4bc3c7", "0.34.0.post1"])
@pytest.mark.parametrize("cudnn,cudnn_preamble", [(92501, ""), (92400, ""), (92501, "# Private runtime pin\n\n")])
def test_release_wheel_commit_check(monkeypatch, commit, lmcache_abi_error, version, cudnn, cudnn_preamble):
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
    if commit == "g62d4bc3c7":
        if version != "0.34.0":
            with pytest.raises(AssertionError, match="Expected vLLM version"):
                main()
        elif cudnn != 92501:
            with pytest.raises(AssertionError, match="Expected cuDNN"):
                main()
        elif lmcache_abi_error:
            with pytest.raises(ImportError, match="undefined symbol:.*c10_cuda_check_implementation"):
                main()
        else:
            main()
    else:
        with pytest.raises(AssertionError, match="Expected vLLM"):
            main()


@pytest.mark.parametrize(
    "version,commit,expected_error",
    [
        ("0.34.0", "g62d4bc3c7", None),
        ("0.34.0rc3", "g62d4bc3c7", "Expected vLLM version"),
        ("0.34.0", "gdeadbeef0", "Expected vLLM"),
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
    vars(fake_vllm)["__version__"] = "0.34.0"
    fake_version = ModuleType("vllm._version")
    vars(fake_version)["__commit_id__"] = "g62d4bc3c7"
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
    vars(fake_vllm)["__version__"] = "0.34.0"
    fake_version = ModuleType("vllm._version")
    vars(fake_version)["__commit_id__"] = "g62d4bc3c7"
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
