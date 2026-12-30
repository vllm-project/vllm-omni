# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Guard the lazy import of the optional Mooncake connectors.

An eager re-export in ``vllm_omni.distributed.omni_connectors`` used to load
the native KV connector in every process that imported ``vllm_omni``,
including the subprocesses that vLLM uses to inspect model architectures.
vLLM can also probe the optional Mooncake EP backend for CUDA fused MoE.
That independent probe must not load the KV connector.
"""

import subprocess
import sys
import textwrap

import pytest

import vllm_omni.distributed as distributed
from vllm_omni.distributed import omni_connectors
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_LAZY_NAMES = (
    "MooncakeConnector",
    "MooncakeStoreConnector",
    "MooncakeTransferEngineConnector",
)


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=600,
    )


@pytest.mark.parametrize("module_name", ["vllm_omni", "vllm_omni.distributed"])
def test_import_keeps_mooncake_connectors_lazy(module_name):
    # NPU startup deliberately preloads the store before the vLLM patch chain
    # to avoid the libmooncake_py.so dlopen conflict.  Those two modules are the
    # only allowed imports; the connector wrappers themselves must stay lazy.
    preloaded = repr({"mooncake.store", "mooncake._store"}) if current_omni_platform.is_npu() else "set()"
    proc = _run(
        f"""
        import importlib
        import sys

        ep_probe = {{"mooncake", "mooncake._ep", "mooncake.ep"}}
        preloaded = {preloaded}
        connector_modules = (".mooncake_store_connector", ".mooncake_transfer_engine_connector")
        attempted_imports = []

        def is_connector(name):
            return name.endswith(connector_modules) or (
                name.startswith("mooncake.") and name not in ep_probe
            )

        class WatchConnectorImports:
            def find_spec(self, fullname, path=None, target=None):
                if is_connector(fullname):
                    attempted_imports.append(fullname)

        sys.meta_path.insert(0, WatchConnectorImports())
        importlib.import_module({module_name!r})
        attempted_imports = [name for name in attempted_imports if name not in preloaded]
        leaked = [name for name in sys.modules if is_connector(name) and name not in preloaded]
        assert not attempted_imports and not leaked, (
            f"importing {module_name} attempted Mooncake connectors {{attempted_imports}} and loaded {{leaked}}"
        )
        print("OK")
        """
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_mooncake_connector_alias_still_resolves():
    proc = _run(
        """
        from vllm_omni.distributed import MooncakeConnector, MooncakeStoreConnector

        assert MooncakeConnector is MooncakeStoreConnector
        print("OK")
        """
    )
    if proc.returncode < 0 or proc.returncode == 134:
        pytest.skip(f"native mooncake build aborts on import here (rc={proc.returncode})")
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_accessing_a_connector_does_import_its_module():
    """Negative control: the leak assertion above is not vacuous.

    Accessing a lazy name must pull its module into ``sys.modules``, so a
    regression that re-adds an eager import would show up in the leak list even
    where ``mooncake`` itself is not installed (its own modules swallow the
    ``ImportError`` and degrade to ``None``).
    """
    proc = _run(
        """
        import sys

        from vllm_omni.distributed import MooncakeStoreConnector

        name = "vllm_omni.distributed.omni_connectors.connectors.mooncake_store_connector"
        assert name in sys.modules, f"{MooncakeStoreConnector!r} did not import {name}"
        print("OK")
        """
    )
    if proc.returncode < 0 or proc.returncode == 134:
        pytest.skip(f"native mooncake build aborts on import here (rc={proc.returncode})")
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_dir_lists_lazy_mooncake_names():
    for name in _LAZY_NAMES:
        assert name in dir(distributed), f"{name} missing from dir(vllm_omni.distributed)"
        assert name in dir(omni_connectors), f"{name} missing from dir(vllm_omni.distributed.omni_connectors)"
