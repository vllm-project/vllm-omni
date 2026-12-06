# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load opt-in experiment observation in spawned serving processes."""

import importlib.abc
import importlib.machinery
import os
import sys

TARGETS = {
    "vllm_omni.engine.duplex.session.runner",
    "vllm_omni.engine.duplex.session.memory_runtime",
    "vllm_omni.model_executor.models.qwen3_omni.duplex.history_runtime",
    "vllm_omni.model_executor.models.qwen3_omni.duplex.plugin",
}


class HistoryObserverFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return spec
        original = spec.loader.exec_module

        def execute(module):
            original(module)
            from history_observer import install

            install(fullname, module)

        spec.loader.exec_module = execute
        return spec


if os.environ.get("QWEN_HISTORY_OBSERVATION_DIR"):
    sys.meta_path.insert(0, HistoryObserverFinder())
