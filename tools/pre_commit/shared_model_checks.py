# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Callable, Iterable

from git_baseline import check_new_findings

_SHARED_MODELS = ("vllm_omni/model_executor/models/", "vllm_omni/diffusion/models/")


def check_shared_models(
    paths: Iterable[str],
    findings: Callable[[str, bytes], Iterable[tuple[int, str, str]]],
) -> int:
    def shared_findings(path: str, source: bytes) -> Iterable[tuple[int, str, str]]:
        return findings(path, source) if path.startswith(_SHARED_MODELS) else ()

    return check_new_findings((path for path in paths if path.startswith(_SHARED_MODELS)), shared_findings)
