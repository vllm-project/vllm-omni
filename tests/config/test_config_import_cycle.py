# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Guard the NPU pytest circular import through DiffusionOutput."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
REPO_ROOT = Path(__file__).resolve().parents[2]


def _top_level_import_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    return modules


def _assert_isolated_import_succeeds(script: str, *, timeout: int = 120) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_config_package_does_not_eagerly_import_pipeline_registry() -> None:
    imported = _top_level_import_modules(REPO_ROOT / "vllm_omni" / "config" / "__init__.py")
    assert "vllm_omni.config.config_factory" not in imported
    assert "vllm_omni.config.pipeline_registry" not in imported


def test_config_package_lazy_exports_still_resolve() -> None:
    from vllm_omni.config import StageConfigFactory, register_pipeline
    from vllm_omni.config.config_factory import StageConfigFactory as DirectStageConfigFactory
    from vllm_omni.config.pipeline_registry import register_pipeline as direct_register_pipeline

    assert StageConfigFactory is DirectStageConfigFactory
    assert register_pipeline is direct_register_pipeline


def test_minicpmo_code2wav_patch_during_platform_bootstrap() -> None:
    """Exercise the NPU Code2Wav import order without Ascend hardware.

    NPUOmniPlatform applies this patch while vllm_omni.patch is still importing
    mrope. Importing the handoff serializer at that point re-enters the config
    and scheduler packages through the partially initialized SHM connector.
    """
    _assert_isolated_import_succeeds(
        """
import sys

import pytest
import vllm.utils.import_utils as import_utils

original_resolve = import_utils.resolve_obj_by_qualname


def resolve_with_code2wav_patch(qualname):
    if qualname.startswith("vllm_omni.platforms."):
        from vllm_omni.platforms.npu.models.minicpmo_4_5_code2wav import (
            apply_minicpmo_4_5_code2wav_patch,
        )

        apply_minicpmo_4_5_code2wav_patch()
        return original_resolve("vllm_omni.platforms.interface.UnspecifiedOmniPlatform")
    return original_resolve(qualname)


assert "vllm_omni" not in sys.modules
with pytest.MonkeyPatch.context() as patch:
    patch.setattr(import_utils, "resolve_obj_by_qualname", resolve_with_code2wav_patch)
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES

from vllm_omni.platforms.npu.models import minicpmo_4_5_code2wav as npu_patch

assert npu_patch._PATCHED
assert OMNI_PIPELINES
"""
    )


def test_npu_platform_defers_minimax_h3_encoder_patch() -> None:
    src = (REPO_ROOT / "vllm_omni" / "platforms" / "npu" / "platform.py").read_text(encoding="utf-8")
    init_start = src.index("def __init__(self) -> None:")
    runtime_start = src.index("def init_diffusion_model_runner_runtime")
    init_src = src[init_start:runtime_start]
    runtime_src = src[runtime_start:]
    assert "apply_minimax_h3_qwen3vl_patch" not in init_src
    assert "apply_minimax_h3_qwen3vl_patch" in runtime_src
    assert "apply_minimax_h3_qwen3vl_sdpa_patch" not in init_src
    assert "apply_minimax_h3_qwen3vl_sdpa_patch" in runtime_src
    assert "apply_minimax_h3_qwen3vl_swiglu_patch" in runtime_src


def test_lora_config_import_does_not_load_pipeline_registry() -> None:
    """Import LoRAConfig and diffusion.data in a fresh interpreter.

    The NPU failure was ``data.py`` importing LoRAConfig while still loading,
    then ``vllm_omni.config`` re-entering ``pipeline_registry`` → PI0 →
    DiffusionOutput. This child process must not preload those exports.
    """
    _assert_isolated_import_succeeds(
        """
import sys

from vllm_omni.config.lora import LoRAConfig

if "vllm_omni.config.pipeline_registry" in sys.modules:
    raise SystemExit("LoRAConfig import loaded pipeline_registry")
if "vllm_omni.diffusion.models.pi.pi0.pipeline_pi0" in sys.modules:
    raise SystemExit("LoRAConfig import loaded PI0_PIPELINE")

from vllm_omni.diffusion.data import DiffusionOutput

if DiffusionOutput is None or LoRAConfig is None:
    raise SystemExit("expected LoRAConfig and DiffusionOutput")
"""
    )


def test_pipeline_registry_does_not_import_pi0_runtime() -> None:
    """Resolving the pi0 topology must not import its runtime pipeline.

    ``pipeline_pi0`` imports ``diffusion.data``. Importing it while
    ``diffusion.data`` is only partially initialized closes the Ascend plugin's
    circular-import loop, so the registry must depend only on a lightweight
    pipeline-config module.
    """
    _assert_isolated_import_succeeds(
        """
import sys

from vllm_omni.config.pipeline_registry import resolve_pipeline_config

if "vllm_omni.diffusion.models.pi.pi0.pipeline_pi0" in sys.modules:
    raise SystemExit("pipeline_registry imported the pi0 runtime pipeline")

pipeline = resolve_pipeline_config("pi0")
if pipeline is None or pipeline.model_type != "pi0":
    raise SystemExit("expected the registered pi0 pipeline config")
"""
    )


def test_pipeline_registry_imports_without_pyav() -> None:
    """Building stage config must not require PyAV.

    The registry imports Physis pipeline configs. Those packages must not
    re-export the runtime pipelines, which load MiniMax-H3 and then ``av``.
    Non-video ``AsyncOmni`` users hit this on every engine import.
    See https://github.com/vllm-project/vllm-omni/issues/9939.
    """
    _assert_isolated_import_succeeds(
        """
import sys

sys.modules["av"] = None

from vllm_omni.config.pipeline_registry import resolve_pipeline_config

for model_type in ("physis_h3", "physis_ltx", "physis_wan"):
    pipeline = resolve_pipeline_config(model_type)
    if pipeline is None or pipeline.model_type != model_type:
        raise SystemExit(f"expected the registered {model_type} pipeline config")

eager = (
    "vllm_omni.diffusion.models.physis.h3.pipeline_physis_h3",
    "vllm_omni.diffusion.models.physis.ltx.pipeline_physis_ltx",
    "vllm_omni.diffusion.utils.media_utils",
)
loaded = [name for name in eager if name in sys.modules]
if loaded:
    raise SystemExit("pipeline registry eagerly imported " + ", ".join(loaded))

import vllm_omni

if vllm_omni.AsyncOmni is None:
    raise SystemExit("expected AsyncOmni")
""",
        timeout=180,
    )


def test_duplex_encode_audio_without_pyav() -> None:
    """First DuplexOmni encode_audio call must not require PyAV.

    ``encode_audio`` only needs the pure-audio helpers from
    ``audio_utils_mixin``, but importing that module used to execute
    ``entrypoints.openai.__init__``, which eagerly imported ``api_server``
    -> ``serving_video`` -> ``media_utils`` -> ``av``. The first call in
    a process without PyAV therefore failed and silently dropped the
    first audio chunk. See
    https://github.com/vllm-project/vllm-omni/issues/11879.
    """
    _assert_isolated_import_succeeds(
        """
import sys

sys.modules["av"] = None

import numpy as np

from vllm_omni.entrypoints.duplex.audio_encoding import encode_audio

samples = np.zeros(2400, dtype=np.float32)
encoded = encode_audio(samples, 24000, "pcm", None)
if not isinstance(encoded, str) or not encoded:
    raise SystemExit(
        "expected encode_audio to return base64 on first call without PyAV"
    )

if "vllm_omni.diffusion.utils.media_utils" in sys.modules:
    raise SystemExit("encode_audio eagerly imported media_utils (PyAV)")
""",
        timeout=180,
    )


def test_openai_package_lazy_exports_still_resolve() -> None:
    """``entrypoints.openai`` re-exports must resolve after lazy loading.

    The package ``__init__`` no longer eagerly imports ``api_server`` /
    ``serving_chat`` (see #11879); the names must still resolve to the
    same objects as direct submodule imports.
    """
    _assert_isolated_import_succeeds(
        """
from vllm_omni.entrypoints.openai import (
    OmniOpenAIServingChat,
    build_async_omni,
    omni_init_app_state,
    omni_run_server,
)
from vllm_omni.entrypoints.openai.api_server import (
    build_async_omni as direct_build_async_omni,
)
from vllm_omni.entrypoints.openai.api_server import (
    omni_init_app_state as direct_omni_init_app_state,
)
from vllm_omni.entrypoints.openai.api_server import (
    omni_run_server as direct_omni_run_server,
)
from vllm_omni.entrypoints.openai.serving_chat import (
    OmniOpenAIServingChat as DirectOmniOpenAIServingChat,
)

if omni_run_server is not direct_omni_run_server:
    raise SystemExit("omni_run_server did not resolve to api_server export")
if build_async_omni is not direct_build_async_omni:
    raise SystemExit("build_async_omni did not resolve to api_server export")
if omni_init_app_state is not direct_omni_init_app_state:
    raise SystemExit("omni_init_app_state did not resolve to api_server export")
if OmniOpenAIServingChat is not DirectOmniOpenAIServingChat:
    raise SystemExit("OmniOpenAIServingChat did not resolve to serving_chat export")
""",
        timeout=180,
    )
