# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The standalone CPU conditioning path must work without vLLM installed.

``wan2_2/conditioning.py`` is loaded by file precisely so it can run in
torch/Pillow/diffusers-only environments; any absolute ``vllm_omni.*``
import would run the root package initializer, which needs vLLM.  This
test enforces that contract in a subprocess with all ``vllm`` imports
blocked, regardless of what is installed in the test environment.
"""

import subprocess
import sys
from textwrap import dedent

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_CONDITIONING_PATH = "vllm_omni/diffusion/models/wan2_2/conditioning.py"

_BLOCKED_RUNNER = dedent(
    """
    import sys

    class _NoVllm:
        def find_spec(self, name, path=None, target=None):
            if name == "vllm" or name.startswith("vllm."):
                raise ModuleNotFoundError(f"No module named '{name}'", name=name)
            return None

    sys.meta_path.insert(0, _NoVllm())

    import importlib.util

    spec = importlib.util.spec_from_file_location("conditioning_under_test", sys.argv[1])
    conditioning = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = conditioning
    spec.loader.exec_module(conditioning)

    config = type("C", (), {"latents_mean": [1.0, -2.0], "latents_std": [0.5, 2.0]})()
    latents = conditioning.torch.tensor([[[1.0], [-2.0]]])  # (1, 2, 1): per-channel input
    out = conditioning.normalize_latents(latents, config, ndim=3)
    assert conditioning.torch.allclose(out, conditioning.torch.zeros_like(latents)), out
    back = conditioning.latent_stats.denormalize_latents(out, config, ndim=3)
    assert conditioning.torch.allclose(back, latents), back
    print("OK")
    """
)


def test_conditioning_importable_and_correct_without_vllm(tmp_path):
    runner = tmp_path / "no_vllm_runner.py"
    runner.write_text(_BLOCKED_RUNNER)
    result = subprocess.run(
        [sys.executable, str(runner), _CONDITIONING_PATH],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    assert result.stdout.strip().endswith("OK")
