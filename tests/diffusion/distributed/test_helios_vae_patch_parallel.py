# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Helios VAE patch-parallel decode correctness test.

Compares ``vae_patch_parallel_size=1`` against ``vae_patch_parallel_size=2``
on a TP=2 Helios run with tiling enabled.  Both runs use the same weights,
seed and prompt, so only the VAE tile distribution differs; every decoded
frame must match within the FLUX.2 VAE-PP tolerances (mean 3e-2, p99 1e-1).
"""

import os
from pathlib import Path

import numpy as np
import pytest

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniRunner
from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.platforms import current_omni_platform

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

MODEL = os.environ.get("VLLM_TEST_HELIOS_MODEL", "BestWishYsh/Helios-Distilled")
PROMPT = "A serene lakeside sunrise with mist over the water."
WIDTH = 640
HEIGHT = 384
FPS = 16
NUM_FRAMES = 33
NUM_INFERENCE_STEPS = 4
GUIDANCE_SCALE = 1.0
SEED = 42

# Distilled pyramid schedule used by the Helios e2e tests.
EXTRA_ARGS = {
    "is_enable_stage2": True,
    "pyramid_num_stages": 3,
    "pyramid_num_inference_steps_list": [1, 1, 1],
    "is_amplify_first_chunk": True,
}

VAE_PP_MEAN_THRESHOLD = 3e-2
VAE_PP_P99_THRESHOLD = 1e-1


def _frames_to_float_array(frames: list) -> np.ndarray:
    """PIL frames (``final_output_type == "video"``) as an (T, H, W, 3) float array."""
    arrays = [np.asarray(frame.convert("RGB"), dtype=np.float32) / 255.0 for frame in frames]
    return np.stack(arrays)


def _extract_frames(outputs) -> np.ndarray:
    first_output = outputs[0]
    assert first_output.final_output_type == "video", f"expected a video output, got {first_output.final_output_type!r}"
    if not isinstance(first_output, OmniRequestOutput):
        raise ValueError(f"Expected an OmniRequestOutput, got {type(first_output).__name__}")
    frames = first_output.images
    if not frames:
        raise ValueError("Helios returned no video frames")
    return _frames_to_float_array(frames)


def _diff_metrics(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    assert a.shape == b.shape, f"Frame sets differ: {a.shape} vs {b.shape}"
    abs_diff = np.abs(a - b)
    p99_abs_diff = float(np.quantile(abs_diff.flatten(), 0.99))
    return float(abs_diff.mean()), p99_abs_diff


def _run_helios_generate(*, tp_size: int, vae_patch_parallel_size: int) -> np.ndarray:
    current_omni_platform.empty_cache()

    with OmniRunner(
        MODEL,
        parallel_config=DiffusionParallelConfig(
            tensor_parallel_size=tp_size,
            vae_patch_parallel_size=vae_patch_parallel_size,
        ),
        vae_use_tiling=True,
    ) as runner:
        outputs = list(
            runner.omni.generate(
                {"prompt": PROMPT},
                OmniDiffusionSamplingParams(
                    height=HEIGHT,
                    width=WIDTH,
                    num_frames=NUM_FRAMES,
                    fps=FPS,
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    seed=SEED,
                    num_outputs_per_prompt=1,
                    extra_args=dict(EXTRA_ARGS),
                ),
            )
        )

    return _extract_frames(outputs)


@pytest.mark.advanced_model
@pytest.mark.diffusion
@pytest.mark.parallel
@pytest.mark.slow
@hardware_test(res={"cuda": "H100", "npu": "A3"}, num_cards=2)
def test_helios_vae_patch_parallel_decode_tp2(tmp_path: Path):
    if not current_omni_platform.is_available() or current_omni_platform.device_count() < 2:
        pytest.skip("Helios VAE patch parallel requires >= 2 devices.")

    baseline = _run_helios_generate(tp_size=2, vae_patch_parallel_size=1)
    pp2 = _run_helios_generate(tp_size=2, vae_patch_parallel_size=2)

    np.save(tmp_path / "helios_tp2_vae_pp1.npy", baseline)
    np.save(tmp_path / "helios_tp2_vae_pp2.npy", pp2)

    assert baseline.shape == pp2.shape
    assert baseline.shape[0] > 0

    mean_abs_diff, p99_abs_diff = _diff_metrics(baseline, pp2)
    print(
        "Helios VAE patch parallel decode diff (TP=2, pp=1 vs pp=2): "
        f"mean_abs_diff={mean_abs_diff:.6e}, p99_abs_diff={p99_abs_diff:.6e}; "
        f"thresholds: mean<={VAE_PP_MEAN_THRESHOLD:.6e}, p99<={VAE_PP_P99_THRESHOLD:.6e}"
    )
    assert mean_abs_diff <= VAE_PP_MEAN_THRESHOLD and p99_abs_diff <= VAE_PP_P99_THRESHOLD, (
        f"Frame diff exceeded threshold: mean_abs_diff={mean_abs_diff:.6e}, "
        f"p99_abs_diff={p99_abs_diff:.6e} "
        f"(thresholds: mean<={VAE_PP_MEAN_THRESHOLD:.6e}, p99<={VAE_PP_P99_THRESHOLD:.6e})"
    )
