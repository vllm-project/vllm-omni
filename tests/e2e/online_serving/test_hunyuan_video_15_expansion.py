# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Tests of common diffusion feature combinations in online serving mode
for HunyuanVideo-1.5-T2V (480p).

Coverage (pytest grade ``slow`` on every row; hardware marks stay):
- Default single-card deployment (H100, B200, MI325, or Ascend A2)
- CPU offloading (1 H100 or Ascend A2)
- CacheDiT + Layerwise CPU offloading (1 H100, B200, MI325, or Ascend A2)
- CacheDiT + TP=2 + VAE patch parallel=2 (2 H100s, B200s, MI325s, or Ascend A2s)

CUDA weekly E2E runs these rows at ``--run-level=full_model``. That level
loads real weights: it strips ``load_format: dummy`` and does not swap in a
tiny model, the same weight path as ``advanced_model``. ``--run-level`` does
not select tests. The ``cards_1`` rows share one H100 job; the ``cards_2``
row has its own H100 job. NPU nightly still collects every row via
``-m "npu and A2"``. AMD nightly still collects the default, CacheDiT
layerwise, and TP2/VAE2 rows on the existing MI300 jobs. Accuracy stays in
``tests/e2e/accuracy/hunyuanvideo15_{t2v,i2v}/``.

From ``tests/``::

    pytest -s -v e2e/online_serving/test_hunyuan_video_15_expansion.py -m "slow and cuda and diffusion and cards_1" --run-level=full_model
    pytest -s -v e2e/online_serving/test_hunyuan_video_15_expansion.py -m "slow and cuda and diffusion and cards_2" --run-level=full_model
"""

import pytest

from tests.helpers.mark import hardware_marks, hardware_test
from tests.helpers.runtime import OmniServer, OmniServerParams, OnlineOmniClient
from tests.helpers.stage_config import get_deploy_config_path

pytestmark = [pytest.mark.diffusion]

PROMPT = "A cat walking across a sunlit garden, cinematic lighting, slow motion."
NEGATIVE_PROMPT = "low quality, blurry, distorted"

MODEL = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"
DEPLOY_CONFIG = get_deploy_config_path("hunyuan_video_15.yaml")


@pytest.fixture(scope="module", autouse=True)
def _isolated_server_storage(tmp_path_factory):
    # Generated videos are saved through ``STORAGE_MANAGER``. The default
    # /tmp/storage may belong to another user on shared hosts, turning every
    # /v1/videos status poll into a 500. Set this before the module-scoped
    # ``omni_server`` subprocess starts (autouse fixtures of the same scope
    # instantiate first); mirrors tests/dfx/reliability/invalid_param_test/conftest.py.
    directory = tmp_path_factory.mktemp("hunyuan-video-storage")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_OMNI_SERVER_STORAGE__PATH", str(directory))
        yield directory


DEFAULT_TEST_PARAMS = [
    pytest.param(
        OmniServerParams(model=MODEL, stage_config_path=DEPLOY_CONFIG),
        id="default",
    )
]


def _get_diffusion_feature_cases(model: str):
    """Return diffusion feature cases for HunyuanVideo-1.5.

    Designed for up to two accelerators per issue #1832.
    Every row is ``slow`` (CUDA weekly E2E). Hardware marks are unchanged.
    """
    return [
        # (1 accelerator) CPU offload
        pytest.param(
            OmniServerParams(
                model=model,
                server_args=[
                    "--enable-cpu-offload",
                ],
            ),
            id="single_card_cpu_offload",
            marks=[
                *hardware_marks(res={"cuda": "H100", "npu": "A2", "rocm": "MI325"}),
                pytest.mark.slow,
            ],
        ),
        # (1 accelerator) CacheDiT + Layerwise CPU offloading
        pytest.param(
            OmniServerParams(
                model=model,
                server_args=[
                    "--cache-backend",
                    "cache_dit",
                    "--enable-layerwise-offload",
                ],
            ),
            id="single_card_cachedit_layerwise",
            marks=[
                *hardware_marks(res={"cuda": ["H100", "B200"], "npu": "A2", "rocm": "MI325"}),
                pytest.mark.slow,
            ],
        ),
        # (2 accelerators) CacheDiT + TP=2 + VAE patch parallel=2
        pytest.param(
            OmniServerParams(
                model=model,
                server_args=[
                    "--cache-backend",
                    "cache_dit",
                    "--tensor-parallel-size",
                    "2",
                    "--vae-patch-parallel-size",
                    "2",
                    "--vae-use-tiling",
                ],
            ),
            id="parallel_cachedit_tp2_vae2",
            marks=[
                *hardware_marks(res={"cuda": ["H100", "B200"], "npu": "A2", "rocm": "MI325"}, num_cards=2),
                pytest.mark.slow,
            ],
        ),
    ]


def _run_hunyuan_video_15_t2v(
    omni_server: OmniServer,
    online_client: OnlineOmniClient,
) -> None:
    form_data = {
        "prompt": PROMPT,
        "negative_prompt": NEGATIVE_PROMPT,
        "height": 480,
        "width": 640,
        "num_frames": 5,
        "num_inference_steps": 2,
        "guidance_scale": 6.0,
        "seed": 42,
    }

    request_config = {
        "model": omni_server.model,
        "form_data": form_data,
    }

    online_client.send_video_diffusion_request(request_config)


@hardware_test(
    res={"cuda": ["H100", "B200"], "npu": "A2", "rocm": "MI325"},
    num_cards=1,
)
@pytest.mark.slow
@pytest.mark.parametrize("omni_server", DEFAULT_TEST_PARAMS, indirect=True)
def test_hunyuan_video_15_t2v_default(
    omni_server: OmniServer,
    online_client: OnlineOmniClient,
) -> None:
    """Generate a short video with the shared default GPU, ROCm, or NPU configuration."""
    _run_hunyuan_video_15_t2v(omni_server, online_client)


@pytest.mark.parametrize(
    "omni_server",
    _get_diffusion_feature_cases(MODEL),
    indirect=True,
)
def test_hunyuan_video_15_t2v_features(
    omni_server: OmniServer,
    online_client: OnlineOmniClient,
) -> None:
    """Exercise shared diffusion features for HunyuanVideo-1.5-T2V."""
    _run_hunyuan_video_15_t2v(omni_server, online_client)
