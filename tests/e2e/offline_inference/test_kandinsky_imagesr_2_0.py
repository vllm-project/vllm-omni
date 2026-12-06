# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Compare offline ImageSR at every supported scale to the vendor reference."""

from contextlib import closing

import pytest

from tests.e2e.kandinsky_imagesr_reference import CREATIVITY, MODEL_PATH, UPSCALE_FACTORS, make_imagesr_input
from tests.e2e.kandinsky_imagesr_reference import imagesr_reference as _imagesr_reference
from tests.helpers.mark import hardware_test
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

imagesr_reference = _imagesr_reference

pytestmark = [
    pytest.mark.skipif(not MODEL_PATH, reason="Set KANDINSKY_IMAGESR_MODEL_PATH to run."),
    pytest.mark.core_model,
    pytest.mark.advanced_model,
    pytest.mark.diffusion,
]


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_imagesr_offline_vendor_parity(imagesr_reference: dict[int, bytes], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    image = make_imagesr_input()
    with closing(Omni(model=MODEL_PATH, dtype="bfloat16", enforce_eager=True, max_num_seqs=1)) as omni:
        for factor in UPSCALE_FACTORS:
            outputs = omni.generate(
                {"prompt": "", "multi_modal_data": {"image": image}},
                OmniDiffusionSamplingParams(extra_args={"upscale_factor": factor, "creativity": CREATIVITY}),
                use_tqdm=False,
            )
            assert len(outputs) == 1
            assert len(outputs[0].images) == 1
            output = outputs[0].images[0]
            assert output.size == (image.width * factor, image.height * factor)
            assert output.convert("RGB").tobytes() == imagesr_reference[factor], f"Pixel mismatch at {factor}x"
