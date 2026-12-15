# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest
import yaml
from vllm import SamplingParams
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.request import Request, RequestStatus

from vllm_omni.config.stage_config import merge_sampling_constraints
from vllm_omni.model_executor.models.breeze_tts_2.pipeline import BREEZE_TTS_2_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def talker_sampling_params():
    deploy_path = Path(__file__).parents[3] / "vllm_omni" / "deploy" / "breeze_tts_2.yaml"
    deploy = yaml.safe_load(deploy_path.read_text(encoding="utf-8"))
    params = SamplingParams(
        **merge_sampling_constraints(
            deploy["stages"][0]["default_sampling_params"],
            BREEZE_TTS_2_PIPELINE.stages[0].sampling_constraints,
        )
    )
    # Mirror the input processor: Breeze's text tokenizer uses EOS 1,
    # which is also an ordinary token in the generated codec vocabulary.
    params.update_from_generation_config({"eos_token_id": [1]}, eos_token_id=1)
    return params


@pytest.mark.parametrize("codec_token, should_stop", [(0, False), (1, False), (2047, False), (2051, True)])
def test_scheduler_stops_only_on_codec_eos(talker_sampling_params, codec_token, should_stop):
    request = Request(
        request_id="breeze-eos-test",
        prompt_token_ids=[7, 8, 9],
        sampling_params=talker_sampling_params,
        pooling_params=None,
    )
    request.append_output_token_ids([42, codec_token])
    request.status = RequestStatus.RUNNING

    assert check_stop(request, max_model_len=4096) is should_stop
    if should_stop:
        assert request.status == RequestStatus.FINISHED_STOPPED
        assert request.stop_reason == 2051
    else:
        assert request.status == RequestStatus.RUNNING


def test_pipeline_disallows_minimum_tokens_that_mask_selected_codec_ids():
    params = merge_sampling_constraints({"min_tokens": 10}, BREEZE_TTS_2_PIPELINE.stages[0].sampling_constraints)
    assert params["min_tokens"] == 0
