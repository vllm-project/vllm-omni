# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.config.stage_config import DiffusionStageOperator, DiffusionStageRole
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.stage_mixin import DiffusionStageMixin
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _request_batch(*, num_requests=1, encoded=True, latents=False) -> DiffusionRequestBatch:
    requests = []
    for index in range(num_requests):
        prompt = {"prompt": f"prompt-{index}"}
        if encoded:
            prompt["prompt_embeds"] = torch.full((1, 2), float(index + 1))
        if latents:
            prompt["latents"] = torch.full((1, 2), float(index + 11))
        requests.append(
            OmniDiffusionRequest(
                request_id=f"request-{index}",
                prompt=prompt,
                sampling_params=OmniDiffusionSamplingParams(num_outputs_per_prompt=1, output_type="latent"),
            )
        )
    return DiffusionRequestBatch(requests=requests)


class _RequestOperations:
    vae: object

    def __init__(self, stage_role: DiffusionStageRole | str):
        self.stage_role = stage_role
        self.stage_durations: dict[str, float] = {}
        self.calls: list[str] = []
        self.inputs: dict[str, DiffusionRequestBatch] = {}
        self.outputs: dict[str, list[DiffusionOutput]] = {}

    def encode_batch(self, batch):
        self.calls.append("encode")
        self.inputs["encode"] = batch
        outputs = [
            DiffusionOutput(custom_output={"prompt_embeds": torch.full((1, 2), float(index + 1))})
            for index in range(batch.num_reqs)
        ]
        self.outputs["encode"] = outputs
        return outputs

    def diffuse_batch(self, batch):
        self.calls.append("diffuse")
        self.inputs["diffuse"] = batch
        outputs = []
        for prompt in batch.prompts:
            condition = DiffusionRequestBatch.get_prompt_field(prompt, "prompt_embeds")
            assert isinstance(condition, torch.Tensor)
            outputs.append(DiffusionOutput(custom_output={"latents": condition + 10}))
        self.outputs["diffuse"] = outputs
        return outputs

    def diffuse_decode_batch(self, batch):
        self.calls.append("diffuse_decode")
        return [DiffusionOutput(output=(prompt["prompt_embeds"] + 10) * 2) for prompt in batch.prompts]

    def decode_batch(self, batch):
        self.calls.append("decode")
        self.inputs["decode"] = batch
        outputs = []
        for prompt in batch.prompts:
            latents = DiffusionRequestBatch.get_prompt_field(prompt, "latents")
            assert isinstance(latents, torch.Tensor)
            outputs.append(DiffusionOutput(output=latents * 2, stage_durations=getattr(self, "stage_durations", {})))
        self.outputs["decode"] = outputs
        return outputs


class _RequestPipeline(_RequestOperations, DiffusionStageMixin):
    def forward(self, batch):
        del batch
        self.calls.append("forward")
        return [DiffusionOutput(output="forward")]


@pytest.mark.parametrize(
    ("stage_role", "expected_calls"),
    [
        (DiffusionStageRole.ENCODE, ["encode"]),
        (DiffusionStageRole.DENOISE, ["diffuse"]),
        (DiffusionStageRole.DENOISE_DECODE, ["diffuse_decode"]),
        (DiffusionStageRole.DECODE, ["decode"]),
        (DiffusionStageRole.FULL, ["forward"]),
    ],
)
def test_default_request_dispatch_preserves_role_compatibility(stage_role, expected_calls):
    pipeline = _RequestPipeline(stage_role)

    outputs = pipeline.run_stage(_request_batch(latents=True))

    assert pipeline.calls == expected_calls
    assert len(outputs) == 1
    if stage_role is DiffusionStageRole.FULL:
        assert outputs[0].output == "forward"
    elif stage_role is DiffusionStageRole.DENOISE:
        assert torch.equal(outputs[0].custom_output["latents"], torch.full((1, 2), 11.0))
    elif stage_role is DiffusionStageRole.ENCODE:
        assert torch.equal(outputs[0].custom_output["prompt_embeds"], torch.ones(1, 2))
    else:
        assert torch.equal(outputs[0].output, torch.full((1, 2), 22.0))


@pytest.mark.parametrize("stage_role", [DiffusionStageRole.FULL, DiffusionStageRole.DENOISE_DECODE])
def test_explicit_diffuse_returns_latents_without_decoding_even_when_vae_is_loaded(stage_role):
    pipeline = _RequestPipeline(stage_role)
    pipeline.vae = object()

    outputs = pipeline.run_stage(_request_batch(), operator=DiffusionStageOperator.DIFFUSE)

    assert pipeline.calls == ["diffuse"]
    assert outputs[0].output is None
    assert torch.equal(outputs[0].custom_output["latents"], torch.full((1, 2), 11.0))


@pytest.mark.parametrize(
    ("operator", "expected_call"),
    [
        (DiffusionStageOperator.ENCODE, "encode"),
        (DiffusionStageOperator.DIFFUSE, "diffuse"),
        (DiffusionStageOperator.DECODE, "decode"),
    ],
)
def test_full_role_allows_explicit_request_operations_beyond_its_default(operator, expected_call):
    pipeline = _RequestPipeline(DiffusionStageRole.FULL)

    pipeline.run_stage(_request_batch(latents=True), operator=operator)

    assert pipeline.calls == [expected_call]


@pytest.mark.parametrize("stage_role", [DiffusionStageRole.FULL, DiffusionStageRole.DENOISE_DECODE])
def test_explicit_diffuse_decode_invokes_the_combined_operation(stage_role):
    pipeline = _RequestPipeline(stage_role)

    outputs = pipeline.run_stage(_request_batch(), operator=DiffusionStageOperator.DIFFUSE_DECODE)

    assert pipeline.calls == ["diffuse_decode"]
    assert torch.equal(outputs[0].output, torch.full((1, 2), 22.0))


@pytest.mark.parametrize(
    ("stage_role", "operator"),
    [
        (DiffusionStageRole.ENCODE, DiffusionStageOperator.DIFFUSE),
        (DiffusionStageRole.ENCODE, DiffusionStageOperator.DECODE),
        (DiffusionStageRole.DENOISE, DiffusionStageOperator.ENCODE),
        (DiffusionStageRole.DENOISE, DiffusionStageOperator.DECODE),
        (DiffusionStageRole.DENOISE, DiffusionStageOperator.DIFFUSE_DECODE),
        (DiffusionStageRole.DENOISE_DECODE, DiffusionStageOperator.ENCODE),
        (DiffusionStageRole.DECODE, DiffusionStageOperator.DIFFUSE),
    ],
)
def test_role_rejects_unauthorized_operation_before_model_call(stage_role, operator):
    pipeline = _RequestPipeline(stage_role)

    with pytest.raises(ValueError, match=stage_role.value):
        pipeline.run_stage(_request_batch(latents=True), operator=operator)

    assert pipeline.calls == []


def test_native_forward_remains_the_pipeline_implementation():
    pipeline = _RequestPipeline(DiffusionStageRole.FULL)

    assert pipeline.forward(_request_batch())[0].output == "forward"
    assert pipeline.calls == ["forward"]


def test_run_stage_normalizes_single_native_output():
    class SingleOutputPipeline(DiffusionStageMixin):
        def forward(self, batch):
            return DiffusionOutput(output=batch.prompts[0])

    pipeline = object.__new__(SingleOutputPipeline)
    pipeline.stage_role = DiffusionStageRole.FULL
    batch = _request_batch()

    [output] = pipeline.run_stage(batch)

    assert output.output is batch.prompts[0]


@pytest.mark.parametrize("operator", [DiffusionStageOperator.ENCODE, DiffusionStageOperator.DIFFUSE])
def test_missing_optional_operation_fails_at_call_without_falling_back_to_forward(operator):
    class ForwardOnlyPipeline(DiffusionStageMixin):
        def forward(self, batch):
            pytest.fail("An explicit operation must not fall back to native forward")

    pipeline = object.__new__(ForwardOnlyPipeline)
    pipeline.stage_role = DiffusionStageRole.FULL

    with pytest.raises(NotImplementedError, match=operator.value):
        pipeline.run_stage(_request_batch(), operator=operator)


def test_decode_preserves_pipeline_stage_durations():
    pipeline = _RequestPipeline(DiffusionStageRole.DECODE)
    pipeline.stage_durations = {"vae.decode": 1.25}

    outputs = pipeline.run_stage(_request_batch(latents=True))

    assert outputs[0].stage_durations == {"vae.decode": 1.25}
