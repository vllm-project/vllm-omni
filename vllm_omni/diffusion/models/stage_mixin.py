# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

from vllm_omni.config.stage_config import DiffusionStageOperator, resolve_diffusion_stage_role
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

_REQUEST_METHODS = {
    DiffusionStageOperator.FORWARD: "forward",
    DiffusionStageOperator.ENCODE: "encode_batch",
    DiffusionStageOperator.DIFFUSE: "diffuse_batch",
    DiffusionStageOperator.DIFFUSE_DECODE: "diffuse_decode_batch",
    DiffusionStageOperator.DECODE: "decode_batch",
}


class DiffusionStageMixin:
    """Dispatch request batches to operations authorized by the stage role."""

    _stage_dummy_methods: ClassVar[Mapping[DiffusionStageOperator, str]] = {}

    def __init__(self, *args: Any, od_config: OmniDiffusionConfig, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.od_config = od_config
        self.stage_role = resolve_diffusion_stage_role(
            getattr(od_config, "stage_role", None), getattr(od_config, "model_stage", None)
        )

    def run_stage(
        self, batch: DiffusionRequestBatch, *, operator: DiffusionStageOperator | str | None = None
    ) -> list[DiffusionOutput]:
        """Execute the selected request operation, defaulting to the stage role."""
        role = resolve_diffusion_stage_role(self.stage_role)
        operator = role.default_request_operator if operator is None else DiffusionStageOperator(operator)
        if not operator.required_stages <= role.stages:
            raise ValueError(f"Operator {operator.value!r} is not allowed for role {role.value!r}.")
        if not isinstance(batch, DiffusionRequestBatch):
            raise TypeError(f"{operator.value} requires DiffusionRequestBatch, got {type(batch).__name__}.")
        if not batch.requests:
            return []

        method = self._stage_method(operator)
        result = self._run_request_method(batch, operator, method)
        outputs = [result] if isinstance(result, DiffusionOutput) else result
        if operator in (DiffusionStageOperator.ENCODE, DiffusionStageOperator.DIFFUSE):
            return [replace(out, to_cpu=True) if not out.to_cpu else out for out in outputs]
        return outputs

    def _stage_method(
        self, operator: DiffusionStageOperator
    ) -> Callable[[DiffusionRequestBatch], DiffusionOutput | list[DiffusionOutput]]:
        name = _REQUEST_METHODS[operator]
        method = getattr(self, name, None)
        if not callable(method):
            raise NotImplementedError(f"{type(self).__name__} does not implement {operator.value} ({name}).")
        return method

    def _run_request_method(
        self,
        batch: DiffusionRequestBatch,
        operator: DiffusionStageOperator,
        method: Callable[[DiffusionRequestBatch], DiffusionOutput | list[DiffusionOutput]],
    ) -> DiffusionOutput | list[DiffusionOutput]:
        prepare = getattr(self, "_prepare_stage_request", None)
        if operator is not DiffusionStageOperator.FORWARD and callable(prepare):
            prepare(batch)
        if OmniDiffusionRequest.is_dummy_run_request_id(batch.request_id):
            self._prepare_dummy_stage_payload(batch, operator=operator)
        return method(batch)

    def _prepare_dummy_stage_payload(
        self, batch: DiffusionRequestBatch, *, operator: DiffusionStageOperator | None = None
    ) -> None:
        """Supply the input required by a local stage warmup."""
        if operator is None:
            operator = resolve_diffusion_stage_role(self.stage_role).default_request_operator
        method_name = self._stage_dummy_methods.get(operator)
        if method_name is not None:
            getattr(self, method_name)(batch)
