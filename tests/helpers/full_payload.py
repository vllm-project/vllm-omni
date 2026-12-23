# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import time

from vllm.config import VllmConfig
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.request import RequestStatus

from vllm_omni.config.model import OmniModelConfig
from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
from vllm_omni.core.sched.output import OmniNewRequestData
from vllm_omni.engine import OmniEngineCoreRequest
from vllm_omni.request import OmniRequest
from vllm_omni.worker_v2.omni_data_plane import OmniRunnerDataPlane

QWEN2_5_THINKER_PAYLOAD_BUILDER = (
    "vllm_omni.model_executor.stage_input_processors.qwen2_5_omni.thinker2talker_full_payload"
)


def make_shm_data_plane(stage_id: int, payload_builder: str | None = None) -> OmniRunnerDataPlane:
    model_config = object.__new__(OmniModelConfig)
    model_config.stage_id = stage_id
    model_config.model_stage = f"stage-{stage_id}"
    model_config.async_chunk = False
    model_config.worker_type = "ar"
    model_config.custom_process_next_stage_input_func = payload_builder
    model_config.stage_connector_config = {
        "name": "SharedMemoryConnector",
        "extra": {"role": "receiver" if payload_builder is None else "sender"},
    }
    vllm_config = object.__new__(VllmConfig)
    vllm_config.model_config = model_config
    return OmniRunnerDataPlane(vllm_config, model_config)


def make_new_request_data(request: OmniEngineCoreRequest) -> OmniNewRequestData:
    return OmniNewRequestData.from_request(OmniRequest.from_engine_core_request(request, None), ([],))


class WaitingReceiver:
    def __init__(self, request: OmniRequest, plane: OmniRunnerDataPlane | None = None) -> None:
        self.request = request
        self.plane = plane or make_shm_data_plane(1)
        self.coordinator = OmniSchedulingCoordinator(stage_id=1)
        self.waiting = create_request_queue(SchedulingPolicy.FCFS)
        self.waiting.add_request(request)
        self.coordinator.process_pending_full_payload_inputs(self.waiting, set())
        assert request.status == RequestStatus.WAITING_FOR_INPUT
        self.plane.register_receivers(self.coordinator.pending_input_registrations)

    def receive(self, timeout_s: float = 5.0) -> dict | None:
        deadline = time.monotonic() + timeout_s
        while self.request.status == RequestStatus.WAITING_FOR_INPUT and time.monotonic() < deadline:
            self.plane.recv_full_payload_inputs(None)
            received = self.plane.get_omni_connector_output().stage_recv_req_ids
            self.coordinator.process_pending_full_payload_inputs(self.waiting, received)
            time.sleep(0.01)
        return self.plane.pop_local_stage_payload(self.request.request_id)
