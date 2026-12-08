# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import queue
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import vllm.v1.core.single_type_kv_cache_manager as native_kv_managers
from pytest_mock import MockerFixture
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import KVConnectorOutput

from tests.helpers.kv_layout import build_kv_cache_tensor
from vllm_omni.diffusion.attention.schedule import AttentionScheduleRange, InvalidAttentionScheduleError
from vllm_omni.diffusion.data import (
    AttentionConfig,
    AttentionScheduleConfig,
    AttentionSpec,
    DiffusionBatchingConfig,
    DiffusionOutput,
    DiffusionRequestAbortedError,
    OmniDiffusionConfig,
)
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest
from vllm_omni.diffusion.mixfusion.scheduling import MixFusionRequestInfo
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched import (
    BaseScheduler,
    DiffusionRequestStatus,
    RequestScheduler,
    Scheduler,
    StepScheduler,
)
from vllm_omni.diffusion.sched.interface import CachedRequestData, NewRequestData, SchedulerRequestState
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput
from vllm_omni.distributed.omni_connectors.utils.kv_utils import PER_SAMPLE_KV_COUNT_KEY
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _make_request(req_id: str) -> OmniDiffusionRequest:
    return OmniDiffusionRequest(
        prompt=f"prompt_{req_id}",
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
        request_id=req_id,
    )


def _make_request_output(req_id: str, *, error: str | None = None, finished: bool = True):
    return RunnerOutput(
        request_id=req_id,
        step_index=None,
        finished=finished,
        result=DiffusionOutput(output=None, error=error),
    )


def _make_step_output(
    req_id: str,
    step_index: int,
    *,
    finished: bool = False,
    error: str | None = None,
):
    return RunnerOutput(
        request_id=req_id,
        step_index=step_index,
        finished=finished,
        result=DiffusionOutput(output=None, error=error) if error is not None else None,
    )


def _make_step_request(
    req_id: str,
    *,
    num_inference_steps: int = 4,
    step_index: int | None = None,
    sampling_params: OmniDiffusionSamplingParams | None = None,
) -> OmniDiffusionRequest:
    return OmniDiffusionRequest(
        prompt=f"prompt_{req_id}",
        sampling_params=sampling_params
        or OmniDiffusionSamplingParams(
            num_inference_steps=num_inference_steps,
            step_index=step_index,
        ),
        request_id=req_id,
    )


def _new_ids(sched_output) -> list[str]:
    return [req.request_id for req in sched_output.scheduled_new_reqs]


def _cached_ids(sched_output) -> list[str]:
    return list(sched_output.scheduled_cached_reqs.request_ids)


def _scheduler_config(**fields) -> SimpleNamespace:
    """A stand-in for OmniDiffusionConfig carrying the fields the scheduler reads directly."""
    defaults = dict(
        diffusion_attention_schedule=None,
        stage_role=None,
        model_stage=None,
        model_class_name=None,
        max_num_seqs=None,
        max_num_batched_tokens=None,
        omni_kv_config={},
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
    )
    defaults.update(fields)
    config = SimpleNamespace(**defaults)
    # Mirrors OmniDiffusionConfig's only-None-is-unset sentinel resolution.
    config.resolved_max_num_seqs = lambda: 1 if config.max_num_seqs is None else max(1, int(config.max_num_seqs))
    return config


def _initialize_paged_scheduler(
    scheduler: BaseScheduler,
    *,
    num_blocks: int = 64,
    max_num_seqs: int | None = None,
    enable_prefix_caching: bool = False,
    kv_max_num_batched_tokens: int | None = None,
    **config_fields,
) -> None:
    native_kv_managers.register_all_kvcache_specs(None)
    spec = FullAttentionSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.bfloat16,
    )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[build_kv_cache_tensor(spec, num_blocks, ["layer0"])],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=["layer0"], kv_cache_spec=spec)],
    )
    scheduler.initialize(
        _scheduler_config(
            diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER,
            max_model_len=64,
            max_num_seqs=max_num_seqs,
            **config_fields,
        ),
        kv_cache_config=config,
        scheduler_block_size=4,
        hash_block_size=4,
        kv_vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=64),
            max_in_flight_tokens=64,
            scheduler_config=SimpleNamespace(max_num_batched_tokens=kv_max_num_batched_tokens),
            cache_config=SimpleNamespace(
                enable_prefix_caching=enable_prefix_caching,
                prefix_caching_hash_algo="sha256",
            ),
        ),
    )


def _attach_diffusion_kv(
    request: OmniDiffusionRequest,
    *,
    seq_len: int = 8,
    prefix_len: int = 4,
    cache_token_ids=(),
) -> None:
    request.diffusion_kv_requests = (
        DiffusionKVRequest(
            f"{request.request_id}/diffusion-kv/0",
            sequence_id=0,
            prefix_len=prefix_len,
            target_len=4,
            seq_len=seq_len,
            cache_token_ids=cache_token_ids,
        ),
    )


def _make_aborted_request_output(req_id: str) -> RunnerOutput:
    return RunnerOutput(
        request_id=req_id,
        step_index=None,
        finished=True,
        result=DiffusionOutput(output=None, aborted=True),
    )


async def _read_emitted_output(stream: asyncio.Queue[DiffusionOutput]) -> DiffusionOutput:
    await asyncio.sleep(0)
    return stream.get_nowait()


@pytest.mark.asyncio
@pytest.mark.parametrize("scheduler_cls", [RequestScheduler, StepScheduler])
@pytest.mark.parametrize("failure", ["timeout", "registration"])
async def test_single_native_kv_failure_reaches_output_stream(mocker, scheduler_cls, failure):
    from vllm_omni.diffusion.diffusion_kv.kv_connector import KVTransferRegistrationError

    scheduler = scheduler_cls()
    _initialize_paged_scheduler(scheduler, max_num_seqs=1)
    connector = mocker.Mock()
    connector.get_num_new_matched_tokens.return_value = (4, True)
    connector.request_finished.return_value = (False, None)
    scheduler._kv_connector = connector
    request = _make_request("failed")
    _attach_diffusion_kv(request)
    request.diffusion_kv_requests[0].prompt_token_ids = [1, 2, 3, 4]
    request.kv_transfer_params = {"num_transfer_tokens": 4, "do_remote_prefill": True}
    scheduler.add_request(request)
    if failure == "registration":
        mocker.patch(
            "vllm_omni.diffusion.sched.base_scheduler.commit_kv_load",
            side_effect=KVTransferRegistrationError("registration failed"),
        )
    engine = object.__new__(DiffusionEngine)
    engine._request_chunk_states = {}
    engine.scheduler = scheduler
    engine.od_config = SimpleNamespace(diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER)
    engine.execution_mode = (
        DiffusionExecutionMode.STEP_BATCH if scheduler_cls is StepScheduler else DiffusionExecutionMode.REQUEST_BATCH
    )
    engine.abort_queue = queue.Queue()
    engine._cv = threading.Condition()
    engine.main_loop = asyncio.get_running_loop()
    stream: asyncio.Queue[DiffusionOutput] = asyncio.Queue()
    engine._out_streams = {"failed": stream}
    engine.executor = mocker.Mock()
    engine.executor.prepare_kv_for_forward.return_value = KVConnectorOutput()
    scheduled = scheduler.schedule()
    engine._prepare_kv_for_forward(scheduled)
    assert scheduled.scheduled_request_ids == []
    output = BatchRunnerOutput.from_list([])
    finished = scheduler.update_from_output(scheduled, output)
    engine._emit_outputs(finished, scheduled.scheduled_request_ids, output)
    terminal = await _read_emitted_output(stream)
    assert terminal.finished
    assert terminal.error == ("Timed out receiving diffusion KV" if failure == "timeout" else "registration failed")
    assert scheduler.get_request_state("failed") is None
    # Reporting failure must not recycle pages that the sender can still write.
    assert scheduler._diffusion_kv_manager.has_request("failed") == (failure == "timeout")


class _StubScheduler:
    def __init__(self, request: OmniDiffusionRequest, output) -> None:
        self._request = request
        self._output = output
        self.initialized_with = None
        self._request_id = request.request_id
        self._state: SchedulerRequestState | None = None
        self._scheduled = False
        self.max_num_running_reqs = 1

    def initialize(self, od_config) -> None:
        self.initialized_with = od_config

    def add_request(self, request: OmniDiffusionRequest) -> str:
        assert request is self._request
        self._state = SchedulerRequestState(request_id=self._request_id, req=request)
        return self._request_id

    def schedule(self):
        if self._scheduled or self._state is None:
            return SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=CachedRequestData.make_empty(),
                scheduled_request_ids=[],
                is_empty=True,
            )
        self._scheduled = True
        return SimpleNamespace(
            scheduled_new_reqs=[NewRequestData.from_state(self._state)],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            scheduled_request_ids=[self._state.request_id],
            is_empty=False,
        )

    def update_from_output(self, sched_output, output) -> set[str]:
        del sched_output
        assert output is self._output
        assert self._state is not None
        self._state.status = DiffusionRequestStatus.FINISHED_COMPLETED
        return {self._request_id}

    def has_requests(self) -> bool:
        return not self._scheduled

    def num_waiting_requests(self) -> int:
        return 0 if self._scheduled else 1

    def num_running_requests(self) -> int:
        return 1 if self._scheduled else 0

    def get_request_state(self, request_id: str):
        del request_id
        return self._state

    def pop_request_state(self, request_id: str):
        del request_id
        return self._state

    def preempt_request(self, request_id: str) -> bool:
        del request_id
        return False

    def finish_requests(self, request_ids, status) -> None:
        del request_ids, status
        return None

    def close(self) -> None:
        return None


class _ConcreteScheduler(BaseScheduler):
    def update_from_output(self, sched_output, output) -> set[str]:
        del sched_output, output
        return set()


def _attention_schedule_service() -> AttentionScheduleConfig:
    return AttentionScheduleConfig(
        profiles={"sparse": AttentionConfig(default=AttentionSpec(backend="SDPA"))},
        default=[{"start": 0, "end": 1, "profile": "sparse"}],
    )


def _configure_attention_schedule_service(scheduler: BaseScheduler) -> None:
    """The key resolves request schedules against the service, so configure one without a full initialize."""
    scheduler.od_config = OmniDiffusionConfig(diffusion_attention_schedule=_attention_schedule_service())


def _without_initialize(scheduler: BaseScheduler) -> BaseScheduler:
    """The key reads the service schedule, so give the scheduler a config without a full initialize."""
    scheduler.od_config = _scheduler_config()
    return scheduler


def _make_scheduled_request(req_id: str, schedule: object) -> OmniDiffusionRequest:
    """Assign after construction, so the key builder has to normalize the raw value itself."""
    sp = OmniDiffusionSamplingParams(num_inference_steps=2)
    sp.attention_schedule = schedule
    return OmniDiffusionRequest(prompt="prompt", sampling_params=sp, request_id=req_id)


# Two request schedules, and whether their requests may share a batch. None
# inherits the service default ([0, 1) -> sparse) and [] disables it, so those
# two stay apart. An inherited default and the same ranges sent explicitly
# resolve to one schedule but stay apart too: only an explicit schedule is
# checked against the step count. Equal explicit ranges share a batch.
_ATTENTION_SCHEDULE_KEY_CASES = [
    pytest.param(
        [{"start": 0, "end": 2, "profile": "sparse"}],
        [{"start": 2, "end": 4, "profile": "sparse"}],
        False,
        id="different-ranges",
    ),
    pytest.param(
        [{"start": 0, "end": 2, "profile": "sparse"}],
        (AttentionScheduleRange(start=0, end=2, profile="sparse"),),
        True,
        id="list-and-typed",
    ),
    pytest.param(None, [], False, id="inherit-and-disable"),
    pytest.param(None, None, True, id="both-inherit"),
    pytest.param(None, [{"start": 0, "end": 1, "profile": "sparse"}], False, id="inherit-and-explicit-default"),
    pytest.param(
        [{"start": 0, "end": 1, "profile": "sparse"}],
        [{"start": 0, "end": 1, "profile": "sparse"}],
        True,
        id="both-explicit-equal",
    ),
]


class TestGetStepBatchSamplingParamsKey:
    """Tests for the step-batch compatibility key builder on BaseScheduler."""

    @staticmethod
    def _make(lora_int_id: int | None = None, lora_scale: float = 1.0) -> OmniDiffusionRequest:
        from vllm_omni.lora.request import LoRARequest

        sp = OmniDiffusionSamplingParams(num_inference_steps=2)
        if lora_int_id is not None:
            sp.lora_request = LoRARequest(
                lora_name=f"adapter-{lora_int_id}",
                lora_int_id=lora_int_id,
                lora_path=f"/tmp/lora-{lora_int_id}",
            )
        sp.lora_scale = lora_scale
        return OmniDiffusionRequest(
            prompt="prompt",
            sampling_params=sp,
            request_id=f"req-{lora_int_id}-{lora_scale}",
        )

    def test_distinguishes_lora_id(self) -> None:
        scheduler = _without_initialize(_ConcreteScheduler())
        assert scheduler._build_sampling_params_key(self._make(lora_int_id=1)) != scheduler._build_sampling_params_key(
            self._make(lora_int_id=2)
        )

    def test_distinguishes_lora_scale(self) -> None:
        scheduler = _without_initialize(_ConcreteScheduler())
        assert scheduler._build_sampling_params_key(
            self._make(lora_int_id=1, lora_scale=0.5)
        ) != scheduler._build_sampling_params_key(self._make(lora_int_id=1, lora_scale=1.0))

    def test_treats_no_lora_as_distinct_bucket(self) -> None:
        scheduler = _without_initialize(_ConcreteScheduler())
        assert scheduler._build_sampling_params_key(
            self._make(lora_int_id=None)
        ) != scheduler._build_sampling_params_key(self._make(lora_int_id=1))

    def test_equal_for_same_lora_identity(self) -> None:
        scheduler = _without_initialize(_ConcreteScheduler())
        a = scheduler._build_sampling_params_key(self._make(lora_int_id=1, lora_scale=0.5))
        b = scheduler._build_sampling_params_key(self._make(lora_int_id=1, lora_scale=0.5))
        assert a == b

    def test_distinguishes_pipeline_condition_structure(self) -> None:
        scheduler = _without_initialize(_ConcreteScheduler())
        a = self._make()
        b = self._make()
        a.batch_compatibility_key = ("bagel_cfg", 1.0)
        b.batch_compatibility_key = ("bagel_cfg", 4.0)

        assert scheduler._build_sampling_params_key(a) != scheduler._build_sampling_params_key(b)

    @staticmethod
    def _make_stacked(
        lora_int_ids: list[int],
        lora_scales: list[float],
    ) -> OmniDiffusionRequest:
        from vllm_omni.lora.request import LoRARequest

        sp = OmniDiffusionSamplingParams(num_inference_steps=2)
        sp.lora_request = [
            LoRARequest(
                lora_name=f"adapter-{lora_int_id}",
                lora_int_id=lora_int_id,
                lora_path=f"/tmp/lora-{lora_int_id}",
            )
            for lora_int_id in lora_int_ids
        ]
        sp.lora_scale = lora_scales
        return OmniDiffusionRequest(
            prompt="prompt",
            sampling_params=sp,
            request_id=f"req-stacked-{'-'.join(map(str, lora_int_ids))}",
        )

    def test_stacked_lora_list_order_invariant(self) -> None:
        """The same adapter combination in different list order batches together."""
        scheduler = _without_initialize(_ConcreteScheduler())
        a = scheduler._build_sampling_params_key(self._make_stacked([1, 2], [0.5, 1.0]))
        b = scheduler._build_sampling_params_key(self._make_stacked([2, 1], [1.0, 0.5]))
        assert a == b

    def test_stacked_lora_matches_equivalent_single(self) -> None:
        """A single-element LoRA list batches together with the scalar form."""
        scheduler = _without_initialize(_ConcreteScheduler())
        a = scheduler._build_sampling_params_key(self._make(lora_int_id=1, lora_scale=0.5))
        b = scheduler._build_sampling_params_key(self._make_stacked([1], [0.5]))
        assert a == b

    def test_stacked_lora_distinguishes_combination_and_scale(self) -> None:
        scheduler = _without_initialize(_ConcreteScheduler())
        base = scheduler._build_sampling_params_key(self._make_stacked([1, 2], [0.5, 1.0]))
        assert base != scheduler._build_sampling_params_key(self._make_stacked([1, 3], [0.5, 1.0]))
        assert base != scheduler._build_sampling_params_key(self._make_stacked([1, 2], [0.6, 1.0]))
        assert base != scheduler._build_sampling_params_key(self._make(lora_int_id=1, lora_scale=0.5))

    def test_stacked_lora_scale_rounding(self) -> None:
        """Scales are rounded to 4 decimals before grouping."""
        scheduler = _without_initialize(_ConcreteScheduler())
        a = scheduler._build_sampling_params_key(self._make_stacked([1], [0.50001]))
        b = scheduler._build_sampling_params_key(self._make_stacked([1], [0.50002]))
        assert a == b

    @pytest.mark.parametrize(("first", "second", "same_batch"), _ATTENTION_SCHEDULE_KEY_CASES)
    def test_attention_schedule_identity(self, first, second, same_batch) -> None:
        scheduler = _ConcreteScheduler()
        _configure_attention_schedule_service(scheduler)
        first_key = scheduler._build_sampling_params_key(_make_scheduled_request("a", first))
        second_key = scheduler._build_sampling_params_key(_make_scheduled_request("b", second))

        assert (first_key == second_key) is same_batch


class TestGetRequestBatchSamplingParamsKey:
    """Tests for the request-batch compatibility key builder on RequestScheduler."""

    @staticmethod
    def _make(
        *,
        num_inference_steps: int = 2,
        seed: int | None = 123,
        generator: torch.Generator | None = None,
        extra_args: dict | None = None,
        condition_key: tuple | None = None,
        guidance_scale: float | None = None,
        guidance_scale_2: float | None = None,
    ) -> OmniDiffusionRequest:
        sp = OmniDiffusionSamplingParams(
            num_inference_steps=num_inference_steps,
            seed=seed,
            generator=generator,
            extra_args=extra_args or {},
            guidance_scale=guidance_scale,
            guidance_scale_2=guidance_scale_2,
        )
        return OmniDiffusionRequest(
            prompt="prompt",
            sampling_params=sp,
            request_id=f"req-{num_inference_steps}",
            batch_compatibility_key=condition_key,
        )

    def test_distinguishes_num_inference_steps(self) -> None:
        scheduler = _without_initialize(RequestScheduler())
        assert scheduler._build_sampling_params_key(
            self._make(num_inference_steps=2)
        ) != scheduler._build_sampling_params_key(self._make(num_inference_steps=4))

    def test_ignores_seed_and_generator(self) -> None:
        scheduler = _without_initialize(RequestScheduler())
        gen_a = torch.Generator(device="cpu").manual_seed(1)
        gen_b = torch.Generator(device="cpu").manual_seed(2)

        assert scheduler._build_sampling_params_key(
            self._make(seed=1, generator=gen_a)
        ) == scheduler._build_sampling_params_key(self._make(seed=2, generator=gen_b))

    @pytest.mark.parametrize(
        ("first_extra_args", "second_extra_args"),
        [
            ({"sample_solver": "unipc"}, {"sample_solver": "euler"}),
            ({"flow_shift": 3.0}, {"flow_shift": 5.0}),
        ],
    )
    def test_distinguishes_wan_scheduler_structure(
        self,
        first_extra_args: dict,
        second_extra_args: dict,
    ) -> None:
        scheduler = _without_initialize(RequestScheduler())

        assert scheduler._build_sampling_params_key(
            self._make(extra_args=first_extra_args)
        ) != scheduler._build_sampling_params_key(self._make(extra_args=second_extra_args))

    @pytest.mark.parametrize(
        ("first_extra_args", "second_extra_args"),
        [
            ({"sample_solver": " Euler "}, {"sample_solver": "euler"}),
            ({"flow_shift": "5.0"}, {"flow_shift": 5.0}),
        ],
    )
    def test_normalizes_equivalent_wan_scheduler_structure(
        self,
        first_extra_args: dict,
        second_extra_args: dict,
    ) -> None:
        scheduler = _without_initialize(RequestScheduler())

        assert scheduler._build_sampling_params_key(
            self._make(extra_args=first_extra_args)
        ) == scheduler._build_sampling_params_key(self._make(extra_args=second_extra_args))

    def test_uses_none_for_unspecified_wan_scheduler_structure(self) -> None:
        scheduler = _without_initialize(RequestScheduler())

        key = scheduler._build_sampling_params_key(self._make())

        assert key.sample_solver is None
        assert key.flow_shift is None

    def test_distinguishes_pipeline_condition_structure(self) -> None:
        scheduler = _without_initialize(RequestScheduler())

        assert scheduler._build_sampling_params_key(
            self._make(condition_key=("wan22_s2v_condition", True))
        ) != scheduler._build_sampling_params_key(self._make(condition_key=("wan22_s2v_condition", False)))

    def test_distinguishes_explicit_guidance_scale_2(self) -> None:
        # An omitted guidance_scale_2 is auto-filled from guidance_scale, so a
        # request that omits it and one that passes the same value explicitly end
        # up with an identical numeric guidance_scale_2 but different
        # guidance_scale_2_provided. Pipelines read guidance_scale_2_provided from
        # the batch's first request to gate image guidance, so the two must not
        # share a request batch.
        scheduler = _without_initialize(RequestScheduler())
        omitted = self._make(guidance_scale=2.0)
        explicit = self._make(guidance_scale=2.0, guidance_scale_2=2.0)

        assert omitted.sampling_params.guidance_scale_2 == explicit.sampling_params.guidance_scale_2
        assert omitted.sampling_params.guidance_scale_2_provided != explicit.sampling_params.guidance_scale_2_provided
        assert scheduler._build_sampling_params_key(omitted) != scheduler._build_sampling_params_key(explicit)

    @pytest.mark.parametrize(("first", "second", "same_batch"), _ATTENTION_SCHEDULE_KEY_CASES)
    def test_attention_schedule_identity(self, first, second, same_batch) -> None:
        scheduler = RequestScheduler()
        _configure_attention_schedule_service(scheduler)
        first_key = scheduler._build_sampling_params_key(_make_scheduled_request("a", first))
        second_key = scheduler._build_sampling_params_key(_make_scheduled_request("b", second))

        assert (first_key == second_key) is same_batch


class TestRequestScheduler:
    @pytest.mark.parametrize("shift_key", ["flow_shift", "audio_flow_shift", "timestep_shift", "timesteps_shift"])
    @pytest.mark.parametrize("flow_shift", [float("nan"), 0.0, -2.0, "abc"])
    def test_rejects_invalid_flow_shift_without_batch_key(
        self, monkeypatch, shift_key: str, flow_shift: object
    ) -> None:
        monkeypatch.setattr(
            "vllm_omni.diffusion.sched.request_scheduler.request_batch_key_allowed", lambda *args, **kwargs: False
        )
        request = _make_request("unbatchable")
        request.sampling_params.extra_args = {shift_key: flow_shift}
        assert self.scheduler._build_sampling_params_key(request) is None

        with pytest.raises(OmniClientError):
            self.scheduler.add_request(request)

        assert self.scheduler.num_waiting_requests() == 0
        assert self.scheduler.get_request_state("unbatchable") is None

    @pytest.mark.parametrize("shift_key", ["flow_shift", "audio_flow_shift", "timestep_shift", "timesteps_shift"])
    @pytest.mark.parametrize(
        "flow_shift",
        [
            "nan",
            "inf",
            "-inf",
            float("nan"),
            float("inf"),
            float("-inf"),
            0.0,
            -2.0,
            "abc",
            True,
            False,
            pytest.param(10**400, id="huge-int"),
        ],
    )
    def test_rejects_invalid_flow_shift(self, shift_key: str, flow_shift: object) -> None:
        request = _make_request("invalid-shift")
        request.sampling_params.extra_args = {shift_key: flow_shift}

        with pytest.raises(OmniClientError, match=rf"^{shift_key} (must be|is too large)") as exc_info:
            self.scheduler.add_request(request)
        assert type(exc_info.value.__cause__) is ValueError
        assert str(exc_info.value) == str(exc_info.value.__cause__)

        assert self.scheduler.num_waiting_requests() == 0

    @pytest.mark.parametrize("shift_key", ["flow_shift", "audio_flow_shift", "timestep_shift", "timesteps_shift"])
    @pytest.mark.parametrize("shift", [None, 0.25, "3.0"])
    def test_accepts_positive_or_unspecified_shift(self, shift_key: str, shift: object) -> None:
        request = _make_request("valid-shift")
        request.sampling_params.extra_args = {shift_key: shift}

        assert self.scheduler.add_request(request) == "valid-shift"
        assert self.scheduler.num_waiting_requests() == 1

    def setup_method(self) -> None:
        self.scheduler: RequestScheduler = RequestScheduler()
        self.scheduler.initialize(_scheduler_config(request_batch_max_wait_ms=0.0))

    def test_admission_wait_disabled_with_zero_max_wait(self) -> None:
        self.scheduler.initialize(_scheduler_config(request_batch_max_wait_ms=0.0))
        decision = self.scheduler.get_admission_wait_decision(now=10.0)

        assert decision.should_wait is False

    @pytest.mark.parametrize(
        ("dp_concurrent", "expected_stable_window_s"),
        [(False, 0.05), (True, 0.3)],
    )
    def test_admission_wait_decision_encodes_coalescing_policy(
        self,
        dp_concurrent: bool,
        expected_stable_window_s: float,
    ) -> None:
        self.scheduler.initialize(
            _scheduler_config(
                max_num_seqs=4,
                request_batch_max_wait_ms=1000.0,
            )
        )

        decision = self.scheduler.get_admission_wait_decision(
            now=10.0,
            dp_concurrent=dp_concurrent,
        )

        assert decision.should_wait is True
        assert decision.deadline == 11.0
        assert decision.stable_window_s == expected_stable_window_s
        assert decision.max_batch == 4

    def test_admission_wait_disabled_while_wave_is_running(self) -> None:
        self.scheduler.initialize(
            _scheduler_config(
                max_num_seqs=1,
                request_batch_max_wait_ms=1000.0,
            )
        )
        self.scheduler.add_request(_make_request("running"))
        self.scheduler.schedule()

        decision = self.scheduler.get_admission_wait_decision(now=10.0)

        assert decision.should_wait is False

    def test_admission_wait_end_conditions(self) -> None:
        self.scheduler.initialize(
            _scheduler_config(
                max_num_seqs=2,
                request_batch_max_wait_ms=1000.0,
            )
        )
        decision = self.scheduler.get_admission_wait_decision(now=10.0)
        self.scheduler.add_request(_make_request("a"))

        assert not self.scheduler.should_end_admission_wait(
            decision,
            now=10.01,
            stable_since=10.0,
        )
        assert self.scheduler.should_end_admission_wait(
            decision,
            now=10.05,
            stable_since=10.0,
        )
        assert self.scheduler.should_end_admission_wait(
            decision,
            now=11.0,
            stable_since=11.0,
        )

        self.scheduler.add_request(_make_request("b"))
        assert self.scheduler.should_end_admission_wait(
            decision,
            now=10.01,
            stable_since=10.01,
        )

    def test_single_request_success_lifecycle(self) -> None:
        req_id = self.scheduler.add_request(_make_request("a"))
        assert self.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.WAITING

        sched_output = self.scheduler.schedule()
        assert _new_ids(sched_output) == [req_id]
        assert _cached_ids(sched_output) == []
        assert sched_output.num_running_reqs == 1
        assert sched_output.num_waiting_reqs == 0

        finished = self.scheduler.update_from_output(sched_output, _make_request_output(req_id))
        assert finished == {req_id}
        assert self.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.FINISHED_COMPLETED
        assert self.scheduler.has_requests() is False

    def test_diffusion_kv_request_moves_to_scheduler_state(self) -> None:
        _initialize_paged_scheduler(self.scheduler)
        request = _make_request("diffusion-kv")
        prepared_layout = object()
        request.prepared_layout = prepared_layout
        kv_request = DiffusionKVRequest(
            "diffusion-kv/diffusion-kv/0",
            sequence_id=0,
            prefix_len=4,
            target_len=8,
            seq_len=16,
        )
        request.diffusion_kv_requests = (kv_request,)

        self.scheduler.add_request(request)
        state = self.scheduler.get_request_state(request.request_id)
        scheduler_output = self.scheduler.schedule()

        assert state is not None
        assert state.diffusion_kv_requests == (kv_request,)
        assert request.diffusion_kv_requests is None
        assert scheduler_output.scheduled_new_reqs[0].req.prepared_layout is prepared_layout
        metadata = scheduler_output.scheduled_new_reqs[0].diffusion_kv_metadata
        assert metadata is not None
        assert metadata.request_id == request.request_id
        assert len(metadata.sequences[0].block_ids[0]) == 4

    def test_diffusion_kv_publishes_only_after_successful_completion(self) -> None:
        _initialize_paged_scheduler(self.scheduler, enable_prefix_caching=True)
        first = _make_request("publish-success")
        _attach_diffusion_kv(first, cache_token_ids=range(4))
        self.scheduler.add_request(first)
        first_schedule = self.scheduler.schedule()
        assert self.scheduler.update_from_output(first_schedule, _make_request_output(first.request_id)) == {
            first.request_id
        }

        warm = _make_request("publish-warm")
        _attach_diffusion_kv(warm, cache_token_ids=range(4))
        self.scheduler.add_request(warm)
        warm_schedule = self.scheduler.schedule()
        metadata = warm_schedule.scheduled_new_reqs[0].diffusion_kv_metadata
        assert metadata is not None
        assert metadata.sequences[0].cached_prefix_len == 4

    @pytest.mark.parametrize("boundaries", [(8, 4), (8, 0), (0, 8), (4, 8), (8, 8), (4, 4), (0, 0)])
    @pytest.mark.parametrize("num_branches", [1, 2])
    def test_diffusion_kv_batches_only_matching_prefix_boundaries(self, boundaries, num_branches) -> None:
        _initialize_paged_scheduler(self.scheduler, max_num_seqs=2, enable_prefix_caching=True)
        manager = self.scheduler._diffusion_kv_manager
        assert manager is not None
        pool = manager.native_manager.block_pool
        empty_free_blocks = pool.get_num_free_blocks()

        warmup = _make_request("warmup")
        _attach_diffusion_kv(warmup, seq_len=12, prefix_len=8, cache_token_ids=range(8))
        self.scheduler.add_request(warmup)
        self.scheduler.update_from_output(self.scheduler.schedule(), _make_request_output("warmup"))

        for request_id, boundary in zip(("first", "second"), boundaries):
            request = _make_request(request_id)
            # Each request's CFG branches share a boundary, but requests may not.
            tokens = tuple(range(boundary)) + tuple(range(100, 108 - boundary))
            request.diffusion_kv_requests = tuple(
                DiffusionKVRequest(
                    f"{request_id}/diffusion-kv/{branch}",
                    sequence_id=branch,
                    prefix_len=8,
                    target_len=4,
                    seq_len=12,
                    cache_token_ids=tokens,
                )
                for branch in range(num_branches)
            )
            self.scheduler.add_request(request)

        scheduled = self.scheduler.schedule()
        matching = boundaries[0] == boundaries[1]
        expected_ids = ["first", "second"] if matching else ["first"]
        assert _new_ids(scheduled) == expected_ids
        assert {
            sequence.cached_prefix_len
            for req in scheduled.scheduled_new_reqs
            for sequence in req.diffusion_kv_metadata.sequences
        } == {boundaries[0]}

        if not matching:
            second_state = self.scheduler.get_request_state("second")
            assert second_state.status is DiffusionRequestStatus.WAITING
            assert not manager.has_request("second")
            # Retrying admission cannot leak reservations or publish its suffix.
            free_blocks = pool.get_num_free_blocks()
            for _ in range(3):
                retry = self.scheduler.schedule()
                assert _new_ids(retry) == [] and _cached_ids(retry) == ["first"]
                assert pool.get_num_free_blocks() == free_blocks
                assert not manager.has_request("second")
                for row in second_state.diffusion_kv_requests:
                    assert row.num_computed_tokens == 0
                    assert manager.native_manager.get_computed_blocks(row)[1] == boundaries[1]

        self.scheduler.update_from_output(
            scheduled,
            BatchRunnerOutput.from_list([_make_request_output(req_id) for req_id in expected_ids]),
        )
        if not matching:
            next_wave = self.scheduler.schedule()
            assert _new_ids(next_wave) == ["second"]
            assert next_wave.scheduled_new_reqs[0].diffusion_kv_metadata.sequences[0].cached_prefix_len == boundaries[1]
            self.scheduler.update_from_output(next_wave, _make_request_output("second"))
        assert not self.scheduler.has_requests()
        assert pool.get_num_free_blocks() == empty_free_blocks

    def test_deferred_allocation_is_not_registered_for_transfer(self, mocker) -> None:
        _initialize_paged_scheduler(self.scheduler, max_num_seqs=2)
        manager = self.scheduler._diffusion_kv_manager
        connector = mocker.Mock()
        connector.get_num_new_matched_tokens.return_value = (4, True)
        self.scheduler._kv_connector = connector
        # Model a compatibility decision that needs the completed lookup.
        can_schedule = self.scheduler._can_schedule_waiting
        mocker.patch.object(
            self.scheduler,
            "_can_schedule_waiting",
            side_effect=lambda state: (
                can_schedule(state) and not (state.request_id == "deferred" and manager.has_request("deferred"))
            ),
        )
        for request_id in ("admitted", "deferred"):
            request = _make_request(request_id)
            _attach_diffusion_kv(request)
            request.diffusion_kv_requests[0].prompt_token_ids = [1, 2, 3, 4]
            request.kv_transfer_params = {"num_transfer_tokens": 4}
            self.scheduler.add_request(request)

        assert _new_ids(self.scheduler.schedule()) == ["admitted"]
        assert connector.update_state_after_alloc.call_count == 1
        assert not manager.has_request("deferred")
        assert "deferred" not in self.scheduler._kv_request_generations
        assert "deferred" not in self.scheduler._kv_loading_request_ids
        assert "deferred/diffusion-kv/0" not in self.scheduler._kv_transfer_request_ids
        assert self.scheduler.get_request_state("deferred").status is DiffusionRequestStatus.WAITING

    def test_diffusion_kv_deferred_request_can_be_cancelled(self) -> None:
        _initialize_paged_scheduler(self.scheduler, max_num_seqs=2, enable_prefix_caching=True)
        manager = self.scheduler._diffusion_kv_manager
        pool = manager.native_manager.block_pool
        empty_free_blocks = pool.get_num_free_blocks()
        for request_id, tokens in (("warmup", range(4)), ("hit", range(4)), ("miss", range(10, 14))):
            request = _make_request(request_id)
            _attach_diffusion_kv(request, cache_token_ids=tokens)
            self.scheduler.add_request(request)
            if request_id == "warmup":
                self.scheduler.update_from_output(self.scheduler.schedule(), _make_request_output("warmup"))

        scheduled = self.scheduler.schedule()
        assert _new_ids(scheduled) == ["hit"]
        self.scheduler.finish_requests("miss", DiffusionRequestStatus.FINISHED_ABORTED)
        self.scheduler.update_from_output(scheduled, _make_request_output("hit", error="worker failed"))
        assert not manager.has_request("miss")
        assert not self.scheduler.has_requests()
        assert pool.get_num_free_blocks() == empty_free_blocks

    def test_diffusion_kv_preempted_request_keeps_reservation_when_deferred(self) -> None:
        _initialize_paged_scheduler(self.scheduler, max_num_seqs=2, enable_prefix_caching=True)
        manager = self.scheduler._diffusion_kv_manager
        warmup = _make_request("warmup")
        _attach_diffusion_kv(warmup, cache_token_ids=range(4))
        self.scheduler.add_request(warmup)
        self.scheduler.update_from_output(self.scheduler.schedule(), _make_request_output("warmup"))

        hit = _make_request("hit")
        _attach_diffusion_kv(hit, cache_token_ids=range(4))
        self.scheduler.add_request(hit)
        self.scheduler.schedule()
        miss = _make_request("miss")
        _attach_diffusion_kv(miss, cache_token_ids=range(10, 14))
        self.scheduler.add_request(miss)
        # Install retained state as if this request were resuming an earlier wave.
        miss_state = self.scheduler.get_request_state("miss")
        miss_state.status = DiffusionRequestStatus.PREEMPTED
        miss_metadata = manager.reserve_request("miss", miss_state.diffusion_kv_requests)
        assert _cached_ids(self.scheduler.schedule()) == ["hit"]
        assert self.scheduler.get_request_state("miss").status is DiffusionRequestStatus.PREEMPTED
        assert manager.get_metadata("miss") is miss_metadata
        self.scheduler.finish_requests("hit", DiffusionRequestStatus.FINISHED_ABORTED)
        assert _cached_ids(self.scheduler.schedule()) == ["miss"]
        assert manager.get_metadata("miss") is miss_metadata
        self.scheduler.close()

    @pytest.mark.parametrize(
        "terminal_output",
        [
            pytest.param(
                _make_request_output("publish-error", error="worker failed"),
                id="error",
            ),
            pytest.param(_make_aborted_request_output("publish-abort"), id="abort"),
        ],
    )
    def test_diffusion_kv_does_not_publish_failed_or_aborted_request(
        self,
        terminal_output: RunnerOutput,
    ) -> None:
        _initialize_paged_scheduler(self.scheduler, enable_prefix_caching=True)
        first = _make_request(terminal_output.request_id)
        _attach_diffusion_kv(first, cache_token_ids=range(4))
        self.scheduler.add_request(first)
        first_schedule = self.scheduler.schedule()
        assert self.scheduler.update_from_output(first_schedule, terminal_output) == {first.request_id}

        warm = _make_request(f"{first.request_id}-warm")
        _attach_diffusion_kv(warm, cache_token_ids=range(4))
        self.scheduler.add_request(warm)
        warm_schedule = self.scheduler.schedule()
        metadata = warm_schedule.scheduled_new_reqs[0].diffusion_kv_metadata
        assert metadata is not None
        assert metadata.sequences[0].cached_prefix_len == 0

    def test_diffusion_kv_capacity_backpressures_fifo_until_blocks_are_freed(self) -> None:
        _initialize_paged_scheduler(self.scheduler, num_blocks=3, max_num_seqs=2)
        first_request = _make_request("first")
        second_request = _make_request("second")
        _attach_diffusion_kv(first_request)
        _attach_diffusion_kv(second_request)
        self.scheduler.add_request(first_request)
        self.scheduler.add_request(second_request)

        first_output = self.scheduler.schedule()

        assert _new_ids(first_output) == ["first"]
        assert first_output.num_waiting_reqs == 1

        self.scheduler.update_from_output(first_output, _make_request_output("first"))
        second_output = self.scheduler.schedule()

        assert _new_ids(second_output) == ["second"]
        assert second_output.num_waiting_reqs == 0
        # The same output carries both the release and the newly admitted block
        # table; the future Worker data plane must process finished ids first.
        assert second_output.finished_req_ids == {"first"}
        assert second_output.scheduled_new_reqs[0].diffusion_kv_metadata is not None

    def test_impossible_diffusion_kv_capacity_finishes_only_that_request(self) -> None:
        _initialize_paged_scheduler(self.scheduler, num_blocks=2, max_num_seqs=2)
        impossible = _make_request("impossible")
        schedulable = _make_request("schedulable")
        _attach_diffusion_kv(impossible, seq_len=8)
        schedulable.diffusion_kv_requests = (
            DiffusionKVRequest(
                "schedulable/diffusion-kv/0",
                sequence_id=0,
                prefix_len=0,
                target_len=4,
                seq_len=4,
            ),
        )
        self.scheduler.add_request(impossible)
        self.scheduler.add_request(schedulable)

        sched_output = self.scheduler.schedule()

        failed_state = self.scheduler.get_request_state("impossible")
        assert failed_state is not None
        assert failed_state.status == DiffusionRequestStatus.FINISHED_ERROR
        assert failed_state.error is not None
        assert "cannot fit even when the block pool is empty" in failed_state.error
        assert sched_output.finished_req_ids == {"impossible"}
        assert _new_ids(sched_output) == ["schedulable"]

        finished = self.scheduler.update_from_output(
            sched_output,
            _make_request_output("schedulable"),
        )

        assert finished == {"impossible", "schedulable"}

    def test_impossible_diffusion_kv_capacity_does_not_block_waiters_under_load(self) -> None:
        _initialize_paged_scheduler(self.scheduler, num_blocks=4, max_num_seqs=2)
        running = _make_request("running")
        _attach_diffusion_kv(running)
        self.scheduler.add_request(running)
        assert _new_ids(self.scheduler.schedule()) == ["running"]

        impossible = _make_request("impossible")
        impossible.diffusion_kv_requests = tuple(
            DiffusionKVRequest(
                f"impossible/diffusion-kv/{sequence_id}",
                sequence_id=sequence_id,
                prefix_len=0,
                target_len=4,
                seq_len=4,
            )
            for sequence_id in range(4)
        )
        schedulable = _make_request("schedulable")
        schedulable.diffusion_kv_requests = (
            DiffusionKVRequest(
                "schedulable/diffusion-kv/0",
                sequence_id=0,
                prefix_len=0,
                target_len=4,
                seq_len=4,
            ),
        )
        self.scheduler.add_request(impossible)
        self.scheduler.add_request(schedulable)

        sched_output = self.scheduler.schedule()

        failed_state = self.scheduler.get_request_state("impossible")
        assert failed_state is not None
        assert failed_state.status == DiffusionRequestStatus.FINISHED_ERROR
        assert failed_state.error is not None
        assert "required_blocks=4, available_blocks=3" in failed_state.error
        assert sched_output.finished_req_ids == {"impossible"}
        assert _new_ids(sched_output) == ["schedulable"]

    def test_diffusion_kv_internal_allocation_error_is_request_scoped(self, monkeypatch) -> None:
        _initialize_paged_scheduler(self.scheduler)
        request = _make_request("native-error")
        _attach_diffusion_kv(request)
        self.scheduler.add_request(request)
        manager = self.scheduler._diffusion_kv_manager
        assert manager is not None
        reserve_request = manager.reserve_request
        next_request = _make_request("after-error")
        _attach_diffusion_kv(next_request)
        self.scheduler.add_request(next_request)

        def raise_native_error(*args, **kwargs):
            if args[0] == "native-error":
                raise ValueError("native allocation bug")
            return reserve_request(*args, **kwargs)

        monkeypatch.setattr(
            manager,
            "reserve_request",
            raise_native_error,
        )

        output = self.scheduler.schedule()
        state = self.scheduler.get_request_state("native-error")
        assert state.status == DiffusionRequestStatus.FINISHED_ERROR
        assert state.error == "native allocation bug"
        assert output.finished_req_ids == {"native-error"}
        assert _new_ids(output) == ["after-error"]
        assert not manager.has_request("native-error")

    @pytest.mark.parametrize("head_outcome", ["error", "deferred"])
    def test_drr_does_not_charge_budget_for_unadmitted_head(self, mocker: MockerFixture, head_outcome: str) -> None:
        _initialize_paged_scheduler(
            self.scheduler,
            num_blocks=2,
            max_num_batched_tokens=4096,
            diffusion_batching_config={
                "policy": "compute_budget",
            },
        )
        slow = OmniDiffusionRequest(
            prompt="prompt_slow",
            sampling_params=OmniDiffusionSamplingParams(height=512, width=512, num_inference_steps=1),
            request_id="slow",
        )
        _attach_diffusion_kv(slow, seq_len=8)
        ready = OmniDiffusionRequest(
            prompt="prompt_ready",
            sampling_params=OmniDiffusionSamplingParams(height=512, width=512),
            request_id="ready",
        )
        _attach_diffusion_kv(ready, seq_len=4, prefix_len=0)
        if head_outcome == "deferred":
            connector = mocker.Mock()
            connector.get_num_new_matched_tokens.side_effect = lambda request, _num_computed: (
                (None, False) if request.request_id.startswith("slow/") else (0, False)
            )
            connector.request_finished.return_value = (False, None)
            self.scheduler._kv_connector = connector
        self.scheduler.add_request(slow)
        self.scheduler.add_request(ready)

        # Give slow the highest DRR score so the budgeted loop tries it first
        # regardless of how admission resolves it.
        slow_state = self.scheduler.get_request_state("slow")
        assert slow_state is not None
        slow_state.queued_at = time.perf_counter() - 1.0

        output = self.scheduler.schedule()

        # slow never entered the batch, so it must not consume the budget:
        # ready (1024 units) still fits the 4096-unit budget.
        assert _new_ids(output) == ["ready"]
        if head_outcome == "error":
            assert slow_state.status == DiffusionRequestStatus.FINISHED_ERROR
            assert output.finished_req_ids == {"slow"}
        else:
            assert slow_state.status == DiffusionRequestStatus.WAITING
            assert output.finished_req_ids == set()

    def test_drr_token_budget_is_clamped_to_paged_kv_capacity(self) -> None:
        """An explicit budget larger than the paged KV capacity must not over-admit."""
        _initialize_paged_scheduler(
            self.scheduler,
            num_blocks=8,
            kv_max_num_batched_tokens=2048,
            max_num_batched_tokens=8192,
            diffusion_batching_config={
                "policy": "compute_budget",
            },
        )
        req_ids = []
        for i in range(3):
            request = OmniDiffusionRequest(
                prompt=f"prompt_{i}",
                sampling_params=OmniDiffusionSamplingParams(height=512, width=512),
                request_id=f"req-{i}",
            )
            _attach_diffusion_kv(request)
            self.scheduler.add_request(request)
            req_ids.append(f"req-{i}")

        output = self.scheduler.schedule()

        # Each 512x512 request costs 1024 tokens; the requested 8192-token
        # budget is clamped to the 2048-token paged KV capacity, so only two
        # requests fit.
        assert _new_ids(output) == req_ids[:2]
        assert output.num_running_reqs == 2
        assert output.num_waiting_reqs == 1

    def test_apply_token_budget_replaces_the_session_budget_in_dense_mode(self) -> None:
        """An applied budget is used as-is: dense mode defines no token-counted capacity."""
        self.scheduler.initialize(
            _scheduler_config(
                max_num_batched_tokens=2048,
                diffusion_batching_config={"policy": "compute_budget"},
            )
        )
        req_ids = [
            self.scheduler.add_request(
                OmniDiffusionRequest(
                    prompt=f"prompt_{i}",
                    sampling_params=OmniDiffusionSamplingParams(height=512, width=512),
                    request_id=f"req-{i}",
                )
            )
            for i in range(4)
        ]

        first = self.scheduler.schedule()
        assert _new_ids(first) == req_ids[:2]
        assert first.num_waiting_reqs == 2

        self.scheduler.apply_token_budget(4096)
        second = self.scheduler.schedule()

        assert _new_ids(second) == req_ids[2:]
        assert second.num_running_reqs == 4
        assert second.num_waiting_reqs == 0

    @pytest.mark.parametrize("action", ["abort", "timeout", "preempt"])
    def test_diffusion_kv_loading_defers_free_and_blocks_preempt(self, mocker: MockerFixture, action: str) -> None:
        _initialize_paged_scheduler(self.scheduler, num_blocks=5)
        connector = mocker.Mock()
        connector.get_num_new_matched_tokens.return_value = (4, True)
        connector.request_finished.return_value = (False, None)
        self.scheduler._kv_connector = connector
        request = _make_request("loading")
        request.diffusion_kv_requests = tuple(
            DiffusionKVRequest(
                f"loading/diffusion-kv/{i}",
                sequence_id=i,
                prefix_len=4,
                target_len=4,
                seq_len=8,
                prompt_token_ids=[1, 2, 3, 4],
            )
            for i in range(2)
        )
        request.kv_transfer_params = {"num_transfer_tokens": 4, "do_remote_prefill": True}
        manager = self.scheduler._diffusion_kv_manager
        assert manager is not None
        pool = manager.native_manager.block_pool
        initial_free_blocks = pool.get_num_free_blocks()
        self.scheduler.add_request(request)
        scheduled = self.scheduler.schedule()
        internal_ids = {f"loading/diffusion-kv/{i}" for i in range(2)}
        assert scheduled.kv_transfer_request_ids == internal_ids
        assert pool.get_num_free_blocks() == initial_free_blocks - 4
        metadata = manager.get_metadata("loading")
        state = self.scheduler.get_request_state("loading")
        free_request = mocker.spy(manager, "free_request")

        if action == "abort":
            self.scheduler.finish_requests("loading", DiffusionRequestStatus.FINISHED_ABORTED)
        elif action == "timeout":
            assert self.scheduler.fail_incomplete_kv_loads(internal_ids) == {"loading"}
            assert state.error == "Timed out receiving diffusion KV"
        if action != "preempt":
            assert state.is_finished()
            assert self.scheduler.pop_request_state("loading") is state
            with pytest.raises(ValueError, match="already active"):
                self.scheduler.add_request(request)
            assert self.scheduler.get_diffusion_kv_cleanup_targets(["loading"]) == []

        # Empty, unrelated, and partial completion retain both CFG rows even
        # after the frontend has consumed and popped the terminal request.
        for finished in (set(), {"other/diffusion-kv/0"}, {"loading/diffusion-kv/0"}):
            self.scheduler.update_kv_connector_output(KVConnectorOutput(finished_recving=finished))
            assert "loading" in self.scheduler._kv_loading_request_ids
            assert self.scheduler.preempt_request("loading") is False
            assert not self.scheduler.completed_kv_drains()
            assert manager.has_request("loading")
            assert manager.get_metadata("loading") == metadata
            assert pool.get_num_free_blocks() == initial_free_blocks - 4
            free_request.assert_not_called()
            connector.request_finished.assert_not_called()

        # CFG completion may arrive in different polls, after rank aggregation.
        self.scheduler.update_kv_connector_output(KVConnectorOutput(finished_recving={"loading/diffusion-kv/1"}))
        assert "loading" not in self.scheduler._kv_loading_request_ids
        if action == "preempt":
            assert self.scheduler.preempt_request("loading") is True
            assert state.status == DiffusionRequestStatus.PREEMPTED
            assert manager.get_metadata("loading") == metadata
            self.scheduler.finish_requests("loading", DiffusionRequestStatus.FINISHED_ABORTED)
        else:
            assert self.scheduler.completed_kv_drains() == {"loading"}
            assert self.scheduler.get_diffusion_kv_cleanup_targets(["loading"]) == [
                ("loading", metadata.allocation_generation)
            ]
            self.scheduler.release_kv_drains({"loading"})
        assert not self.scheduler._running and not self.scheduler._waiting
        assert self.scheduler._kv_finished_request_ids == internal_ids
        assert connector.request_finished.call_count == 2
        free_request.assert_called_once_with("loading")
        assert not manager.has_request("loading")
        assert pool.get_num_free_blocks() == initial_free_blocks

    @pytest.mark.parametrize("cancel", [False, True])
    def test_engine_timeout_keeps_serving_and_reclaims_late_receive(self, mocker, cancel):
        _initialize_paged_scheduler(self.scheduler, num_blocks=16, max_num_seqs=2)
        connector = mocker.Mock()
        connector.get_num_new_matched_tokens.return_value = (4, True)
        connector.request_finished.return_value = (False, None)
        self.scheduler._kv_connector = connector
        for rid in ("slow", "ready"):
            req = _make_request(rid)
            _attach_diffusion_kv(req)
            req.diffusion_kv_requests[0].prompt_token_ids = [1, 2, 3, 4]
            req.kv_transfer_params = {"num_transfer_tokens": 4, "do_remote_prefill": True}
            self.scheduler.add_request(req)
        scheduled = self.scheduler.schedule()
        engine = object.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine.scheduler = self.scheduler
        engine.od_config = SimpleNamespace(diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER)
        engine.abort_queue = queue.Queue()
        engine._cv = threading.Condition()
        if cancel:
            engine.abort_queue.put("slow")
        engine.executor = mocker.Mock()
        engine.executor.prepare_kv_for_forward.side_effect = [
            KVConnectorOutput(finished_recving={"ready/diffusion-kv/0"}),
            KVConnectorOutput(finished_recving={"slow/diffusion-kv/0"}),
        ]
        fail_engine = mocker.patch.object(engine, "_fail_engine")
        engine._prepare_kv_for_forward(scheduled)
        assert scheduled.scheduled_request_ids == ["ready"]
        assert scheduled.finished_req_ids == {"slow"}
        expected_status = DiffusionRequestStatus.FINISHED_ABORTED if cancel else DiffusionRequestStatus.FINISHED_ERROR
        assert self.scheduler.get_request_state("slow").status == expected_status
        assert self.scheduler._diffusion_kv_manager.has_request("slow")
        engine._remove_diffusion_kv_requests(["slow"])
        engine.executor.remove_diffusion_kv_requests.assert_not_called()
        self.scheduler.pop_request_state("slow")
        generation = self.scheduler._kv_request_generations["slow"]
        engine._prepare_kv_for_forward(self.scheduler.schedule())
        engine.executor.remove_diffusion_kv_requests.assert_called_once_with([("slow", generation)])
        assert not self.scheduler._diffusion_kv_manager.has_request("slow")
        assert self.scheduler._diffusion_kv_manager.has_request("ready")
        fail_engine.assert_not_called()

    def test_slow_kv_match_does_not_block_later_request(self, mocker):
        _initialize_paged_scheduler(self.scheduler, max_num_seqs=2)
        connector = mocker.Mock()
        connector.get_num_new_matched_tokens.side_effect = lambda req, _: (
            (None, False) if req.request_id.startswith("slow/") else (0, False)
        )
        self.scheduler._kv_connector = connector
        for rid in ("slow", "ready"):
            request = _make_request(rid)
            _attach_diffusion_kv(request)
            self.scheduler.add_request(request)
        output = self.scheduler.schedule()
        assert _new_ids(output) == ["ready"]
        assert list(self.scheduler._waiting) == ["slow"]

    def test_diffusion_kv_preemption_retains_allocation(self) -> None:
        _initialize_paged_scheduler(self.scheduler, num_blocks=3)
        request = _make_request("preempted")
        _attach_diffusion_kv(request)
        self.scheduler.add_request(request)
        self.scheduler.schedule()
        manager = self.scheduler._diffusion_kv_manager
        assert manager is not None
        metadata = manager.get_metadata("preempted")

        assert self.scheduler.preempt_request("preempted") is True
        resumed_output = self.scheduler.schedule()

        assert resumed_output.scheduled_new_reqs == []
        assert _cached_ids(resumed_output) == ["preempted"]
        assert manager.get_metadata("preempted") == metadata

    @pytest.mark.parametrize(
        "status",
        [
            DiffusionRequestStatus.FINISHED_COMPLETED,
            DiffusionRequestStatus.FINISHED_ABORTED,
            DiffusionRequestStatus.FINISHED_ERROR,
        ],
    )
    def test_diffusion_kv_terminal_status_releases_allocation(self, status: DiffusionRequestStatus) -> None:
        _initialize_paged_scheduler(self.scheduler, num_blocks=3)
        request = _make_request("terminal")
        _attach_diffusion_kv(request)
        self.scheduler.add_request(request)
        self.scheduler.schedule()
        manager = self.scheduler._diffusion_kv_manager
        assert manager is not None
        assert manager.has_request("terminal") is True

        self.scheduler.finish_requests("terminal", status)

        assert manager.has_request("terminal") is False

    def test_paged_scheduler_rejects_missing_kv_request(self) -> None:
        _initialize_paged_scheduler(self.scheduler)
        request = _make_request("diffusion-kv")

        with pytest.raises(ValueError, match="did not produce DiffusionKVRequest"):
            self.scheduler.add_request(request)

    @pytest.mark.parametrize(
        ("owner_name", "field_name"),
        [
            ("request", "past_key_values"),
            ("sampling_params", "past_key_values"),
            ("sampling_params", "cfg_text_past_key_values"),
            ("sampling_params", "cfg_img_past_key_values"),
            ("sampling_params", "cfg_branch_past_key_values"),
        ],
    )
    def test_diffusion_kv_request_rejects_legacy_dense_kv(self, owner_name: str, field_name: str) -> None:
        _initialize_paged_scheduler(self.scheduler)
        request = _make_request("diffusion-kv")
        owner = request if owner_name == "request" else request.sampling_params
        setattr(owner, field_name, object())
        request.diffusion_kv_requests = (
            DiffusionKVRequest(
                "diffusion-kv/diffusion-kv/0",
                sequence_id=0,
                prefix_len=4,
                target_len=8,
                seq_len=16,
            ),
        )

        with pytest.raises(ValueError, match=rf"{owner_name}\.{field_name}"):
            self.scheduler.add_request(request)

    def test_dense_scheduler_rejects_scheduler_only_kv_request(self) -> None:
        request = _make_request("dense-kv-request")
        request.diffusion_kv_requests = (
            DiffusionKVRequest(
                "dense-kv-request/diffusion-kv/0",
                sequence_id=0,
                prefix_len=4,
                target_len=8,
                seq_len=16,
            ),
        )

        with pytest.raises(ValueError, match="dense_legacy request unexpectedly contains"):
            self.scheduler.add_request(request)

    def test_dense_scheduler_accepts_legacy_dense_kv(self) -> None:
        request = _make_request("dense-kv")
        request.sampling_params.past_key_values = object()

        request_id = self.scheduler.add_request(request)

        assert request_id == request.request_id

    def test_error_output_marks_finished_error(self) -> None:
        req_id = self.scheduler.add_request(_make_request("err"))

        sched_output = self.scheduler.schedule()
        finished = self.scheduler.update_from_output(
            sched_output,
            _make_request_output(req_id, error="worker failed"),
        )

        assert finished == {req_id}
        state = self.scheduler.get_request_state(req_id)
        assert state.status == DiffusionRequestStatus.FINISHED_ERROR
        assert state.error == "worker failed"

    def test_empty_output_without_error_marks_completed(self) -> None:
        req_id = self.scheduler.add_request(_make_request("empty"))

        sched_output = self.scheduler.schedule()
        finished = self.scheduler.update_from_output(sched_output, _make_request_output(req_id))

        assert finished == {req_id}
        assert self.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.FINISHED_COMPLETED

    def test_streaming_output_keeps_request_running_until_final_chunk(self) -> None:
        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config())
        req_id = scheduler.add_request(_make_request("stream"))

        sched_output = scheduler.schedule()
        chunk = RunnerOutput(
            request_id=req_id,
            step_index=1,
            finished=False,
            result=DiffusionOutput(output="chunk-0", finished=False, chunk_index=0, total_chunks=2),
        )
        finished = scheduler.update_from_output(sched_output, chunk)

        assert finished == set()
        assert scheduler.get_request_state(req_id).status == DiffusionRequestStatus.RUNNING
        assert scheduler.has_requests() is True

        final_chunk = RunnerOutput(
            request_id=req_id,
            step_index=2,
            finished=True,
            result=DiffusionOutput(output="chunk-1", finished=True, chunk_index=1, total_chunks=2),
        )
        finished = scheduler.update_from_output(sched_output, final_chunk)

        assert finished == {req_id}
        assert scheduler.get_request_state(req_id).status == DiffusionRequestStatus.FINISHED_COMPLETED

    def test_fifo_single_request_scheduling(self) -> None:
        req_id_a = self.scheduler.add_request(_make_request("a"))
        req_id_b = self.scheduler.add_request(_make_request("b"))

        first = self.scheduler.schedule()
        assert _new_ids(first) == [req_id_a]
        assert _cached_ids(first) == []
        assert first.num_running_reqs == 1
        assert first.num_waiting_reqs == 1

        # Request A is still running; scheduling again should not pull B.
        second = self.scheduler.schedule()
        assert _new_ids(second) == []
        assert _cached_ids(second) == [req_id_a]
        assert second.num_running_reqs == 1
        assert second.num_waiting_reqs == 1

        self.scheduler.update_from_output(first, _make_request_output(req_id_a))

        third = self.scheduler.schedule()
        assert _new_ids(third) == [req_id_b]
        assert _cached_ids(third) == []
        assert third.num_running_reqs == 1
        assert third.num_waiting_reqs == 0

    def test_records_initial_scheduler_queue_wait(self, mocker: MockerFixture) -> None:
        # Clock reads: enqueue, then the queue-wait record (FIFO policy).
        perf_counter = mocker.patch(
            "vllm_omni.diffusion.sched.base_scheduler.time.perf_counter",
            side_effect=[10.0, 10.125],
        )
        request = _make_step_request("queue-wait", num_inference_steps=2)

        self.scheduler.add_request(request)
        self.scheduler.schedule()

        assert request.scheduler_queue_wait_ms == pytest.approx(125.0)
        assert perf_counter.call_count == 2

    def test_batches_compatible_requests_up_to_max_num_seqs(self) -> None:
        scheduler = RequestScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))

        req_id_a = scheduler.add_request(
            _make_step_request(
                "a",
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1, seed=123),
            )
        )
        req_id_b = scheduler.add_request(
            _make_step_request(
                "b",
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1, seed=123),
            )
        )

        sched_output = scheduler.schedule()

        assert _new_ids(sched_output) == [req_id_a, req_id_b]
        assert sched_output.num_running_reqs == 2
        assert sched_output.num_waiting_reqs == 0

    def test_batches_incompatible_request_sampling_params_separately(self) -> None:
        scheduler = RequestScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))

        req_id_a = scheduler.add_request(
            _make_step_request(
                "a", num_inference_steps=2, sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2, seed=123)
            )
        )
        scheduler.add_request(
            _make_step_request(
                "b", num_inference_steps=4, sampling_params=OmniDiffusionSamplingParams(num_inference_steps=4, seed=123)
            )
        )
        # c is compatible with a, but FIFO preserves arrival order and stops at
        # the incompatible b instead of skipping it to fill the batch.
        scheduler.add_request(
            _make_step_request(
                "c", num_inference_steps=2, sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2, seed=123)
            )
        )

        first = scheduler.schedule()

        assert _new_ids(first) == [req_id_a]
        assert first.num_running_reqs == 1
        assert first.num_waiting_reqs == 2

    def test_batches_different_quality_levels_separately(self) -> None:
        scheduler = RequestScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))

        high = scheduler.add_request(
            _make_step_request(
                "high",
                sampling_params=OmniDiffusionSamplingParams(
                    num_inference_steps=2,
                    quality="high",
                ),
            )
        )
        scheduler.add_request(
            _make_step_request(
                "lossless",
                sampling_params=OmniDiffusionSamplingParams(
                    num_inference_steps=2,
                    quality="lossless",
                ),
            )
        )

        first = scheduler.schedule()

        assert _new_ids(first) == [high]
        assert first.num_running_reqs == 1
        assert first.num_waiting_reqs == 1

    def test_batches_omitted_and_explicit_lossless_separately(self) -> None:
        scheduler = RequestScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))

        omitted = scheduler.add_request(
            _make_step_request(
                "omitted",
                sampling_params=OmniDiffusionSamplingParams(
                    num_inference_steps=2,
                ),
            )
        )
        scheduler.add_request(
            _make_step_request(
                "explicit",
                sampling_params=OmniDiffusionSamplingParams(
                    num_inference_steps=2,
                    quality="lossless",
                ),
            )
        )

        first = scheduler.schedule()

        assert _new_ids(first) == [omitted]
        assert first.num_running_reqs == 1
        assert first.num_waiting_reqs == 1

    def test_batches_incompatible_pipeline_conditions_separately(self) -> None:
        scheduler = RequestScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))

        request_a = OmniDiffusionRequest(
            prompt="a",
            sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2, seed=123),
            request_id="a",
            batch_compatibility_key=("wan22_s2v_condition", True),
        )
        request_b = OmniDiffusionRequest(
            prompt="b",
            sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2, seed=456),
            request_id="b",
            batch_compatibility_key=("wan22_s2v_condition", False),
        )
        scheduler.add_request(request_a)
        scheduler.add_request(request_b)

        first = scheduler.schedule()

        assert _new_ids(first) == ["a"]
        assert first.num_running_reqs == 1
        assert first.num_waiting_reqs == 1

        scheduler.update_from_output(first, _make_request_output("a"))
        second = scheduler.schedule()

        assert _new_ids(second) == ["b"]
        assert second.num_running_reqs == 1
        assert second.num_waiting_reqs == 0

    def test_batches_different_request_local_seed_together(self) -> None:
        scheduler = RequestScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))

        req_id_a = scheduler.add_request(
            _make_step_request(
                "a",
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2, seed=123),
            )
        )
        req_id_b = scheduler.add_request(
            _make_step_request(
                "b",
                sampling_params=OmniDiffusionSamplingParams(num_inference_steps=2, seed=456),
            )
        )

        first = scheduler.schedule()

        assert _new_ids(first) == [req_id_a, req_id_b]
        assert first.num_running_reqs == 2
        assert first.num_waiting_reqs == 0

    @pytest.mark.parametrize(
        ("first_extra_args", "second_extra_args"),
        [
            ({"sample_solver": "unipc"}, {"sample_solver": "euler"}),
            ({"flow_shift": 3.0}, {"flow_shift": 5.0}),
            ({"sample_solver": "unipc"}, {}),
            ({"flow_shift": 3.0}, {}),
        ],
    )
    def test_batches_incompatible_wan_scheduler_structure_separately(
        self,
        first_extra_args: dict,
        second_extra_args: dict,
    ) -> None:
        scheduler = RequestScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))
        first_id = scheduler.add_request(
            _make_step_request(
                "a",
                sampling_params=OmniDiffusionSamplingParams(
                    num_inference_steps=2,
                    extra_args=first_extra_args,
                ),
            )
        )
        scheduler.add_request(
            _make_step_request(
                "b",
                sampling_params=OmniDiffusionSamplingParams(
                    num_inference_steps=2,
                    extra_args=second_extra_args,
                ),
            )
        )

        first = scheduler.schedule()

        assert _new_ids(first) == [first_id]
        assert first.num_running_reqs == 1
        assert first.num_waiting_reqs == 1

    @pytest.mark.parametrize(
        ("c_shape", "expected_first", "expected_second"),
        [
            # c is incompatible with the aged b (1024x768): the homogeneous
            # batch gate keeps the step single-key, so b is admitted alone and
            # a + c fill the next step.
            ((1024, 1024), ["b"], ["a", "c"]),
            # c is compatible with b: unlike FIFO, DRR keeps scanning past the
            # incompatible a and admits c in the same step.
            ((1024, 768), ["b", "c"], ["a"]),
        ],
    )
    def test_drr_fills_batch_with_compatible_candidates(
        self, c_shape: tuple[int, int], expected_first: list[str], expected_second: list[str]
    ) -> None:
        scheduler = RequestScheduler()
        scheduler.initialize(
            _scheduler_config(
                max_num_batched_tokens=10240,
                diffusion_batching_config={
                    "policy": "compute_budget",
                },
            )
        )

        req_ids = {
            request_id: scheduler.add_request(
                OmniDiffusionRequest(
                    prompt=f"prompt_{request_id}",
                    sampling_params=OmniDiffusionSamplingParams(height=height, width=width),
                    request_id=request_id,
                )
            )
            for request_id, (height, width) in {
                "a": (1024, 1024),
                "b": (1024, 768),
                "c": c_shape,
            }.items()
        }

        # Age b so its DRR score dominates the microsecond-scale ages of the
        # fresh requests; otherwise the ordering would be timing-dependent.
        state_b = scheduler.get_request_state(req_ids["b"])
        assert state_b is not None
        state_b.queued_at = time.perf_counter() - 1.0

        first = scheduler.schedule()

        assert _new_ids(first) == [req_ids[i] for i in expected_first]
        assert first.num_running_reqs == len(expected_first)
        assert first.num_waiting_reqs == 3 - len(expected_first)

        scheduler.update_from_output(
            first,
            BatchRunnerOutput.from_list([_make_request_output(req_ids[i]) for i in expected_first]),
        )
        second = scheduler.schedule()

        assert _new_ids(second) == [req_ids[i] for i in expected_second]
        assert second.num_waiting_reqs == 0

    def test_drr_charges_mixfusion_metadata_tokens_not_sampling_shape(self) -> None:
        """The prepared MixFusion grid is the admitted cost, not the raw sampling shape."""
        scheduler = RequestScheduler()
        scheduler.initialize(
            _scheduler_config(
                max_num_batched_tokens=4096,
                diffusion_batching_config={
                    "policy": "compute_budget",
                },
            )
        )

        for req_id in ("first", "second"):
            request = OmniDiffusionRequest(
                prompt=f"prompt_{req_id}",
                # Sampling says 1024x1024 (4096 tokens each); the prepared
                # request reports a 256-token grid instead.
                sampling_params=OmniDiffusionSamplingParams(height=1024, width=1024),
                request_id=req_id,
            )
            request.mixfusion_info = MixFusionRequestInfo(
                num_images=1,
                image_tokens=256,
                min_chunk_tokens=1,
                max_chunks=16,
            )
            scheduler.add_request(request)

        output = scheduler.schedule()

        assert _new_ids(output) == ["first", "second"]
        assert output.num_running_reqs == 2

    @pytest.mark.parametrize(
        ("budget", "sampling_fields"),
        [
            # Two outputs of one prompt occupy twice the admission budget.
            (2560, {"num_outputs_per_prompt": 2}),
            # A multi-frame request occupies the budget once per frame.
            (4096, {"num_frames": 4}),
        ],
        ids=["num_outputs_per_prompt", "num_frames"],
    )
    def test_drr_charges_tokens_per_output_and_frame(self, budget: int, sampling_fields: dict[str, int]) -> None:
        scheduler = RequestScheduler()
        scheduler.initialize(
            _scheduler_config(
                max_num_batched_tokens=budget,
                diffusion_batching_config={
                    "policy": "compute_budget",
                },
            )
        )

        req_heavy = scheduler.add_request(
            OmniDiffusionRequest(
                prompt="prompt_heavy",
                sampling_params=OmniDiffusionSamplingParams(
                    height=512,
                    width=512,
                    **sampling_fields,
                ),
                request_id="heavy",
            )
        )
        req_light = scheduler.add_request(
            OmniDiffusionRequest(
                prompt="prompt_light",
                sampling_params=OmniDiffusionSamplingParams(height=512, width=512),
                request_id="light",
            )
        )

        first = scheduler.schedule()

        # The heavy request alone fills the budget, so the light one waits.
        assert _new_ids(first) == [req_heavy]
        assert first.num_waiting_reqs == 1

        scheduler.update_from_output(first, _make_request_output(req_heavy))
        second = scheduler.schedule()

        assert _new_ids(second) == [req_light]

    def test_drr_rejects_request_without_resolved_shape_at_submission(self) -> None:
        """An unaccountable request fails when submitted, not mid-schedule."""
        scheduler = RequestScheduler()
        scheduler.initialize(
            _scheduler_config(
                max_num_batched_tokens=4096,
                diffusion_batching_config={
                    "policy": "compute_budget",
                },
            )
        )

        with pytest.raises(ValueError, match="no resolved output size"):
            scheduler.add_request(_make_request("no-shape"))

        assert scheduler.get_request_state("no-shape") is None

    def test_abort_request_for_waiting_and_running(self) -> None:
        req_id_a = self.scheduler.add_request(_make_request("a"))
        req_id_b = self.scheduler.add_request(_make_request("b"))

        # Abort waiting request.
        self.scheduler.finish_requests(req_id_b, DiffusionRequestStatus.FINISHED_ABORTED)
        state_b = self.scheduler.get_request_state(req_id_b)
        assert state_b.status == DiffusionRequestStatus.FINISHED_ABORTED

        first = self.scheduler.schedule()
        assert first.finished_req_ids == {req_id_b}
        # A should still run normally.
        assert _new_ids(first) == [req_id_a]

        # B is already marked finished aborted, scheduling again should not pull it.
        second = self.scheduler.schedule()
        assert second.finished_req_ids == set()

        # Abort running request.
        self.scheduler.finish_requests(req_id_a, DiffusionRequestStatus.FINISHED_ABORTED)
        state_a = self.scheduler.get_request_state(req_id_a)
        assert state_a.status == DiffusionRequestStatus.FINISHED_ABORTED

        assert self.scheduler.has_requests() is False
        assert self.scheduler.schedule().scheduled_request_ids == []

    def test_has_requests_state_transition(self) -> None:
        assert self.scheduler.has_requests() is False

        req_id = self.scheduler.add_request(_make_request("has"))
        assert self.scheduler.has_requests() is True

        sched_output = self.scheduler.schedule()
        assert self.scheduler.has_requests() is True

        self.scheduler.update_from_output(sched_output, _make_request_output(req_id))
        assert self.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.FINISHED_COMPLETED
        assert self.scheduler.has_requests() is False

    def test_request_id_is_scheduler_key(self) -> None:
        request = OmniDiffusionRequest(
            prompt="prompt_map_a",
            sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
            request_id="map-parent",
        )

        request_id = self.scheduler.add_request(request)

        assert request_id == "map-parent"
        state = self.scheduler.get_request_state("map-parent")
        assert state.request_id == "map-parent"

        self.scheduler.pop_request_state("map-parent")

        assert self.scheduler.get_request_state("map-parent") is None

    def test_duplicate_request_id_is_rejected(self) -> None:
        self.scheduler.add_request(_make_request("dup"))

        with pytest.raises(ValueError, match="request_id 'dup' is already active"):
            self.scheduler.add_request(_make_request("dup"))


class TestDiffusionEngine:
    def test_add_req_and_wait_for_response_single_path(self, mocker: MockerFixture) -> None:
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine.od_config = SimpleNamespace(streaming_output=False)
        engine.scheduler = RequestScheduler()
        engine.scheduler.initialize(_scheduler_config())
        engine._rpc_lock = threading.RLock()
        engine._cv = threading.Condition(engine._rpc_lock)
        engine._closed = False
        engine.abort_queue = queue.Queue()

        request = _make_request("engine")
        prepared_layout = object()

        def preprocess(req):
            req.prepared_layout = prepared_layout
            return req

        engine.pre_process_func = mocker.Mock(side_effect=preprocess)
        runner_output = _make_request_output("engine")
        engine.execute_fn = mocker.Mock(return_value=runner_output)

        output = engine.add_req_and_wait_for_response(request)

        assert output is runner_output.result
        engine.pre_process_func.assert_called_once_with(request)
        engine.execute_fn.assert_called_once()

    def test_add_requests_and_wait_drives_all_targets_in_request_order(self, mocker: MockerFixture) -> None:
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine.od_config = SimpleNamespace(streaming_output=False)
        engine.scheduler = RequestScheduler()
        engine.scheduler.initialize(_scheduler_config())
        engine._rpc_lock = threading.RLock()
        engine._cv = threading.Condition(engine._rpc_lock)
        engine._closed = False
        engine.abort_queue = queue.Queue()

        results: dict[str, DiffusionOutput] = {}

        def execute(sched_output):
            batch = []
            for rid in sched_output.scheduled_request_ids:
                runner_output = _make_request_output(rid)
                results[rid] = runner_output.result
                batch.append(runner_output)
            return BatchRunnerOutput.from_list(batch)

        engine.pre_process_func = mocker.Mock(side_effect=lambda req: req)
        engine.execute_fn = mocker.Mock(side_effect=execute)

        requests = [_make_request(rid) for rid in ("a", "b", "c")]
        outputs = engine._add_requests_and_wait(requests)

        assert len(outputs) == len(requests)
        for output, rid in zip(outputs, ("a", "b", "c"), strict=True):
            assert output is results[rid]
            assert output.error is None
        engine.pre_process_func.assert_has_calls([mocker.call(req) for req in requests])

    def test_supports_scheduler_interface_injection(self, mocker: MockerFixture) -> None:
        request = _make_request("engine_iface")
        runner_output = _make_request_output("engine_iface")
        scheduler = _StubScheduler(request, runner_output)

        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine.od_config = SimpleNamespace(streaming_output=False)
        engine.scheduler = scheduler
        engine._rpc_lock = threading.RLock()
        engine._cv = threading.Condition(engine._rpc_lock)
        engine._closed = False
        engine.abort_queue = queue.Queue()
        engine.execute_fn = mocker.Mock(return_value=runner_output)

        output = engine.add_req_and_wait_for_response(request)

        assert output is runner_output.result
        engine.execute_fn.assert_called_once()

    def test_initializes_default_request_scheduler(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        od_config = _scheduler_config(model_class_name="mock_model", streaming_output=False)
        fake_executor_cls = mocker.Mock(return_value=mocker.Mock())

        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_post_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_pre_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.DiffusionExecutor.get_class",
            lambda *args, **kwargs: fake_executor_cls,
        )

        engine = DiffusionEngine(od_config)

        assert isinstance(engine.scheduler, RequestScheduler)
        assert engine.scheduler.max_num_running_reqs == 1
        fake_executor_cls.assert_called_once_with(od_config)

    def test_initializes_paged_scheduler_from_native_control_plane(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        od_config = SimpleNamespace(
            model_class_name="mock_model",
            streaming_output=False,
            max_num_seqs=None,
            resolved_max_num_seqs=lambda: 1,
        )
        fake_executor_cls = mocker.Mock(return_value=mocker.Mock())
        scheduler = mocker.Mock()
        kv_cache_config = object()
        kv_vllm_config = object()

        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_post_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_pre_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.DiffusionExecutor.get_class",
            lambda *args, **kwargs: fake_executor_cls,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.initialize_diffusion_kv_control_plane",
            lambda *args, **kwargs: (kv_cache_config, 16, 16, kv_vllm_config),
        )

        engine = DiffusionEngine(od_config, scheduler=scheduler)

        assert engine.scheduler is scheduler
        scheduler.initialize.assert_called_once_with(
            od_config,
            kv_cache_config=kv_cache_config,
            scheduler_block_size=16,
            hash_block_size=16,
            kv_vllm_config=kv_vllm_config,
        )

    def test_scheduler_alias_keeps_default_request_scheduler(self) -> None:
        scheduler = Scheduler()
        scheduler.initialize(_scheduler_config())

        req_id = scheduler.add_request(_make_request("alias"))
        sched_output = scheduler.schedule()
        finished = scheduler.update_from_output(sched_output, _make_request_output(req_id))

        assert req_id in finished
        assert scheduler.get_request_state(req_id).status == DiffusionRequestStatus.FINISHED_COMPLETED

    @pytest.mark.asyncio
    async def test_step_streaming_raises_aborted_error(self, mocker: MockerFixture) -> None:
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine._check_and_start_background_loop = mocker.AsyncMock()
        request = _make_request("req-abort")
        prepared_layout = object()

        def preprocess(req):
            req.prepared_layout = prepared_layout
            return req

        engine.pre_process_func = mocker.Mock(side_effect=preprocess)

        async def _stream(_request):
            yield DiffusionOutput(aborted=True, abort_message="Request req-abort aborted.")

        engine._add_prepared_request = mocker.Mock(return_value=request.request_id)
        engine.get_output_stream = mocker.Mock(return_value=_stream(None))

        with pytest.raises(DiffusionRequestAbortedError, match="Request req-abort aborted"):
            async for _ in engine.step_streaming(request):
                pass

        engine.pre_process_func.assert_called_once_with(request)
        engine._add_prepared_request.assert_called_once_with(request)
        engine.get_output_stream.assert_called_once_with(request.request_id)

    def test_abort_queue_marks_request_finished_aborted(self) -> None:
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine._rpc_lock = threading.RLock()
        engine._cv = threading.Condition(engine._rpc_lock)
        engine._closed = False
        engine.scheduler = RequestScheduler()
        engine.scheduler.initialize(_scheduler_config())
        engine.abort_queue = queue.Queue()

        req_id = engine.scheduler.add_request(_make_request("req-abort"))
        engine.abort("req-abort")
        engine._process_aborts_queue()

        assert engine.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.FINISHED_ABORTED

    def test_finalize_finished_request_returns_aborted_output(self) -> None:
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine._cv = threading.Condition()
        engine.scheduler = StepScheduler()
        engine.scheduler.initialize(_scheduler_config())

        req_id = engine.scheduler.add_request(_make_request("req-finalize"))
        engine.scheduler.finish_requests(req_id, DiffusionRequestStatus.FINISHED_ABORTED)

        output = engine._finalize_finished_request(req_id)

        assert output.aborted is True
        assert output.abort_message == "Request req-finalize aborted."

    def test_finalize_finished_request_returns_scheduler_admission_error(self) -> None:
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine._cv = threading.Condition()
        engine.scheduler = StepScheduler()
        engine.scheduler.initialize(_scheduler_config())

        req_id = engine.scheduler.add_request(_make_request("req-error"))
        engine.scheduler._finish_requests(
            {req_id: DiffusionRequestStatus.FINISHED_ERROR},
            {req_id: "KV request cannot fit"},
        )

        output = engine._finalize_finished_request(req_id)

        assert output.error == "KV request cannot fit"

    @pytest.mark.asyncio
    async def test_streaming_runner_output_notifies_each_chunk(self) -> None:
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine.scheduler = StepScheduler()
        engine.scheduler.initialize(_scheduler_config())
        engine._rpc_lock = threading.RLock()
        engine._cv = threading.Condition(engine._rpc_lock)
        engine._out_streams = {}
        engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
        engine.main_loop = asyncio.get_running_loop()

        req_id = engine.scheduler.add_request(_make_request("stream-engine"))
        queue: asyncio.Queue[DiffusionOutput] = asyncio.Queue()
        engine._out_streams[req_id] = queue
        sched_output = engine.scheduler.schedule()

        chunk = RunnerOutput(
            request_id=req_id,
            step_index=1,
            finished=False,
            result=DiffusionOutput(output="chunk-0", finished=False, chunk_index=0, total_chunks=2),
        )
        finished_req_ids = engine.scheduler.update_from_output(sched_output, chunk)
        engine._emit_outputs(
            finished_req_ids, sched_output.scheduled_request_ids, chunk, worker_execution_completed=True
        )

        notified_chunk = await _read_emitted_output(queue)
        assert notified_chunk.output == "chunk-0"
        assert notified_chunk.finished is False
        assert engine.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.RUNNING

        final_chunk = RunnerOutput(
            request_id=req_id,
            step_index=2,
            finished=True,
            result=DiffusionOutput(output="chunk-1", finished=True, chunk_index=1, total_chunks=2),
        )
        finished_req_ids = engine.scheduler.update_from_output(sched_output, final_chunk)
        engine._emit_outputs(
            finished_req_ids, sched_output.scheduled_request_ids, final_chunk, worker_execution_completed=True
        )

        notified_final = await _read_emitted_output(queue)
        assert notified_final.output == "chunk-1"
        assert notified_final.finished is True
        assert engine.scheduler.get_request_state(req_id) is None

    @pytest.mark.asyncio
    async def test_finished_streaming_request_without_runner_output_notifies_waiter(self) -> None:
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine.execution_mode = DiffusionExecutionMode.REQUEST_BATCH
        engine.scheduler = RequestScheduler()
        engine.scheduler.initialize(_scheduler_config())
        engine._rpc_lock = threading.RLock()
        engine._cv = threading.Condition(engine._rpc_lock)
        engine._out_streams = {}
        engine.main_loop = asyncio.get_running_loop()

        req_id = engine.scheduler.add_request(_make_request("stream-abort"))
        queue: asyncio.Queue[DiffusionOutput] = asyncio.Queue()
        engine._out_streams[req_id] = queue
        engine.scheduler.finish_requests(req_id, DiffusionRequestStatus.FINISHED_ABORTED)

        engine._emit_finished_outputs({req_id})

        output = await _read_emitted_output(queue)
        assert output.aborted is True
        assert output.finished is True
        assert engine.scheduler.get_request_state(req_id) is None

    def test_initializes_step_scheduler_when_step_execution_enabled(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        od_config = _scheduler_config(model_class_name="mock_model", streaming_output=False)
        od_config.step_execution = True
        fake_executor = mocker.Mock()
        fake_executor_cls = mocker.Mock(return_value=fake_executor)

        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_post_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.get_diffusion_pre_process_func",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "vllm_omni.diffusion.diffusion_engine.DiffusionExecutor.get_class",
            lambda *args, **kwargs: fake_executor_cls,
        )
        engine = DiffusionEngine(od_config)

        assert engine.execution_mode == DiffusionExecutionMode.STEP_BATCH
        assert isinstance(engine.scheduler, StepScheduler)
        assert engine.execute_fn is fake_executor.execute_step
        fake_executor_cls.assert_called_once_with(od_config)

    def test_dummy_run_raises_on_output_error(self, mocker: MockerFixture) -> None:
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine.od_config = SimpleNamespace(model_class_name="mock_model", diffusion_load_format="default")
        engine.pre_process_func = None
        engine.add_req_and_wait_for_response = mocker.Mock(return_value=DiffusionOutput(error="boom"))

        with pytest.raises(RuntimeError, match="Dummy run failed: boom"):
            engine._dummy_run()

    def test_dummy_run_delegates_preprocessing_to_sync_admission(self, mocker: MockerFixture) -> None:
        engine = DiffusionEngine.__new__(DiffusionEngine)
        engine._request_chunk_states = {}
        engine.od_config = SimpleNamespace(model_class_name="mock_model", diffusion_load_format="default")
        engine.pre_process_func = mocker.Mock()
        engine.add_req_and_wait_for_response = mocker.Mock(return_value=DiffusionOutput(output=None))

        engine._dummy_run()

        engine.pre_process_func.assert_not_called()
        admitted_request = engine.add_req_and_wait_for_response.call_args.args[0]
        assert admitted_request.request_id == "dummy_req_id"


class TestStepScheduler:
    @pytest.mark.parametrize("shift_key", ["flow_shift", "audio_flow_shift", "timestep_shift", "timesteps_shift"])
    @pytest.mark.parametrize(
        "flow_shift",
        ["nan", "inf", "-inf", float("nan"), float("inf"), float("-inf"), "abc", 0.0, -2.0, True, False],
    )
    def test_rejects_invalid_flow_shift_before_queueing(self, shift_key: str, flow_shift: object) -> None:
        request = _make_step_request("invalid-shift", num_inference_steps=2)
        request.sampling_params.extra_args = {shift_key: flow_shift}

        with pytest.raises(OmniClientError):
            self.scheduler.add_request(request)

        assert self.scheduler.num_waiting_requests() == 0
        assert self.scheduler.get_request_state("invalid-shift") is None
        assert self.scheduler._request_progress == {}

    @pytest.mark.parametrize("shift_key", ["flow_shift", "audio_flow_shift", "timestep_shift", "timesteps_shift"])
    @pytest.mark.parametrize("extra_args", [{}, {"flow_shift": None}, {"flow_shift": 0.25}, {"flow_shift": "5.0"}])
    def test_accepts_finite_or_unspecified_flow_shift(self, shift_key: str, extra_args: dict) -> None:
        request = _make_step_request("valid-shift", num_inference_steps=2)
        request.sampling_params.extra_args = {shift_key: value for value in extra_args.values()}

        assert self.scheduler.add_request(request) == "valid-shift"
        assert self.scheduler.num_waiting_requests() == 1
        assert self.scheduler.schedule().scheduled_request_ids == ["valid-shift"]

    def setup_method(self) -> None:
        self.scheduler: StepScheduler = StepScheduler()
        self.scheduler.initialize(_scheduler_config())

    def test_admission_wait_is_not_supported(self) -> None:
        decision = self.scheduler.get_admission_wait_decision(
            now=10.0,
            dp_concurrent=True,
        )

        assert decision.should_wait is False

    def test_single_request_step_lifecycle(self) -> None:
        request = _make_step_request("step", num_inference_steps=3)
        req_id = self.scheduler.add_request(request)

        first = self.scheduler.schedule()
        assert _new_ids(first) == [req_id]
        assert _cached_ids(first) == []
        assert first.num_running_reqs == 1
        assert first.num_waiting_reqs == 0

        finished = self.scheduler.update_from_output(first, _make_step_output(req_id, step_index=1))
        assert finished == set()
        assert self.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.RUNNING
        assert request.sampling_params.step_index == 1
        assert self.scheduler.has_requests() is True

        second = self.scheduler.schedule()
        assert _new_ids(second) == []
        assert _cached_ids(second) == [req_id]
        assert second.num_running_reqs == 1
        assert second.num_waiting_reqs == 0

        finished = self.scheduler.update_from_output(second, _make_step_output(req_id, step_index=2))
        assert finished == set()
        assert request.sampling_params.step_index == 2

        third = self.scheduler.schedule()
        assert _new_ids(third) == []
        assert _cached_ids(third) == [req_id]

        finished = self.scheduler.update_from_output(
            third,
            _make_step_output(req_id, step_index=3, finished=True),
        )
        assert finished == {req_id}
        assert self.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.FINISHED_COMPLETED
        assert request.sampling_params.step_index == 3
        assert self.scheduler.has_requests() is False

    def test_fifo_single_request_scheduling(self) -> None:
        req_id_a = self.scheduler.add_request(_make_step_request("a", num_inference_steps=2))
        req_id_b = self.scheduler.add_request(_make_step_request("b", num_inference_steps=2))

        first = self.scheduler.schedule()
        assert _new_ids(first) == [req_id_a]
        assert _cached_ids(first) == []
        assert first.num_running_reqs == 1
        assert first.num_waiting_reqs == 1

        finished = self.scheduler.update_from_output(first, _make_step_output(req_id_a, step_index=1))
        assert finished == set()

        second = self.scheduler.schedule()
        assert _new_ids(second) == []
        assert _cached_ids(second) == [req_id_a]
        assert second.num_running_reqs == 1
        assert second.num_waiting_reqs == 1

        finished = self.scheduler.update_from_output(
            second,
            _make_step_output(req_id_a, step_index=2, finished=True),
        )
        assert finished == {req_id_a}

        third = self.scheduler.schedule()
        assert _new_ids(third) == [req_id_b]
        assert _cached_ids(third) == []
        assert third.num_running_reqs == 1
        assert third.num_waiting_reqs == 0

    def test_error_output_marks_finished_error(self) -> None:
        req_id = self.scheduler.add_request(_make_step_request("err", num_inference_steps=3))

        sched_output = self.scheduler.schedule()
        assert _new_ids(sched_output) == [req_id]
        finished = self.scheduler.update_from_output(
            sched_output,
            _make_step_output(req_id, step_index=1, finished=True, error="worker failed"),
        )

        assert finished == {req_id}
        state = self.scheduler.get_request_state(req_id)
        assert state.status == DiffusionRequestStatus.FINISHED_ERROR
        assert state.error == "worker failed"
        assert self.scheduler.has_requests() is False

    def test_missing_step_index_marks_finished_error(self) -> None:
        req_id = self.scheduler.add_request(_make_step_request("missing", num_inference_steps=3))

        sched_output = self.scheduler.schedule()
        finished = self.scheduler.update_from_output(
            sched_output,
            RunnerOutput(
                request_id=req_id,
                step_index=None,
                finished=True,
                result=None,
            ),
        )

        assert finished == {req_id}
        state = self.scheduler.get_request_state(req_id)
        assert state.status == DiffusionRequestStatus.FINISHED_ERROR
        assert state.error == "Missing step_index in RunnerOutput"

    def test_abort_request_for_waiting_and_running(self) -> None:
        req_id_a = self.scheduler.add_request(_make_step_request("a", num_inference_steps=2))
        req_id_b = self.scheduler.add_request(_make_step_request("b", num_inference_steps=2))

        self.scheduler.finish_requests(req_id_b, DiffusionRequestStatus.FINISHED_ABORTED)
        assert self.scheduler.get_request_state(req_id_b).status == DiffusionRequestStatus.FINISHED_ABORTED

        running = self.scheduler.schedule()
        assert _new_ids(running) == [req_id_a]

        self.scheduler.finish_requests(req_id_a, DiffusionRequestStatus.FINISHED_ABORTED)
        assert self.scheduler.get_request_state(req_id_a).status == DiffusionRequestStatus.FINISHED_ABORTED
        assert self.scheduler.has_requests() is False

    def test_has_requests_state_transition(self) -> None:
        assert self.scheduler.has_requests() is False

        req_id = self.scheduler.add_request(_make_step_request("has", num_inference_steps=2))
        assert self.scheduler.has_requests() is True

        sched_output = self.scheduler.schedule()
        assert self.scheduler.has_requests() is True

        finished = self.scheduler.update_from_output(
            sched_output,
            _make_step_output(req_id, step_index=2, finished=True),
        )
        assert finished == {req_id}
        assert self.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.FINISHED_COMPLETED
        assert self.scheduler.has_requests() is False

    def test_scheduled_request_aborted_before_update_is_returned_finished(self) -> None:
        req_id = self.scheduler.add_request(_make_step_request("abort-late", num_inference_steps=2))

        sched_output = self.scheduler.schedule()
        self.scheduler.finish_requests(req_id, DiffusionRequestStatus.FINISHED_ABORTED)

        finished = self.scheduler.update_from_output(
            sched_output,
            _make_step_output(req_id, step_index=1),
        )
        assert finished == {req_id}
        assert self.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.FINISHED_ABORTED

    def test_reused_request_id_does_not_finish_on_old_worker_cleanup(self) -> None:
        request_id = self.scheduler.add_request(_make_step_request("reused", num_inference_steps=2))
        first = self.scheduler.schedule()
        self.scheduler.update_from_output(first, _make_step_output(request_id, step_index=2, finished=True))
        self.scheduler.pop_request_state(request_id)

        self.scheduler.add_request(_make_step_request(request_id, num_inference_steps=2))
        second = self.scheduler.schedule()
        # The old lifecycle still needs Worker cleanup before the new one starts.
        assert second.finished_req_ids == {request_id}
        assert _new_ids(second) == [request_id]
        assert self.scheduler.update_from_output(second, _make_step_output(request_id, step_index=1)) == set()
        assert self.scheduler.get_request_state(request_id).status == DiffusionRequestStatus.RUNNING

        final = self.scheduler.schedule()
        assert self.scheduler.update_from_output(final, _make_step_output(request_id, step_index=2, finished=True)) == {
            request_id
        }

    def test_batches_compatible_step_requests(self) -> None:
        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))

        req_a = scheduler.add_request(_make_step_request("a"))
        req_b = scheduler.add_request(_make_step_request("b"))

        sched_output = scheduler.schedule()

        assert _new_ids(sched_output) == [req_a, req_b]
        assert sched_output.num_running_reqs == 2
        assert sched_output.num_waiting_reqs == 0

    def test_batches_incompatible_pipeline_conditions_separately(self) -> None:
        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))
        request_a = _make_step_request("a")
        request_b = _make_step_request("b")
        request_a.batch_compatibility_key = ("bagel_cfg", 1.0)
        request_b.batch_compatibility_key = ("bagel_cfg", 4.0)

        req_a = scheduler.add_request(request_a)
        scheduler.add_request(request_b)
        sched_output = scheduler.schedule()

        assert _new_ids(sched_output) == [req_a]
        assert sched_output.num_running_reqs == 1
        assert sched_output.num_waiting_reqs == 1

    def test_step_batch_allows_different_num_inference_steps(self) -> None:
        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))

        req_a = scheduler.add_request(_make_step_request("a", num_inference_steps=2))
        req_b = scheduler.add_request(_make_step_request("b", num_inference_steps=4))

        sched_output = scheduler.schedule()

        assert _new_ids(sched_output) == [req_a, req_b]
        assert sched_output.num_running_reqs == 2
        assert sched_output.num_waiting_reqs == 0

    def test_mixed_batch_error_finishes_only_failed_request(self) -> None:
        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))

        req_bad = scheduler.add_request(_make_step_request("bad", num_inference_steps=2))
        req_good = scheduler.add_request(_make_step_request("good", num_inference_steps=2))
        first = scheduler.schedule()

        finished = scheduler.update_from_output(
            first,
            BatchRunnerOutput.from_list(
                [
                    _make_step_output(
                        req_bad,
                        step_index=0,
                        finished=True,
                        error="invalid request input",
                    ),
                    _make_step_output(req_good, step_index=1),
                ]
            ),
        )

        assert finished == {req_bad}
        assert scheduler.get_request_state(req_bad).status == DiffusionRequestStatus.FINISHED_ERROR
        assert scheduler.get_request_state(req_good).status == DiffusionRequestStatus.RUNNING
        assert scheduler.get_request_state(req_good).req.sampling_params.step_index == 1

        second = scheduler.schedule()
        assert second.finished_req_ids == {req_bad}
        assert _new_ids(second) == []
        assert _cached_ids(second) == [req_good]

    @staticmethod
    def _age_request(scheduler: StepScheduler, sched_req_id: str, age_s: float) -> None:
        state = scheduler.get_request_state(sched_req_id)
        assert state is not None
        state.queued_at = time.perf_counter() - age_s

    @pytest.mark.parametrize(
        ("age_s", "admit_small", "expected_running", "expected_waiting"),
        [
            # 120s > drr_reserve_time_s: the aged big (4096) cannot fit the
            # 2048-token gap; reservation mode must not spend the gap on the
            # late small, otherwise the gap never accumulates.
            (120.0, False, 6, 2),
            # 10s < drr_reserve_time_s: no reservation, so the young big head
            # is skipped and the small (1024) fills the gap.
            (10.0, True, 7, 1),
        ],
        ids=["aged_head_reserves_gap", "young_head_skipped"],
    )
    def test_drr_aged_head_controls_budget_gap_reservation(
        self, age_s: float, admit_small: bool, expected_running: int, expected_waiting: int
    ) -> None:
        scheduler = StepScheduler()
        scheduler.initialize(
            _scheduler_config(
                max_num_batched_tokens=8192,
                diffusion_batching_config={
                    "policy": "compute_budget",
                },
            )
        )

        small_ids = [
            scheduler.add_request(
                _make_step_request(
                    f"small-{i}",
                    sampling_params=OmniDiffusionSamplingParams(
                        height=512,
                        width=512,
                        num_inference_steps=4,
                    ),
                )
            )
            for i in range(6)
        ]
        first = scheduler.schedule()
        assert _new_ids(first) == small_ids

        # Running units = 6 * 1024 = 6144, budget 8192 -> remaining 2048.
        req_big = scheduler.add_request(
            _make_step_request(
                "big",
                sampling_params=OmniDiffusionSamplingParams(
                    height=1024,
                    width=1024,
                    num_inference_steps=4,
                ),
            )
        )
        self._age_request(scheduler, req_big, age_s)
        req_small = scheduler.add_request(
            _make_step_request(
                "late-small",
                sampling_params=OmniDiffusionSamplingParams(
                    height=512,
                    width=512,
                    num_inference_steps=4,
                ),
            )
        )

        second = scheduler.schedule()

        assert _new_ids(second) == ([req_small] if admit_small else [])
        assert second.num_running_reqs == expected_running
        assert second.num_waiting_reqs == expected_waiting

    def test_drr_aged_admission_respects_explicit_max_num_seqs_count_cap(self) -> None:
        """max_num_seqs=1 is a literal count cap, not the "unset" sentinel."""
        scheduler = StepScheduler()
        scheduler.initialize(
            _scheduler_config(
                max_num_seqs=1,
                max_num_batched_tokens=2048,
                diffusion_batching_config={
                    "policy": "compute_budget",
                },
            )
        )

        req_ids = [
            scheduler.add_request(
                _make_step_request(
                    f"small-{i}",
                    sampling_params=OmniDiffusionSamplingParams(
                        height=256,
                        width=256,
                        num_inference_steps=4,
                    ),
                )
            )
            for i in range(3)
        ]

        # The 2048-token budget alone would admit all three 256x256 requests
        # (768 tokens); the explicit max_num_seqs=1 count cap must still admit
        # exactly one.
        first = scheduler.schedule()
        assert _new_ids(first) == req_ids[:1]
        assert first.num_running_reqs == 1
        assert first.num_waiting_reqs == 2

        self._age_request(scheduler, req_ids[1], 120.0)

        # The aged request has budget headroom, but admitting it here would
        # push the running count past the explicit cap.
        second = scheduler.schedule()
        assert _new_ids(second) == []
        assert second.num_running_reqs == 1
        assert second.num_waiting_reqs == 2

    def test_drr_aging_promotes_waiting_request_over_new_arrivals(self) -> None:
        scheduler = StepScheduler()
        scheduler.initialize(
            _scheduler_config(
                max_num_batched_tokens=4096,
                diffusion_batching_config={
                    "policy": "compute_budget",
                },
            )
        )

        req_first = scheduler.add_request(
            _make_step_request(
                "first",
                sampling_params=OmniDiffusionSamplingParams(
                    height=512,
                    width=512,
                    num_inference_steps=4,
                ),
            )
        )
        first = scheduler.schedule()
        assert _new_ids(first) == [req_first]

        scheduler.add_request(
            _make_step_request(
                "cheap",
                sampling_params=OmniDiffusionSamplingParams(
                    height=512,
                    width=512,
                    num_inference_steps=4,
                ),
            )
        )
        req_expensive = scheduler.add_request(
            _make_step_request(
                "expensive",
                sampling_params=OmniDiffusionSamplingParams(
                    height=1024,
                    width=1024,
                    num_inference_steps=4,
                ),
            )
        )
        self._age_request(scheduler, req_expensive, 120.0)

        scheduler.update_from_output(
            first,
            _make_step_output(req_first, step_index=4, finished=True),
        )
        second = scheduler.schedule()

        # The aged expensive request must overtake the younger cheap one even
        # though the cheap one arrived (and was enqueued) first.
        assert _new_ids(second) == [req_expensive]
        assert second.num_waiting_reqs == 1

    def test_fixed_policy_admits_in_arrival_order_not_drr_score(self) -> None:
        """With DRR off, admission is upstream FIFO: no cost/aging reordering.

        This is the switch-off contract: the scheduler must behave exactly as
        on main, even when a later, costlier request would win the DRR score.
        """
        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=1))

        req_first = scheduler.add_request(_make_step_request("first"))
        first = scheduler.schedule()
        assert _new_ids(first) == [req_first]

        req_cheap = scheduler.add_request(
            _make_step_request(
                "cheap",
                sampling_params=OmniDiffusionSamplingParams(
                    height=512,
                    width=512,
                    num_inference_steps=4,
                ),
            )
        )
        req_expensive = scheduler.add_request(
            _make_step_request(
                "expensive",
                sampling_params=OmniDiffusionSamplingParams(
                    height=1024,
                    width=1024,
                    num_inference_steps=4,
                ),
            )
        )
        self._age_request(scheduler, req_expensive, 120.0)

        scheduler.update_from_output(
            first,
            _make_step_output(req_first, step_index=4, finished=True),
        )
        second = scheduler.schedule()

        assert _new_ids(second) == [req_cheap]
        assert second.num_waiting_reqs == 1

    def test_unset_max_num_seqs_is_bounded_by_token_budget(self) -> None:
        """The None sentinel applies no count cap; the token budget bounds the batch."""
        scheduler = StepScheduler()
        scheduler.initialize(
            _scheduler_config(
                diffusion_batching_config={
                    "policy": "compute_budget",
                },
            )
        )

        req_ids = [
            scheduler.add_request(
                _make_step_request(
                    f"req-{i}",
                    sampling_params=OmniDiffusionSamplingParams(
                        height=512,
                        width=512,
                        num_inference_steps=4,
                    ),
                )
            )
            for i in range(12)
        ]

        sched_output = scheduler.schedule()

        # Twelve 512x512 requests cost 1024 tokens each, well under the
        # 16384-token default budget, so every request is admitted.
        assert _new_ids(sched_output) == req_ids
        assert sched_output.num_running_reqs == 12
        assert sched_output.num_waiting_reqs == 0

    def test_drr_admits_cheapest_request_when_budget_fits_none(self) -> None:
        """An empty batch must make progress even when every request exceeds the budget."""
        scheduler = StepScheduler()
        scheduler.initialize(
            _scheduler_config(
                max_num_batched_tokens=512,
                diffusion_batching_config={
                    "policy": "compute_budget",
                },
            )
        )

        req_expensive = scheduler.add_request(
            _make_step_request(
                "expensive",
                sampling_params=OmniDiffusionSamplingParams(
                    height=1024,
                    width=1024,
                    num_inference_steps=4,
                ),
            )
        )
        req_cheap = scheduler.add_request(
            _make_step_request(
                "cheap",
                sampling_params=OmniDiffusionSamplingParams(
                    height=512,
                    width=512,
                    num_inference_steps=4,
                ),
            )
        )
        # Both cost more than the 512-token budget. Age the expensive one so
        # DRR sorts it first; the empty-batch exception must still pick the
        # cheapest request, not the head.
        self._age_request(scheduler, req_expensive, 120.0)

        sched_output = scheduler.schedule()

        assert _new_ids(sched_output) == [req_cheap]
        assert sched_output.num_running_reqs == 1
        assert sched_output.num_waiting_reqs == 1

    def test_drr_runs_aged_oversized_request_alone_without_starving(self) -> None:
        """An aged over-budget waiter drains the batch, then runs alone."""
        scheduler = StepScheduler()
        scheduler.initialize(
            _scheduler_config(
                max_num_batched_tokens=4096,
                diffusion_batching_config={
                    "policy": "compute_budget",
                },
            )
        )

        def add(name: str, height: int, width: int) -> str:
            return scheduler.add_request(
                _make_step_request(
                    name,
                    sampling_params=OmniDiffusionSamplingParams(
                        height=height,
                        width=width,
                        num_inference_steps=4,
                    ),
                )
            )

        req_running = add("running", 512, 512)
        first = scheduler.schedule()
        assert _new_ids(first) == [req_running]

        # 1280x1024 costs 5120 packed tokens, over the whole 4096-token
        # budget, and is aged past the reserve threshold: it can only ever
        # run alone, so the running batch must not be extended for it.
        req_oversized = add("oversized", 1280, 1024)
        self._age_request(scheduler, req_oversized, 120.0)
        req_small = add("small", 512, 512)
        req_new = add("new-arrival", 512, 512)

        # Admitting the fitting waiters would keep the batch non-empty and
        # postpone the oversized request every cycle.
        second = scheduler.schedule()
        assert _new_ids(second) == []
        assert second.num_running_reqs == 1
        assert second.num_waiting_reqs == 3

        # Repeated scheduling is stable: continuous arrivals, including the
        # one just queued, cannot extend the drain window.
        third = scheduler.schedule()
        assert _new_ids(third) == []
        assert third.num_waiting_reqs == 3

        # Once the batch drains, the aged oversized request runs alone.
        scheduler.update_from_output(
            first,
            _make_step_output(req_running, step_index=4, finished=True),
        )
        fourth = scheduler.schedule()
        assert _new_ids(fourth) == [req_oversized]
        assert fourth.num_running_reqs == 1
        assert fourth.num_waiting_reqs == 2

        # While it runs, no smaller request can join it.
        fifth = scheduler.schedule()
        assert _new_ids(fifth) == []
        assert fifth.num_running_reqs == 1
        assert fifth.num_waiting_reqs == 2

        # After it finishes, admission resumes and fills the batch again.
        scheduler.update_from_output(
            fourth,
            _make_step_output(req_oversized, step_index=4, finished=True),
        )
        sixth = scheduler.schedule()
        assert set(_new_ids(sixth)) == {req_small, req_new}
        assert sixth.num_running_reqs == 2
        assert sixth.num_waiting_reqs == 0

    def test_profile_batching_policy_ramps_batch_size(self) -> None:
        scheduler = StepScheduler()
        scheduler.initialize(
            _scheduler_config(
                max_num_seqs=4,
                diffusion_batching_config={
                    "policy": "profile",
                    "profiler_interval": 1,
                },
            )
        )

        req_ids = [scheduler.add_request(_make_step_request(f"req-{i}")) for i in range(4)]

        sched_output = scheduler.schedule()

        assert _new_ids(sched_output) == req_ids[:2]
        assert sched_output.num_running_reqs == 2
        assert sched_output.num_waiting_reqs == 2

    def test_step_batch_rejects_different_sampling_key(self) -> None:
        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=3))

        req_a = scheduler.add_request(_make_step_request("a"))
        req_b = scheduler.add_request(
            _make_step_request(
                "b",
                sampling_params=OmniDiffusionSamplingParams(
                    height=768,
                    num_inference_steps=4,
                ),
            )
        )
        scheduler.add_request(_make_step_request("c"))

        sched_output = scheduler.schedule()

        assert _new_ids(sched_output) == [req_a]
        assert sched_output.num_running_reqs == 1
        assert sched_output.num_waiting_reqs == 2

        scheduler.update_from_output(
            sched_output,
            _make_step_output(req_a, step_index=4, finished=True),
        )
        second = scheduler.schedule()

        assert _new_ids(second) == [req_b]
        assert second.num_running_reqs == 1
        assert second.num_waiting_reqs == 1

    def test_step_batch_rejects_different_quality_levels(self) -> None:
        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=2))

        high = scheduler.add_request(
            _make_step_request(
                "high",
                sampling_params=OmniDiffusionSamplingParams(
                    num_inference_steps=4,
                    quality="high",
                ),
            )
        )
        scheduler.add_request(
            _make_step_request(
                "lossless",
                sampling_params=OmniDiffusionSamplingParams(
                    num_inference_steps=4,
                    quality="lossless",
                ),
            )
        )

        first = scheduler.schedule()

        assert _new_ids(first) == [high]
        assert first.num_running_reqs == 1
        assert first.num_waiting_reqs == 1

    def test_step_batch_co_schedules_requests_sharing_lora(self) -> None:
        """Multiple requests with the same LoRA (id + scale) co-batch."""
        from vllm_omni.lora.request import LoRARequest

        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=3))

        lora = LoRARequest(lora_name="adapter", lora_int_id=42, lora_path="/tmp/lora")

        def _with_lora(req_id: str) -> OmniDiffusionRequest:
            sp = OmniDiffusionSamplingParams(num_inference_steps=4)
            sp.lora_request = lora
            sp.lora_scale = 0.5
            return _make_step_request(req_id, sampling_params=sp)

        req_a = scheduler.add_request(_with_lora("a"))
        req_b = scheduler.add_request(_with_lora("b"))
        req_c = scheduler.add_request(_with_lora("c"))

        sched_output = scheduler.schedule()

        assert _new_ids(sched_output) == [req_a, req_b, req_c]
        assert sched_output.num_running_reqs == 3
        assert sched_output.num_waiting_reqs == 0

    def test_step_batch_separates_requests_with_different_lora_ids(self) -> None:
        """Different LoRA adapters → distinct batches admitted in FIFO order."""
        from vllm_omni.lora.request import LoRARequest

        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=4))

        lora_a = LoRARequest(lora_name="adapter-A", lora_int_id=1, lora_path="/tmp/lora-a")
        lora_b = LoRARequest(lora_name="adapter-B", lora_int_id=2, lora_path="/tmp/lora-b")

        def _build(req_id: str, lora: LoRARequest) -> OmniDiffusionRequest:
            sp = OmniDiffusionSamplingParams(num_inference_steps=2)
            sp.lora_request = lora
            return _make_step_request(req_id, sampling_params=sp)

        req_a1 = scheduler.add_request(_build("a1", lora_a))
        req_b1 = scheduler.add_request(_build("b1", lora_b))
        req_a2 = scheduler.add_request(_build("a2", lora_a))

        # Strict FIFO admission: a1 starts; b1 (different LoRA) blocks the
        # queue head, so a2 (compatible with a1) is *not* skipped ahead.
        first = scheduler.schedule()
        assert _new_ids(first) == [req_a1]
        assert first.num_waiting_reqs == 2

        # Drain a1 → b1 becomes head-of-line and is admitted with its LoRA.
        scheduler.update_from_output(first, _make_step_output(req_a1, step_index=2, finished=True))
        second = scheduler.schedule()
        assert _new_ids(second) == [req_b1]
        assert second.num_waiting_reqs == 1

        # Drain b1 → a2 is admitted next; LoRA-A is re-activated for it.
        scheduler.update_from_output(second, _make_step_output(req_b1, step_index=2, finished=True))
        third = scheduler.schedule()
        assert _new_ids(third) == [req_a2]
        assert third.num_waiting_reqs == 0

    def test_step_add_request_rejects_unknown_attention_profile(self) -> None:
        scheduler = StepScheduler()
        scheduler.initialize(OmniDiffusionConfig(diffusion_attention_schedule=_attention_schedule_service()))
        request = _make_step_request(
            "bad",
            sampling_params=OmniDiffusionSamplingParams(
                num_inference_steps=4,
                attention_schedule=[{"start": 0, "end": 1, "profile": "missing"}],
            ),
        )

        with pytest.raises(ValueError, match="unknown profile"):
            scheduler.add_request(request)
        assert scheduler.has_requests() is False

    def test_step_batch_separates_requests_with_different_attention_schedules(self) -> None:
        """Equal schedules co-batch; a different schedule waits for the next batch in FIFO order."""
        scheduler = StepScheduler()
        scheduler.initialize(
            OmniDiffusionConfig(max_num_seqs=3, diffusion_attention_schedule=_attention_schedule_service())
        )

        def _build(req_id: str, start: int) -> OmniDiffusionRequest:
            sp = OmniDiffusionSamplingParams(
                num_inference_steps=2,
                attention_schedule=[{"start": start, "end": start + 1, "profile": "sparse"}],
            )
            return _make_step_request(req_id, sampling_params=sp)

        req_a1 = scheduler.add_request(_build("a1", 0))
        req_a2 = scheduler.add_request(_build("a2", 0))
        req_b1 = scheduler.add_request(_build("b1", 1))

        first = scheduler.schedule()
        assert _new_ids(first) == [req_a1, req_a2]
        assert first.num_waiting_reqs == 1

        scheduler.update_from_output(
            first,
            BatchRunnerOutput.from_list(
                [
                    _make_step_output(req_a1, step_index=2, finished=True),
                    _make_step_output(req_a2, step_index=2, finished=True),
                ]
            ),
        )
        second = scheduler.schedule()
        assert _new_ids(second) == [req_b1]
        assert second.num_waiting_reqs == 0

    def test_step_batch_separates_requests_with_different_lora_scale(self) -> None:
        """Same adapter id but different scales → still separate batches."""
        from vllm_omni.lora.request import LoRARequest

        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=4))

        lora = LoRARequest(lora_name="adapter", lora_int_id=7, lora_path="/tmp/lora")

        def _build(req_id: str, scale: float) -> OmniDiffusionRequest:
            sp = OmniDiffusionSamplingParams(num_inference_steps=2)
            sp.lora_request = lora
            sp.lora_scale = scale
            return _make_step_request(req_id, sampling_params=sp)

        req_full = scheduler.add_request(_build("full", 1.0))
        req_half = scheduler.add_request(_build("half", 0.5))

        sched_output = scheduler.schedule()

        admitted = _new_ids(sched_output)
        assert admitted == [req_full]
        assert req_half not in admitted
        assert sched_output.num_waiting_reqs == 1

    def test_step_batch_separates_lora_from_no_lora(self) -> None:
        """A LoRA request and a no-LoRA request do not share a batch."""
        from vllm_omni.lora.request import LoRARequest

        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=4))

        lora = LoRARequest(lora_name="adapter", lora_int_id=3, lora_path="/tmp/lora")

        sp_with = OmniDiffusionSamplingParams(num_inference_steps=2)
        sp_with.lora_request = lora
        req_with = scheduler.add_request(_make_step_request("with", sampling_params=sp_with))
        req_without = scheduler.add_request(_make_step_request("without", num_inference_steps=2))

        sched_output = scheduler.schedule()

        admitted = _new_ids(sched_output)
        assert admitted == [req_with]
        assert req_without not in admitted
        assert sched_output.num_waiting_reqs == 1

    def test_step_batch_co_schedules_requests_sharing_lora_stack(self) -> None:
        """Requests with the same stacked LoRA combination co-batch, regardless of list order."""
        from vllm_omni.lora.request import LoRARequest

        scheduler = StepScheduler()
        scheduler.initialize(_scheduler_config(max_num_seqs=3))

        lora_a = LoRARequest(lora_name="adapter-A", lora_int_id=1, lora_path="/tmp/lora-a")
        lora_b = LoRARequest(lora_name="adapter-B", lora_int_id=2, lora_path="/tmp/lora-b")

        def _with_loras(req_id: str, loras: list, scales: list[float]) -> OmniDiffusionRequest:
            sp = OmniDiffusionSamplingParams(num_inference_steps=4)
            sp.lora_request = loras
            sp.lora_scale = scales
            return _make_step_request(req_id, sampling_params=sp)

        req_ab = scheduler.add_request(_with_loras("ab", [lora_a, lora_b], [0.5, 1.0]))
        req_ba = scheduler.add_request(_with_loras("ba", [lora_b, lora_a], [1.0, 0.5]))
        req_a = scheduler.add_request(_with_loras("a-only", [lora_a], [0.5]))

        sched_output = scheduler.schedule()

        admitted = _new_ids(sched_output)
        assert admitted == [req_ab, req_ba]
        assert req_a not in admitted
        assert sched_output.num_waiting_reqs == 1

    def test_preempt_request_preserves_step_index(self) -> None:
        request = _make_step_request("preempt", num_inference_steps=3)
        req_id = self.scheduler.add_request(request)

        first = self.scheduler.schedule()
        assert self.scheduler.update_from_output(first, _make_step_output(req_id, step_index=1)) == set()
        assert request.sampling_params.step_index == 1

        second = self.scheduler.schedule()
        assert _cached_ids(second) == [req_id]
        assert self.scheduler.preempt_request(req_id) is True
        assert self.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.PREEMPTED
        assert request.sampling_params.step_index == 1

        third = self.scheduler.schedule()
        assert _cached_ids(third) == [req_id]
        assert request.sampling_params.step_index == 1

    @pytest.mark.parametrize(
        ("sampling_params", "expected_steps"),
        [
            (
                OmniDiffusionSamplingParams(
                    timesteps=torch.tensor([1.0, 0.5, 0.0]),
                    sigmas=[1.0, 0.5, 0.25, 0.0],
                    num_inference_steps=5,
                ),
                3,
            ),
            (
                OmniDiffusionSamplingParams(
                    sigmas=[1.0, 0.5],
                    num_inference_steps=5,
                ),
                2,
            ),
            (
                OmniDiffusionSamplingParams(
                    num_inference_steps=4,
                ),
                4,
            ),
        ],
    )
    def test_total_steps_priority(self, sampling_params: OmniDiffusionSamplingParams, expected_steps: int) -> None:
        request = _make_step_request("priority", sampling_params=sampling_params)
        req_id = self.scheduler.add_request(request)

        for _ in range(expected_steps - 1):
            sched_output = self.scheduler.schedule()
            assert sched_output.scheduled_request_ids == [req_id]
            next_step = request.sampling_params.step_index + 1
            assert (
                self.scheduler.update_from_output(
                    sched_output,
                    _make_step_output(req_id, step_index=next_step),
                )
                == set()
            )

        final_output = self.scheduler.schedule()
        assert final_output.scheduled_request_ids == [req_id]
        assert self.scheduler.update_from_output(
            final_output,
            _make_step_output(req_id, step_index=expected_steps, finished=True),
        ) == {req_id}
        assert self.scheduler.get_request_state(req_id).status == DiffusionRequestStatus.FINISHED_COMPLETED

    @pytest.mark.parametrize(
        "sampling_params",
        [
            OmniDiffusionSamplingParams(num_inference_steps=0),
            OmniDiffusionSamplingParams(num_inference_steps=3, step_index=3),
            OmniDiffusionSamplingParams(num_inference_steps=3, step_index=-1),
        ],
    )
    def test_rejects_invalid_initial_step_state(self, sampling_params: OmniDiffusionSamplingParams) -> None:
        request = _make_step_request("invalid", sampling_params=sampling_params)

        with pytest.raises(ValueError):
            self.scheduler.add_request(request)


class TestBatchingPolicyResolution:
    def _initialize(self, *, enable_mixfusion: bool, policy: str | None = None) -> BaseScheduler:
        scheduler = StepScheduler()
        config = DiffusionBatchingConfig() if policy is None else DiffusionBatchingConfig(policy=policy)
        scheduler.initialize(
            _scheduler_config(
                enable_mixfusion=enable_mixfusion,
                diffusion_batching_config=config,
            )
        )
        return scheduler

    def test_auto_enables_drr_when_mixfusion_is_on(self) -> None:
        scheduler = self._initialize(enable_mixfusion=True)

        assert scheduler.batching_config.policy == "compute_budget"

    def test_auto_keeps_fixed_policy_when_mixfusion_is_off(self) -> None:
        scheduler = self._initialize(enable_mixfusion=False)

        assert scheduler.batching_config.policy == "fixed"

    def test_explicit_fixed_policy_disables_drr_with_mixfusion(self) -> None:
        scheduler = self._initialize(enable_mixfusion=True, policy="fixed")

        assert scheduler.batching_config.policy == "fixed"

    def test_unknown_policy_fails_at_startup(self) -> None:
        with pytest.raises(ValueError, match="bogus_policy"):
            self._initialize(enable_mixfusion=False, policy="bogus_policy")


class TestPendingFinishedRequestIds:
    def test_reports_finished_ids_that_still_hold_state_without_clearing_them(self):
        sched = RequestScheduler()
        sched.initialize(_scheduler_config(max_num_seqs=1, request_batch_max_wait_ms=0.0))
        sched.add_request(_make_request("a"))
        sched.add_request(_make_request("b"))

        sched.finish_requests("a", DiffusionRequestStatus.FINISHED_ABORTED)
        assert sched.pending_finished_request_ids() == {"a"}

        sched.pop_request_state("a")
        assert sched.pending_finished_request_ids() == set()
        sched.add_request(_make_request("a"))
        assert sched.pending_finished_request_ids() == set()
        # The next wave still ships the id to the worker for its own cleanup.
        assert sched.schedule().finished_req_ids == {"a"}


@pytest.mark.parametrize(
    ("model_class_name", "admitted"),
    [("MiniMaxH3DecoderPipeline", True), ("MiniMaxH3Pipeline", False)],
    ids=["decode-only-stage", "denoising-stage"],
)
def test_decode_only_stage_drops_the_request_schedule_copied_to_it(model_class_name, admitted) -> None:
    """Multi-stage video and chat endpoints copy the request's diffusion params to every diffusion stage."""
    scheduler = RequestScheduler()
    scheduler.initialize(OmniDiffusionConfig(model_class_name=model_class_name))
    request = OmniDiffusionRequest(
        prompt="prompt",
        sampling_params=OmniDiffusionSamplingParams(
            num_inference_steps=1, extra_args={"attention_schedule": [{"start": 0, "end": None, "profile": "sparse"}]}
        ),
        request_id="req",
    )
    sigma_request = OmniDiffusionRequest(
        prompt="prompt",
        sampling_params=OmniDiffusionSamplingParams(
            num_inference_steps=1,
            extra_args={"attention_sigma_schedule": [{"low": 0.0, "high": 1.0, "profile": "sparse"}]},
        ),
        request_id="sigma-req",
    )

    if admitted:
        scheduler.add_request(request)
        assert request.sampling_params.attention_schedule is None
        assert "attention_schedule" not in request.sampling_params.extra_args
        scheduler.add_request(sigma_request)
        assert sigma_request.sampling_params.attention_sigma_schedule is None
        assert "attention_sigma_schedule" not in sigma_request.sampling_params.extra_args
    else:
        with pytest.raises(ValueError, match="unknown profile"):
            scheduler.add_request(request)
        with pytest.raises(ValueError, match="unknown profile"):
            scheduler.add_request(sigma_request)


# (stage_role, model_stage) of the Wan2.2 topology stages, plus deploy configs that set only the
# legacy model_stage. All of them use the WanPipeline class.
_WAN_STAGES_WITHOUT_DENOISING = [
    pytest.param("encode", "text_encode", id="eg-egd-encode"),
    pytest.param("decode", "decode", id="egd-decode"),
    pytest.param(None, "text_encode", id="legacy-text-encode"),
    pytest.param(None, "vae_decode", id="legacy-vae-decode"),
]
_WAN_DENOISING_STAGES = [
    pytest.param("denoise", "denoise", id="egd-denoise"),
    pytest.param("denoise_decode", "dit", id="eg-denoise-decode"),
    pytest.param("full", "diffusion", id="single-stage"),
    pytest.param(None, None, id="unset"),
]


def _wan_stage_scheduler(stage_role, model_stage, service) -> RequestScheduler:
    scheduler = RequestScheduler()
    scheduler.initialize(
        OmniDiffusionConfig(
            model_class_name="WanPipeline",
            stage_role=stage_role,
            model_stage=model_stage,
            diffusion_attention_schedule=service,
        )
    )
    return scheduler


@pytest.mark.parametrize(("stage_role", "model_stage"), _WAN_STAGES_WITHOUT_DENOISING)
def test_wan_stage_without_denoising_drops_the_request_schedule_copied_to_it(stage_role, model_stage) -> None:
    """Video and chat endpoints copy the request's diffusion params to every Wan2.2 EG/EGD stage.

    The request names a profile that only the denoising stage configures. The schedule is written into
    extra_args after construction, which the inline stage client delivers unabsorbed.
    """
    scheduler = _wan_stage_scheduler(stage_role, model_stage, service=None)
    sampling_params = OmniDiffusionSamplingParams(num_inference_steps=1)
    sampling_params.extra_args["attention_schedule"] = [{"start": 0, "end": None, "profile": "sparse"}]
    request = OmniDiffusionRequest(prompt="prompt", sampling_params=sampling_params, request_id="req")

    scheduler.add_request(request)

    assert request.sampling_params.attention_schedule is None
    assert "attention_schedule" not in request.sampling_params.extra_args


@pytest.mark.parametrize(("stage_role", "model_stage"), _WAN_DENOISING_STAGES)
def test_denoising_wan_stage_keeps_and_validates_the_request_schedule(stage_role, model_stage) -> None:
    scheduler = _wan_stage_scheduler(stage_role, model_stage, service=_attention_schedule_service())
    known = OmniDiffusionRequest(
        prompt="prompt",
        sampling_params=OmniDiffusionSamplingParams(
            num_inference_steps=1, attention_schedule=[{"start": 0, "end": None, "profile": "sparse"}]
        ),
        request_id="known",
    )
    unknown = OmniDiffusionRequest(
        prompt="prompt",
        sampling_params=OmniDiffusionSamplingParams(
            num_inference_steps=1, attention_schedule=[{"start": 0, "end": None, "profile": "missing"}]
        ),
        request_id="unknown",
    )

    scheduler.add_request(known)
    assert known.sampling_params.attention_schedule == (AttentionScheduleRange(start=0, end=None, profile="sparse"),)
    with pytest.raises(InvalidAttentionScheduleError, match="unknown profile"):
        scheduler.add_request(unknown)


@pytest.mark.parametrize(("count", "prefetched"), [(1, True), (3, False)])
def test_per_sample_kv_request_is_not_prefetched(count: int, prefetched: bool) -> None:
    scheduler = RequestScheduler()
    scheduler.initialize(
        _scheduler_config(request_batch_max_wait_ms=0.0, omni_kv_config={"enable_kv_async_prefetch": True})
    )
    for req_id in ("first", "next"):
        request = _make_request(req_id)
        request.kv_sender_info = {0: {"host": "127.0.0.1"}}
        request.sampling_params.extra_args = {PER_SAMPLE_KV_COUNT_KEY: count}
        scheduler.add_request(request)

    job = scheduler.schedule().kv_prefetch_job

    # Per-sample KV is received in the forward, one transfer per sample.
    assert (job is not None and job["request_id"] == "next") is prefetched
