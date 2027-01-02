# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Immutable step and sigma schedules, independent of torch backends."""

import numbers
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

from vllm_omni.diffusion.models.interface import role_loads_component
from vllm_omni.errors import OmniClientError

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import AttentionScheduleConfig
    from vllm_omni.diffusion.forward_context import ForwardContext
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

_RANGE_FIELDS = frozenset({"start", "end", "profile"})


def is_dense_step(
    step_index: int | None, total_steps: int | None, *, start_step: int, end_step: int, dense_steps: frozenset[int]
) -> bool:
    """A nonempty explicit selection overrides both windows. Missing required progress stays dense."""
    if step_index is None:
        return bool(start_step or end_step or dense_steps)
    if dense_steps:
        return step_index in dense_steps
    return step_index < start_step or (end_step > 0 and (total_steps is None or step_index >= total_steps - end_step))


def block_sparse_step_enabled(
    start_step: int, end_step: int, ctx: "ForwardContext | None", *, dense_steps: frozenset[int] = frozenset()
) -> bool:
    """Whether this denoise forward can use block selection."""
    return not is_dense_step(
        ctx.denoise_step_idx if ctx is not None else None,
        ctx.total_denoise_steps if ctx is not None else None,
        start_step=start_step,
        end_step=end_step,
        dense_steps=dense_steps,
    )


class InvalidAttentionScheduleError(OmniClientError):
    """A request's schedule failed admission; entrypoints report it as HTTP 400, not as a server error."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_type="invalid_attention_schedule")


def validate_attention_profile_name(name: str) -> None:
    if not isinstance(name, str):
        raise TypeError("attention schedule profile names must be strings")
    if not name or not name.isascii() or not name[0].isalpha() or not all(c.isalnum() or c in "_-" for c in name):
        raise ValueError(f"Invalid attention schedule profile name {name!r}; expected [A-Za-z][A-Za-z0-9_-]*")


def _validate_step(value: int, name: str, *, minimum: int = 0) -> None:
    # bool is an int subclass, but accepting it makes JSON true a step boundary.
    if type(value) is not int:
        raise TypeError(f"attention_schedule {name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"attention_schedule {name} must be >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class AttentionScheduleRange:
    """Select a prepared profile on [start, end); None ends at the actual total."""

    start: int
    end: int | None
    profile: str

    def __post_init__(self) -> None:
        _validate_step(self.start, "start")
        if self.end is not None:
            _validate_step(self.end, "end")
            if self.end <= self.start:
                raise ValueError("attention_schedule end must be greater than start")
        validate_attention_profile_name(self.profile)


AttentionSchedule: TypeAlias = tuple[AttentionScheduleRange, ...]


@dataclass
class AttentionScheduleTrace:
    """The selected ranges, in sequence order, using each sequence's local step indices."""

    ranges: list[AttentionScheduleRange] = field(default_factory=list)
    _sequence_start: int = field(default=0, init=False)

    def start_sequence(self) -> None:
        self._sequence_start = len(self.ranges)

    def record(self, step: int, profile: str) -> None:
        if len(self.ranges) > self._sequence_start and self.ranges[-1].profile == profile:
            last = self.ranges[-1]
            if last.end == step:
                self.ranges[-1] = AttentionScheduleRange(last.start, step + 1, profile)
                return
            if last.end == step + 1:
                return
        self.ranges.append(AttentionScheduleRange(step, step + 1, profile))


def parse_attention_schedule(value: object) -> AttentionSchedule | None:
    """Detach and normalize request intervals; None inherits, an empty tuple disables.

    JSON request bodies supply lists of mappings. Tuples and typed ranges also
    support normalized sampling parameters and dataclass serialization.
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError("attention_schedule must be a list of ranges or None")

    ranges: list[AttentionScheduleRange] = []
    for item in value:
        if isinstance(item, AttentionScheduleRange):
            entry = item
        elif isinstance(item, Mapping):
            if set(item) != _RANGE_FIELDS:
                raise ValueError("attention_schedule ranges require exactly start, end and profile")
            entry = AttentionScheduleRange(**dict(item))
        else:
            raise TypeError("attention_schedule entries must be mappings or AttentionScheduleRange objects")
        if ranges and (ranges[-1].end is None or entry.start < ranges[-1].end):
            raise ValueError("attention_schedule ranges must be ordered and must not overlap")
        ranges.append(entry)
    return tuple(ranges)


def validate_attention_schedule(
    schedule: AttentionSchedule,
    *,
    profiles: Collection[str] | None = None,
    total_steps: int | None = None,
) -> None:
    """Check normalized intervals against prepared names and the actual sequence.

    Startup can validate names without a sequence. Request preparation validates
    a request's own ranges against the actual total before any denoising forward.
    A bounded range must fit the sequence. An open-ended range that starts at or
    after the end selects nothing, like a gap, so a service default such as
    ``[6, null)`` leaves shorter requests on the base attention.
    """
    if profiles is not None:
        unknown = sorted({entry.profile for entry in schedule if entry.profile not in profiles})
        if unknown:
            raise ValueError(f"attention_schedule references unknown profile(s): {unknown}")
    if total_steps is not None:
        _validate_step(total_steps, "total_steps", minimum=1)
        for entry in schedule:
            if entry.end is not None and entry.end > total_steps:
                raise ValueError(f"attention_schedule range {entry!r} exceeds total_steps={total_steps}")


def require_attention_schedule_fits(schedule: AttentionSchedule, total_steps: int) -> None:
    """Reject, as a client error, a schedule whose ranges do not fit the actual denoise sequence.

    Callers pass the length of the sequence they built, which can differ from the requested
    num_inference_steps (fixed DMD tables, FastH3 positions), before its first denoise forward.
    """
    try:
        validate_attention_schedule(schedule, total_steps=total_steps)
    except ValueError as exc:
        raise InvalidAttentionScheduleError(str(exc)) from exc


def resolve_attention_schedule(
    request_schedule: object,
    default_schedule: object,
    *,
    profiles: Collection[str],
) -> AttentionSchedule:
    """Resolve inherit/disable/replace without changing either input."""
    effective = parse_attention_schedule(default_schedule if request_schedule is None else request_schedule)
    schedule = () if effective is None else effective
    validate_attention_schedule(schedule, profiles=profiles)
    return schedule


def resolve_request_attention_schedule(
    sampling_params: "OmniDiffusionSamplingParams", service: "AttentionScheduleConfig | None"
) -> AttentionSchedule:
    """Resolve one request's schedule against the service configuration.

    Non-empty request sigma windows replace the service step ranges too, so only one kind applies.
    """
    if service is None:
        return resolve_attention_schedule(sampling_params.attention_schedule, (), profiles=())
    default = () if sampling_params.attention_sigma_schedule else service.default
    return resolve_attention_schedule(sampling_params.attention_schedule, default, profiles=service.profiles)


def batch_attention_schedule(schedules: Iterable[AttentionSchedule]) -> AttentionSchedule:
    """One schedule for a batch of resolved schedules. Different ranges must not share a denoise forward."""
    distinct = set(schedules)
    if len(distinct) > 1:
        raise ValueError("attention_schedule values in one batch must be identical")
    return distinct.pop() if distinct else ()


def resolve_batch_attention_schedule(
    sampling_params: Iterable["OmniDiffusionSamplingParams"], service: "AttentionScheduleConfig | None"
) -> AttentionSchedule:
    """Resolve each request's schedule and return the one schedule of the batch."""
    return batch_attention_schedule(resolve_request_attention_schedule(params, service) for params in sampling_params)


def require_request_attention_schedule_fits(
    sampling_params: "OmniDiffusionSamplingParams", service: "AttentionScheduleConfig | None", total_steps: int
) -> AttentionSchedule:
    """Resolve one request's schedule and check it against the sequence the pipeline built.

    Step-mode preparation runs before the runner binds a schedule, so pipelines resolve the
    request's own schedule here instead of reading the forward context. An inherited service
    default serves requests of any length, so it is not checked: a default range that ends after
    this sequence applies up to its last step.
    """
    schedule = resolve_request_attention_schedule(sampling_params, service)
    if schedule and sampling_params.attention_schedule is not None:
        require_attention_schedule_fits(schedule, total_steps)
    return schedule


# Pipeline classes (as registered in the diffusion model registry) that publish denoise progress
# for every denoise forward and honour configured profiles, mapped to the model name in errors.
ATTENTION_SCHEDULE_PIPELINES: Mapping[str, str] = {
    "HunyuanImage3Pipeline": "HunyuanImage-3.0",
    "MiniMaxH3Pipeline": "MiniMax-H3",
    "Wan22I2VPipeline": "Wan2.2",
    "Wan22Pipeline": "Wan2.2",
    "Wan22S2VPipeline": "Wan2.2",
    "Wan22VACEPipeline": "Wan2.2",
}

# Two kinds of diffusion stage run no denoising: a decode-only pipeline class listed here, and a
# stage whose role loads no DiT, such as the encode stage of a Wan2.2 EG or EGD deployment and the
# EGD decode stage, which use the same pipeline class as the denoising stage. Multi-stage endpoints
# copy the request's diffusion params to every diffusion stage, so these stages drop the request's
# step ranges and sigma windows instead of rejecting them.
DECODE_ONLY_PIPELINES = frozenset({"MiniMaxH3DecoderPipeline"})


def stage_runs_denoising(model_class_name: str | None, stage_role: str) -> bool:
    """Whether a diffusion stage runs the denoise loop that attention schedules apply to.

    ``stage_role`` is the stage's role as ``resolve_diffusion_stage_role`` returns it.
    """
    return model_class_name not in DECODE_ONLY_PIPELINES and role_loads_component(stage_role, "dit")


def unsupported_attention_schedule_error(reason: str) -> ValueError:
    """The one startup error for a schedule configuration this service cannot run yet."""
    models = ", ".join(sorted(set(ATTENTION_SCHEDULE_PIPELINES.values())))
    return ValueError(
        f"Unsupported diffusion_attention_schedule: {reason}. Attention schedules currently support "
        f"{models} only. Remove the schedule from this model's config."
    )


def require_attention_schedule_pipeline(pipeline_class_name: str | None, model_class_name: str | None) -> None:
    """Reject configured profiles at startup on a pipeline that is not known to honour them."""
    if pipeline_class_name in ATTENTION_SCHEDULE_PIPELINES:
        return
    raise unsupported_attention_schedule_error(f"model {model_class_name!r} does not support attention profiles yet")


def select_attention_profile(schedule: AttentionSchedule, step_index: int, *, total_steps: int) -> str | None:
    """Return the profile selected at ``step_index``, or None for the base attention in gaps.

    The schedule was validated against ``total_steps`` before denoising started, so this
    only walks the ranges.
    """
    if not 0 <= step_index < total_steps:
        raise ValueError(f"attention_schedule step_index={step_index} must be in [0, total_steps={total_steps})")
    for entry in schedule:
        if step_index < entry.start:
            break
        if entry.end is None or step_index < entry.end:
            return entry.profile
    return None


_SIGMA_FIELDS = frozenset({"low", "high", "profile"})
# Schedulers that build sigmas in float32 can land a few ulps outside [0, 1].
_SIGMA_ROUNDING_TOLERANCE = 1e-6


def _validate_window_bound(value: float, name: str) -> float:
    """Check a user-given window bound is a real number in [0, 1] and return it as a float.

    Unlike checked_sigma, this takes any real (JSON ints, numpy scalars) and allows no rounding.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"attention_sigma_schedule {name} must be a number, got {value!r}")
    # Compare before float(): an int too large for a float would raise OverflowError, not a client error.
    if not 0 <= value <= 1:  # also rejects NaN and infinities
        raise ValueError(f"attention_sigma_schedule {name} must be in [0, 1], got {value!r}")
    # Only float64 or exactly representable values match the JSON window: float(np.float32(0.1)) is
    # 0.10000000149011612, not 0.1, so such a window lands in a different (still correct) batch key.
    return float(value)


@dataclass(frozen=True)
class AttentionSigmaWindow:
    """Select a profile on [low, high); a window ending at 1 also includes 1."""

    low: float
    high: float
    profile: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "low", _validate_window_bound(self.low, "low"))
        object.__setattr__(self, "high", _validate_window_bound(self.high, "high"))
        if self.high <= self.low:
            raise ValueError("attention_sigma_schedule high must be greater than low")
        validate_attention_profile_name(self.profile)


AttentionSigmaSchedule: TypeAlias = tuple[AttentionSigmaWindow, ...]


def parse_attention_sigma_schedule(value: object) -> AttentionSigmaSchedule | None:
    """Detach sigma windows. None inherits, an empty tuple disables."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError("attention_sigma_schedule must be a list of windows or None")
    windows: list[AttentionSigmaWindow] = []
    for item in value:
        if isinstance(item, AttentionSigmaWindow):
            entry = item
        elif isinstance(item, Mapping):
            if set(item) != _SIGMA_FIELDS:
                raise ValueError("attention_sigma_schedule windows require exactly low, high and profile")
            entry = AttentionSigmaWindow(**dict(item))
        else:
            raise TypeError("attention_sigma_schedule entries must be mappings or AttentionSigmaWindow objects")
        if windows and entry.low < windows[-1].high:
            raise ValueError("attention_sigma_schedule windows must be ordered by ascending low and must not overlap")
        windows.append(entry)
    return tuple(windows)


def validate_attention_sigma_schedule(
    schedule: AttentionSigmaSchedule,
    *,
    profiles: Collection[str],
) -> None:
    """Reject windows that name a profile outside ``profiles``."""
    unknown = sorted({entry.profile for entry in schedule if entry.profile not in profiles})
    if unknown:
        raise ValueError(f"attention_sigma_schedule references unknown profile(s): {unknown}")


def resolve_attention_sigma_schedule(
    request_schedule: "AttentionSigmaSchedule | list[dict[str, Any]] | None",
    default_schedule: AttentionSigmaSchedule,
    *,
    profiles: Collection[str],
) -> AttentionSigmaSchedule:
    """Parse the request's windows, or the default when the request sends None, and check their profiles."""
    if request_schedule is None:
        schedule = default_schedule
    else:
        parsed = parse_attention_sigma_schedule(request_schedule)
        assert parsed is not None  # only None parses to None
        schedule = parsed
    validate_attention_sigma_schedule(schedule, profiles=profiles)
    return schedule


def checked_sigma(sigma: float) -> float:
    """Return a scheduler sigma in [0, 1], clamping the float32 rounding of the end points.

    Unlike a window bound, this is a scheduler's float, which may land a few ulps outside [0, 1].
    """
    if not isinstance(sigma, float):
        raise TypeError(f"scheduler sigma must be a float, got {type(sigma).__name__}")
    if not -_SIGMA_ROUNDING_TOLERANCE <= sigma <= 1.0 + _SIGMA_ROUNDING_TOLERANCE:
        raise ValueError(f"scheduler sigma must be in [0, 1], got {sigma!r}")
    return min(max(sigma, 0.0), 1.0)


def select_attention_profile_by_sigma(schedule: AttentionSigmaSchedule, sigma: float) -> str | None:
    """Return the selected name, or None when the sigma is in a gap.

    The windows were validated at admission; ``sigma`` comes from checked_sigma.
    """
    for entry in schedule:
        if entry.low <= sigma < entry.high or entry.high == sigma == 1.0:
            return entry.profile
    return None


def resolve_request_attention_sigma_schedule(
    sampling_params: "OmniDiffusionSamplingParams", service: "AttentionScheduleConfig | None"
) -> AttentionSigmaSchedule:
    """Resolve one request's sigma windows against the service configuration.

    Non-empty request step ranges replace the service sigma windows too, so only one kind applies.
    """
    if service is None:
        return resolve_attention_sigma_schedule(sampling_params.attention_sigma_schedule, (), profiles=())
    default = () if sampling_params.attention_schedule else service.sigma
    return resolve_attention_sigma_schedule(
        sampling_params.attention_sigma_schedule, default, profiles=service.profiles
    )


def batch_attention_sigma_schedule(schedules: Iterable[AttentionSigmaSchedule]) -> AttentionSigmaSchedule:
    """One set of sigma windows for a batch of resolved ones. Different windows must not share a denoise forward."""
    distinct = set(schedules)
    if len(distinct) > 1:
        raise ValueError("attention_sigma_schedule values in one batch must be identical")
    return distinct.pop() if distinct else ()


def resolve_batch_attention_sigma_schedule(
    sampling_params: Iterable["OmniDiffusionSamplingParams"], service: "AttentionScheduleConfig | None"
) -> AttentionSigmaSchedule:
    """Resolve each request's sigma windows and return the one set of the batch."""
    return batch_attention_sigma_schedule(
        resolve_request_attention_sigma_schedule(params, service) for params in sampling_params
    )


def validate_request_attention_schedules(
    sampling_params: "OmniDiffusionSamplingParams", service: "AttentionScheduleConfig | None"
) -> None:
    """Resolve a request's step ranges and sigma windows at admission and reject using both."""
    step_schedule = resolve_request_attention_schedule(sampling_params, service)
    sigma_schedule = resolve_request_attention_sigma_schedule(sampling_params, service)
    if step_schedule and sigma_schedule:
        raise ValueError(
            "a request cannot combine attention_schedule with attention_sigma_schedule, including one set by the "
            "stage's default_sampling_params; send attention_schedule=[] or attention_sigma_schedule=[] to disable "
            "the other"
        )
