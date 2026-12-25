# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Typed runner contracts for models that plug into the omni worker loops.

A model that a runner drives through a non-standard step (multi-frame decode
in the Talker's case) has to answer a handful of attributes and methods. The
runners used to read them with bare ``getattr(model, "x", False)``, which
turns a missing forward into a silent False: the loop never engages, nothing
is logged, and on the NPU the failure surfaces much later as an acl 507035
vector-core fault or an engine that dies with empty audio. The helpers below
make the miss loud in the unit tests instead, and the Protocol gives the
supported surface one name.
"""

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "SupportsKStepDecode",
    "SupportsMRv2MultiFrameDecode",
    "SupportsMultiFrameDecode",
    "get_model_capability",
    "requires_request_sample_eligibility",
    "supports_multi_frame_decode",
]


_LEGACY_MODEL_ATTRIBUTES = {
    "create_custom_sampler": "mrv2_custom_sampler",
    "create_model_state": "create_mrv2_model_state",
    "decode_preprocess_is_identity": "mrv2_decode_preprocess_is_identity",
    "forward_returns_native_aux": "mrv2_forward_returns_native_aux",
    "forward_returns_tensor": "mrv2_forward_returns_tensor",
    "make_omni_output_from_batch": "make_omni_output_mrv2",
    "postprocess_batch": "postprocess_batch_mrv2",
    "prepare_prefill_batch": "preprocess_batch_mrv2",
    "preprocess_decode_rows": "preprocess_decode_batch_mrv2",
    "preprocess_prefill_rows": "preprocess_prefill_rows_mrv2",
    "sampling_context": "mrv2_sampling_context",
    "sampling_needs_runtime_info": "mrv2_sampling_needs_runtime_info",
    "supports_full_graph_aux_outputs": "supports_mrv2_full_graph_aux_outputs",
    "supports_prefix_cache_outputs": "supports_mrv2_prefix_cache_outputs",
}
_MISSING = object()


def get_model_capability(model: object, name: str) -> Any:
    """Prefer the canonical attribute, including an explicit False or None."""
    legacy = _LEGACY_MODEL_ATTRIBUTES.get(name)
    if legacy is None:
        return getattr(model, name, None)

    if not isinstance(model, type):
        try:
            inst_dict = object.__getattribute__(model, "__dict__")
        except AttributeError:
            inst_dict = None
        if inst_dict is not None:
            for attr in (name, legacy):
                if attr in inst_dict:
                    value = getattr(model, attr, _MISSING)
                    if value is not _MISSING:
                        return value

    mro = model.__mro__ if isinstance(model, type) else type(model).__mro__
    for cls in mro:
        cls_dict = cls.__dict__
        for attr in (name, legacy):
            if attr in cls_dict:
                value = getattr(model, attr, _MISSING)
                if value is not _MISSING:
                    return value

    value = getattr(model, name, _MISSING)
    if value is not _MISSING:
        return value
    return getattr(model, legacy, None)


@runtime_checkable
class SupportsMultiFrameDecode(Protocol):
    """The runner contract for Talker-style multi-frame (K-step) decode.

    ``batch_stop_logits`` is public because the runners read it across module
    boundaries: it is the per-request stop-row holder the collapsed head
    fills, and a private name on the model made every reader carry its own
    ``getattr`` guard.
    """

    supports_multi_frame_decode: bool

    @property
    def batch_stop_logits(self) -> Any: ...

    def take_batch_stop_logits(self) -> Any: ...

    def set_batch_stop_logits(self, logits: Any) -> None: ...

    def merge_frame_outputs(self, frame_outputs: list[Any], frame_stop_logits: list[Any]) -> Any: ...


class SupportsKStepDecode(SupportsMultiFrameDecode, Protocol):
    """Model-owned codec state and inputs for the CUDA K-step loop."""

    kstep_continue_token_id: int

    def kstep_rows_ready(self, request_ids: Sequence[str]) -> bool: ...

    def prepare_kstep_inputs(
        self,
        extra: dict[str, Any],
        *,
        num_reqs: int,
        prefilling: Any,
        seed_ids: Any,
        ib_ids: Any,
        logits_idx: Any,
    ) -> None: ...

    def rewrite_kstep_initial_embeds(
        self, inputs_embeds: Any, extra: dict[str, Any], spans: list[tuple[int, int]], input_ids: Any = None
    ) -> None: ...

    def flush_cuda_kstep_feedback(self) -> None: ...


SupportsMRv2MultiFrameDecode = SupportsKStepDecode


# The members a runner actually calls, spelled out instead of read off the
# Protocol: ``SupportsMultiFrameDecode.__protocol_attrs__`` is only filled in on
# Python 3.12+ (typing._get_protocol_attrs sets it when the class is created),
# while this package supports 3.10 (pyproject requires-python >=3.10), where the
# lookup raised AttributeError for every model that armed the flag. The gate
# below and test_runner_contract.py keep this tuple and the Protocol in step.
_REQUIRED_MULTI_FRAME_MEMBERS: tuple[str, ...] = (
    "batch_stop_logits",
    "take_batch_stop_logits",
    "set_batch_stop_logits",
    "merge_frame_outputs",
)

_REQUIRED_KSTEP_MEMBERS: tuple[str, ...] = (
    "kstep_continue_token_id",
    "kstep_rows_ready",
    "prepare_kstep_inputs",
    "rewrite_kstep_initial_embeds",
    "flush_cuda_kstep_feedback",
)


def _missing_members(model: Any, names: tuple[str, ...]) -> list[str]:
    return [name for name in names if not hasattr(model, name)]


def supports_multi_frame_decode(
    model: Any,
    *,
    require_kstep_hooks: bool | None = None,
    mrv2: bool | None = None,
) -> bool:
    """Whether ``model`` runs the multi-frame loop, verified when it says yes.

    Returns False when the flag is off or absent (that is the common case:
    Thinker stages and every model without the loop). When the flag is on but
    a member of the contract is missing, raises TypeError naming what is
    absent -- a dropped forward fails in CI rather than as empty audio on a
    device. Pass ``require_kstep_hooks=True`` to check the CUDA K-step hooks as well.
    """
    if require_kstep_hooks is not None and mrv2 is not None and bool(require_kstep_hooks) != bool(mrv2):
        raise ValueError("Conflicting values for require_kstep_hooks and its deprecated alias mrv2")
    check_kstep_hooks = bool(require_kstep_hooks) if require_kstep_hooks is not None else bool(mrv2)
    flag = getattr(model, "supports_multi_frame_decode", False)
    if not flag:
        return False
    required = _REQUIRED_MULTI_FRAME_MEMBERS
    if check_kstep_hooks:
        required += _REQUIRED_KSTEP_MEMBERS
    missing = _missing_members(model, required)
    if missing:
        raise TypeError(
            f"{type(model).__name__} advertises supports_multi_frame_decode but does not provide "
            f"{sorted(missing)}; the multi-frame runner would silently read defaults"
        )
    return True


def requires_request_sample_eligibility(model: Any) -> bool:
    """Whether ``model`` wants the runner's per-request sample-eligibility rows.

    Off/absent means the runner does not build the rows at all, which is the
    upstream behaviour; the flag is read plainly (no cross-member contract to
    verify).
    """
    return bool(getattr(model, "requires_request_sample_eligibility", False))
