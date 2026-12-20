# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Differential checks of ``_omni_control.DuplexControl`` against the Python
``DuplexOrchestrator`` decisions at the pinned revision."""

import itertools
from types import SimpleNamespace

import pytest

_omni_control = pytest.importorskip("_omni_control")


@pytest.fixture(scope="module")
def control():
    return _omni_control.DuplexControl()


def _fields(request_id):
    if not isinstance(request_id, str):
        return None
    parts = request_id.split(".")
    if len(parts) != 6 or parts[0] != "duplex-s" or parts[2] != "e" or parts[4] != "r":
        return None
    return parts[1], parts[3], parts[5]


def _is_turn_controller(request_id) -> bool:
    fields = _fields(request_id)
    return fields is not None and fields[2] == "turn_controller"


def _is_auxiliary(request_id) -> bool:
    fields = _fields(request_id)
    return fields is not None and fields[2].startswith("auxiliary-")


SIDECAR = "duplex-s.c2Vzc2lvbi_OsQ.e.0.r.turn_controller"
DATA = "duplex-s.c2Vzc2lvbi_OsQ.e.3.r.stage0-turn2"
AUXILIARY = "duplex-s.c2Vzc2lvbi_OsQ.e.3.r.auxiliary-commit"
REQUEST_IDS = [
    SIDECAR,
    DATA,
    AUXILIARY,
    "plain",
    "duplex-s.a.e.1.r",
    "duplex-s.a.e.1.r.turn_controller.x",
    "duplex-s.a.E.1.r.turn_controller",
    "duplex-s.a.e.0.r.turn_controller2",
    "",
]


def test_duplex_control_is_stateless_and_registered(control):
    assert _omni_control.API_VERSION == 1
    assert isinstance(control, _omni_control.DuplexControl)
    with pytest.raises(AttributeError):
        control.extra = 1


@pytest.mark.parametrize("request_id", [*REQUEST_IDS, None, 7])
def test_duplex_request_classification_matches_contracts(control, request_id):
    assert control.failure_may_close_session(request_id) is (not _is_auxiliary(request_id))
    if isinstance(request_id, str):
        kept = control.data_plane_request_ids([request_id], dedup=False)
        assert kept == ([] if _is_turn_controller(request_id) else [request_id])


@pytest.mark.parametrize(
    "worker_id",
    [f"{DATA}.g.abc", "duplex-s.a.g.b.g.c", "other.g.abc", DATA, ".g.", "duplex-s..g."],
)
def test_duplex_draining_worker_id_matches_rpartition(control, worker_id):
    head, sep, _ = worker_id.rpartition(".g.")
    expected = head if sep and head.startswith("duplex-s.") else None
    assert control.draining_logical_id(worker_id) == expected


def test_duplex_data_plane_and_cleanup_ids_match_python(control):
    ids = [DATA, SIDECAR, DATA, "plain", SIDECAR, AUXILIARY]
    assert control.data_plane_request_ids(ids, dedup=False) == [rid for rid in ids if not _is_turn_controller(rid)]
    assert control.data_plane_request_ids(ids, dedup=True) == [
        rid for rid in dict.fromkeys(ids) if not _is_turn_controller(rid)
    ]
    stale = ["c", DATA, "d", "c"]
    assert control.cleanup_request_ids(ids, stale) == list(dict.fromkeys([*dict.fromkeys(ids), *stale]))
    assert control.cleanup_request_ids([], []) == []


def test_duplex_retire_and_sidecar_selection_match_python(control):
    owners = {"s1": (1, object()), "s2": (0, object()), "s3": (1, object())}
    for stage_id, replica_id in itertools.product((0, 1), (0, 1, 2)):
        expected = [sid for sid, (index, _) in owners.items() if stage_id == 0 and index == replica_id]
        pairs = [(sid, index) for sid, (index, _) in owners.items()]
        assert control.window_sessions_on_retire(stage_id, replica_id, pairs) == expected
    states = [("r1", True, "s1"), ("r2", False, "s1"), ("r3", True, "s2"), ("r4", True, "s1")]
    for session_id in ("s1", "s2", "s3"):
        expected = [rid for rid, plane, owner in states if plane and owner == session_id]
        assert control.session_sidecars(session_id, states) == expected


def _python_intercept(request_id, stage_id, fenced, runner, plane, streaming, poll, seg, out_finished):
    if not fenced:
        return ("not_session_owned", False, False, False)
    if not runner:
        return ("drop", False, False, False)
    if plane or _is_turn_controller(request_id):
        return ("turn_controller", False, False, False)
    poll_segment_finished = bool(streaming and seg) if poll is None else bool(poll)
    clear = bool(streaming and poll_segment_finished and out_finished)
    finished = bool(out_finished and not clear) or bool(streaming and poll_segment_finished)
    return ("stage_output", clear, finished, stage_id == 0)


@pytest.mark.parametrize("request_id", [DATA, SIDECAR])
def test_duplex_intercept_matches_python_for_every_flag_combination(control, request_id):
    booleans = (False, True)
    for stage_id, fenced, runner, plane, streaming, poll, seg, out_finished in itertools.product(
        (0, 1), booleans, booleans, booleans, booleans, (None, False, True), booleans, booleans
    ):
        decision = control.intercept_stage_output(
            request_id=request_id,
            stage_id=stage_id,
            fenced=fenced,
            runner_present=runner,
            control_plane=plane,
            streaming_enabled=streaming,
            poll_segment_finished=poll,
            segment_finished=seg,
            output_finished=out_finished,
        )
        assert decision == _python_intercept(
            request_id, stage_id, fenced, runner, plane, streaming, poll, seg, out_finished
        )


def _python_stamps(records):
    segment, generation, ends = {}, {}, set()
    for rid, seg, value, has_finish in records:
        segment[rid] = seg
        if not isinstance(value, bool) and isinstance(value, int):
            generation[rid] = value
        if has_finish and not seg:
            ends.add(rid)
    return {rid: (seg and rid not in ends, generation.get(rid), rid in ends) for rid, seg in segment.items()}


def test_duplex_poll_stamps_match_python(control):
    class Generation(int):
        pass

    marker = Generation(9)
    records = [
        ("a", False, None, True),
        ("a", True, 4, False),
        ("b", True, True, False),
        ("b", True, 5, True),
        ("c", False, 6, False),
        ("c", False, None, True),
        ("d", True, marker, False),
        ("d", True, 2.0, False),
    ]
    stamps = control.stamp_poll(records)
    assert stamps == _python_stamps(records)
    assert stamps["d"][1] is marker
    assert control.stamp_poll([]) == {}


@pytest.mark.parametrize("stop_reason", ["context overflow", "", None, 151645])
def test_duplex_session_request_error_matches_python(control, stop_reason):
    for owned, error_finish, segment in itertools.product((False, True), repeat=3):
        if not owned or not error_finish or segment:
            expected = None
        else:
            expected = stop_reason if isinstance(stop_reason, str) and stop_reason else "duplex session request failed"
        actual = control.session_request_error(
            session_owned=owned, error_finish=error_finish, segment_finished=segment, stop_reason=stop_reason
        )
        assert actual == expected


def test_duplex_final_and_raw_terminal_routing_match_python(control):
    id_sets = [set(), {2}, {1, 2}, {0, 1, 2, 3}]
    for final_ids, finished_ids, stage_id, owned, routed, final_output, out_finished in itertools.product(
        id_sets, id_sets, (1, 2), (False, True), (False, True), (False, True), (False, True)
    ):
        state = SimpleNamespace(
            session_owned=owned,
            final_output_stage_ids=final_ids,
            final_stage_id=2,
            finished_final_output_stage_ids=finished_ids,
            routed_final_finished=routed,
        )
        effective = final_ids or {2}
        assert control.routes_final_finished(state, stage_id=stage_id, output_finished=out_finished) is bool(
            owned and stage_id in effective and out_finished
        )
        expected = not routed and final_output and effective.issubset(finished_ids)
        assert control.routes_raw_terminal(state, pool_final_output=final_output) is expected


def test_duplex_model_turn_catch_up_matches_python(control):
    for current, previous_epoch, epoch, turn in itertools.product(
        (None, "x", True, 0, 2, 5), (None, 1, 2), (1, 2), (0, 2, 3)
    ):
        expected = not isinstance(current, int) or previous_epoch != epoch or current < turn
        native_current = current if isinstance(current, int) else None
        assert control.model_turn_catch_up(native_current, previous_epoch == epoch, turn) is expected


def test_duplex_prewarm_plan_matches_python(control):
    for already, async_chunk, stage_id, entry, final in itertools.product(
        (False, True), (False, True), (0, 1), (0, 1), (0, 1, 2)
    ):
        expected = not already and async_chunk and stage_id == entry and final > stage_id
        actual = control.may_prewarm_downstream(
            already_submitted=already,
            async_chunk=async_chunk,
            stage_id=stage_id,
            entry_stage_id=entry,
            final_stage_id=final,
        )
        assert actual is expected


def test_duplex_partial_forward_plan_matches_python(control):
    for source, stage_id, final_update, close_after in itertools.product(
        (None, 0, 1, 2), (0, 1, 2), (False, True), (False, True)
    ):
        expected_source = stage_id if source is None else source
        assert control.plan_partial_forward(stage_id, source, final_update, close_after) == (
            expected_source,
            expected_source != stage_id,
            final_update and not close_after,
        )


def test_duplex_partial_forward_restart_matches_python(control):
    receivers = {2, 3}
    auxiliary = {3}
    id_sets = [set(), {1}, {2}, {1, 2}, {0, 1, 2, 3}]
    for target, finished, submitted, async_chunk in itertools.product((0, 1, 2, 3), id_sets, id_sets, (False, True)):
        state = SimpleNamespace(finished_stage_ids=finished, stage_submit_ts=dict.fromkeys(submitted, 1.0))
        expected = target in finished or (
            async_chunk
            and target not in state.stage_submit_ts
            and any(
                stage in receivers and stage not in state.stage_submit_ts and stage not in auxiliary
                for stage in range(target + 1, 3 + 1)
            )
        )
        downstream = [stage for stage in range(target + 1, 3 + 1) if stage not in auxiliary]
        actual = control.partial_forward_restart(
            state,
            target_stage_id=target,
            async_chunk=async_chunk,
            downstream_stage_ids=downstream,
            receives_async_chunks=receivers.__contains__,
        )
        assert actual is expected


def test_duplex_partial_forward_restart_probes_unsubmitted_downstream_in_order(control):
    probed = []

    def receives(stage):
        probed.append(stage)
        return stage == 3

    state = SimpleNamespace(finished_stage_ids=set(), stage_submit_ts={2: 1.0})
    assert control.partial_forward_restart(
        state, target_stage_id=1, async_chunk=True, downstream_stage_ids=[2, 3, 4], receives_async_chunks=receives
    )
    assert probed == [3]

    def failing(stage):
        raise LookupError(stage)

    with pytest.raises(LookupError):
        control.partial_forward_restart(
            state, target_stage_id=1, async_chunk=True, downstream_stage_ids=[3], receives_async_chunks=failing
        )


def test_duplex_turn_scoped_stages_match_python(control):
    auxiliary = {2}
    for start, final in itertools.product((0, 1, 4), (0, 3)):
        expected = [s for s in range(start, final + 1) if s not in auxiliary]
        assert control.turn_scoped_stages(start, final, auxiliary) == expected


def test_duplex_control_rejects_malformed_inputs(control):
    with pytest.raises(TypeError):
        control.data_plane_request_ids([DATA, 3], dedup=False)
    with pytest.raises(TypeError):
        control.turn_scoped_stages(0, 2, {"x"})
    with pytest.raises(TypeError):
        control.intercept_stage_output(request_id=DATA, stage_id=0)
    with pytest.raises(AttributeError):
        control.routes_raw_terminal(SimpleNamespace(), pool_final_output=True)
