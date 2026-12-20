// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::collections::{BTreeSet, HashMap};

use omni_orchestrator::duplex::{self, InterceptDecision, PollRecord, StageOutputFacts};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyBool, PyInt, PyString};

/// Stateless full-duplex orchestration decisions.
///
/// Callers keep every session, request and pool state and run all side effects;
/// each method returns the decision the Python `DuplexOrchestrator` would take.
/// Request-state arguments are read, never written.
#[pyclass(frozen, module = "_omni_control", name = "DuplexControl")]
pub struct DuplexControl;

fn optional_str(value: &Bound<'_, PyAny>) -> Option<PyBackedStr> {
    value.extract::<PyBackedStr>().ok()
}

/// Stage ids of an iterable; `None` is empty, as Python's `ids or {final}` treats it.
fn int_set(values: &Bound<'_, PyAny>) -> PyResult<BTreeSet<i64>> {
    if values.is_none() {
        return Ok(BTreeSet::new());
    }
    values
        .try_iter()?
        .map(|value| value?.extract::<i64>())
        .collect()
}

fn state_set(state: &Bound<'_, PyAny>, name: &Bound<'_, PyString>) -> PyResult<BTreeSet<i64>> {
    int_set(&state.getattr(name)?)
}

fn strings(values: &[PyBackedStr]) -> impl Iterator<Item = &str> {
    values.iter().map(|value| &**value)
}

fn owned(values: Vec<&str>) -> Vec<String> {
    values.into_iter().map(str::to_owned).collect()
}

#[pymethods]
impl DuplexControl {
    #[new]
    fn new() -> Self {
        Self
    }

    fn failure_may_close_session(&self, request_id: &Bound<'_, PyAny>) -> bool {
        optional_str(request_id).is_none_or(|id| duplex::failure_may_close_session(&id))
    }

    fn draining_logical_id(&self, worker_id: &str) -> Option<String> {
        duplex::draining_logical_id(worker_id).map(str::to_owned)
    }

    #[pyo3(signature = (request_ids, *, dedup))]
    fn data_plane_request_ids(&self, request_ids: Vec<PyBackedStr>, dedup: bool) -> Vec<String> {
        owned(duplex::data_plane_request_ids(strings(&request_ids), dedup))
    }

    fn cleanup_request_ids(
        &self,
        requested: Vec<PyBackedStr>,
        closed_session_request_ids: Vec<PyBackedStr>,
    ) -> Vec<String> {
        owned(duplex::cleanup_request_ids(
            strings(&requested),
            strings(&closed_session_request_ids),
        ))
    }

    fn window_sessions_on_retire(
        &self,
        stage_id: i64,
        replica_id: i64,
        owners: Vec<(PyBackedStr, i64)>,
    ) -> Vec<String> {
        let owners = owners.iter().map(|(session, index)| (&**session, *index));
        owned(duplex::window_sessions_on_retire(
            stage_id, replica_id, owners,
        ))
    }

    fn session_sidecars(
        &self,
        session_id: &str,
        states: Vec<(PyBackedStr, bool, PyBackedStr)>,
    ) -> Vec<String> {
        let states = states
            .iter()
            .map(|(request_id, control_plane, owner)| (&**request_id, *control_plane, &**owner));
        owned(duplex::session_sidecars(session_id, states))
    }

    /// Returns `(action, clear_output_finished, segment_finished, attach_model_turn_id)`.
    #[pyo3(signature = (
        *,
        request_id,
        stage_id,
        fenced,
        runner_present,
        control_plane,
        streaming_enabled,
        poll_segment_finished,
        segment_finished,
        output_finished,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn intercept_stage_output(
        &self,
        request_id: &Bound<'_, PyAny>,
        stage_id: i64,
        fenced: bool,
        runner_present: bool,
        control_plane: bool,
        streaming_enabled: bool,
        poll_segment_finished: Option<bool>,
        segment_finished: bool,
        output_finished: bool,
    ) -> (&'static str, bool, bool, bool) {
        let request_id = optional_str(request_id);
        let facts = StageOutputFacts {
            request_id: request_id.as_deref().unwrap_or(""),
            stage_id,
            fenced,
            runner_present,
            control_plane,
            streaming_enabled,
            poll_segment_finished,
            segment_finished,
            output_finished,
        };
        match duplex::intercept_stage_output(&facts) {
            InterceptDecision::NotSessionOwned => ("not_session_owned", false, false, false),
            InterceptDecision::Drop => ("drop", false, false, false),
            InterceptDecision::TurnController => ("turn_controller", false, false, false),
            InterceptDecision::StageOutput(completion) => (
                "stage_output",
                completion.clear_output_finished,
                completion.segment_finished,
                completion.attach_model_turn_id,
            ),
        }
    }

    /// Maps each request id of `(request_id, segment_finished, segment_generation,
    /// has_finish_reason)` records to `(segment_finished, segment_generation, request_end)`.
    ///
    /// Only an `int` (not `bool`) `segment_generation` is carried over.
    fn stamp_poll<'py>(
        &self,
        records: Vec<(PyBackedStr, bool, Bound<'py, PyAny>, bool)>,
    ) -> HashMap<String, (bool, Option<Bound<'py, PyAny>>, bool)> {
        let stamps = duplex::stamp_poll(records.iter().map(
            |(request_id, segment_finished, generation, has_finish_reason)| PollRecord {
                request_id,
                segment_finished: *segment_finished,
                has_segment_generation: generation.is_instance_of::<PyInt>()
                    && !generation.is_instance_of::<PyBool>(),
                has_finish_reason: *has_finish_reason,
            },
        ));
        stamps
            .iter()
            .map(|(id, stamp)| {
                let generation = stamp.generation_index.map(|index| records[index].2.clone());
                (
                    id.to_owned(),
                    (stamp.segment_finished, generation, stamp.request_end),
                )
            })
            .collect()
    }

    #[pyo3(signature = (*, session_owned, error_finish, segment_finished, stop_reason))]
    fn session_request_error(
        &self,
        session_owned: bool,
        error_finish: bool,
        segment_finished: bool,
        stop_reason: &Bound<'_, PyAny>,
    ) -> Option<String> {
        let stop_reason = optional_str(stop_reason);
        duplex::session_request_error(
            session_owned,
            error_finish,
            segment_finished,
            stop_reason.as_deref(),
        )
    }

    #[pyo3(signature = (req_state, *, stage_id, output_finished))]
    fn routes_final_finished(
        &self,
        req_state: &Bound<'_, PyAny>,
        stage_id: i64,
        output_finished: bool,
    ) -> PyResult<bool> {
        let py = req_state.py();
        Ok(duplex::routes_final_finished(
            req_state
                .getattr(intern!(py, "session_owned"))?
                .is_truthy()?,
            stage_id,
            &state_set(req_state, intern!(py, "final_output_stage_ids"))?,
            req_state
                .getattr(intern!(py, "final_stage_id"))?
                .extract()?,
            output_finished,
        ))
    }

    #[pyo3(signature = (req_state, *, pool_final_output))]
    fn routes_raw_terminal(
        &self,
        req_state: &Bound<'_, PyAny>,
        pool_final_output: bool,
    ) -> PyResult<bool> {
        let py = req_state.py();
        Ok(duplex::routes_raw_terminal(
            req_state
                .getattr(intern!(py, "routed_final_finished"))?
                .is_truthy()?,
            pool_final_output,
            &state_set(req_state, intern!(py, "final_output_stage_ids"))?,
            req_state
                .getattr(intern!(py, "final_stage_id"))?
                .extract()?,
            &state_set(req_state, intern!(py, "finished_final_output_stage_ids"))?,
        ))
    }

    fn model_turn_catch_up(
        &self,
        current_model_turn_id: Option<i64>,
        epoch_matches: bool,
        fence_turn_id: i64,
    ) -> bool {
        duplex::model_turn_catch_up(current_model_turn_id, epoch_matches, fence_turn_id)
    }

    #[pyo3(signature = (*, already_submitted, async_chunk, stage_id, entry_stage_id, final_stage_id))]
    fn may_prewarm_downstream(
        &self,
        already_submitted: bool,
        async_chunk: bool,
        stage_id: i64,
        entry_stage_id: i64,
        final_stage_id: i64,
    ) -> bool {
        duplex::may_prewarm_downstream(
            already_submitted,
            async_chunk,
            stage_id,
            entry_stage_id,
            final_stage_id,
        )
    }

    /// Returns `(source_stage_id, deferred, is_final_update)`.
    fn plan_partial_forward(
        &self,
        stage_id: i64,
        source_stage_id: Option<i64>,
        is_final_update: bool,
        queue_close_after: bool,
    ) -> (i64, bool, bool) {
        let plan = duplex::plan_partial_forward(
            stage_id,
            source_stage_id,
            is_final_update,
            queue_close_after,
        );
        (plan.source_stage_id, plan.deferred, plan.is_final_update)
    }

    /// `downstream_stage_ids` come from `GraphPolicy.prewarm_stages(target, final)`.
    #[pyo3(signature = (req_state, *, target_stage_id, async_chunk, downstream_stage_ids, receives_async_chunks))]
    fn partial_forward_restart(
        &self,
        req_state: &Bound<'_, PyAny>,
        target_stage_id: i64,
        async_chunk: bool,
        downstream_stage_ids: Vec<i64>,
        receives_async_chunks: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let py = req_state.py();
        duplex::partial_forward_restart(
            target_stage_id,
            &state_set(req_state, intern!(py, "finished_stage_ids"))?,
            &state_set(req_state, intern!(py, "stage_submit_ts"))?,
            async_chunk,
            &downstream_stage_ids,
            |stage| receives_async_chunks.call1((stage,))?.is_truthy(),
        )
    }

    fn turn_scoped_stages(
        &self,
        first_stage_id: i64,
        final_stage_id: i64,
        auxiliary_stage_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<i64>> {
        Ok(duplex::turn_scoped_stages(
            first_stage_id,
            final_stage_id,
            &int_set(auxiliary_stage_ids)?,
        ))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DuplexControl>()
}
