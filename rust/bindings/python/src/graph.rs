// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Python adapter for `omni_orchestrator::graph`.
//!
//! Request state is read from the caller's `OrchestratorRequestState` per call;
//! no state is retained between calls and no payloads cross the boundary.
//! Stage sets of a registered state are read from its Rust-owned progress.

use omni_orchestrator::graph::{
    self, CleanupMember, ForwardCheck, OutputPlan, RequestProgress, StageGraph, StageId,
    StageOutputEvent,
};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;

use crate::progress::{stage_ids, StageIdSet};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GraphPolicy>()?;
    m.add_class::<GraphOutputPlan>()?;
    Ok(())
}

fn final_targets(state: &Bound<'_, PyAny>) -> PyResult<RequestProgress> {
    let py = state.py();
    Ok(RequestProgress {
        final_stage_id: state.getattr(intern!(py, "final_stage_id"))?.extract()?,
        final_output_stage_ids: stage_ids(&state.getattr(intern!(py, "final_output_stage_ids"))?)?,
        ..RequestProgress::default()
    })
}

fn session_flags(state: &Bound<'_, PyAny>) -> PyResult<RequestProgress> {
    let py = state.py();
    Ok(RequestProgress {
        session_owned: state.getattr(intern!(py, "session_owned"))?.is_truthy()?,
        streaming: state
            .getattr(intern!(py, "streaming"))?
            .getattr(intern!(py, "enabled"))?
            .is_truthy()?,
        ..RequestProgress::default()
    })
}

fn progress(state: &Bound<'_, PyAny>) -> PyResult<RequestProgress> {
    let py = state.py();
    let targets = final_targets(state)?;
    Ok(RequestProgress {
        final_stage_id: targets.final_stage_id,
        final_output_stage_ids: targets.final_output_stage_ids,
        finished_final_output_stage_ids: stage_ids(
            &state.getattr(intern!(py, "finished_final_output_stage_ids"))?,
        )?,
        finished_stage_ids: stage_ids(&state.getattr(intern!(py, "finished_stage_ids"))?)?,
        submitted_stage_ids: stage_ids(&state.getattr(intern!(py, "stage_submit_ts"))?)?,
        skip_legacy_stage_forward: state
            .getattr(intern!(py, "skip_legacy_stage_forward"))?
            .is_truthy()?,
        ..session_flags(state)?
    })
}

fn graph_error(err: graph::GraphError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Routing plan for one processed stage output.
#[pyclass(frozen, module = "_omni_control")]
pub struct GraphOutputPlan {
    stage_id: StageId,
    plan: OutputPlan,
}

#[pymethods]
impl GraphOutputPlan {
    #[getter]
    fn stage_id(&self) -> StageId {
        self.stage_id
    }

    #[getter]
    fn cfg_companion_ready(&self) -> bool {
        self.plan.cfg_companion_ready
    }

    #[getter]
    fn mark_stage_finished(&self) -> bool {
        self.plan.mark_stage_finished
    }

    #[getter]
    fn mark_final_output_finished(&self) -> bool {
        self.plan.mark_final_output_finished
    }

    /// One of ``none``, ``yield``, ``emit``, ``defer_final`` or ``metrics``.
    #[getter]
    fn delivery(&self) -> &'static str {
        self.plan.delivery.as_str()
    }

    #[getter]
    fn message_finished(&self) -> bool {
        self.plan.message_finished
    }

    #[getter]
    fn request_finished(&self) -> bool {
        self.plan.request_finished
    }

    #[getter]
    fn capture_pd_prefill(&self) -> bool {
        self.plan.capture_pd_prefill
    }

    fn __repr__(&self) -> String {
        format!("GraphOutputPlan({:?})", self.plan)
    }
}

/// Stage-graph routing, completion, abort and cleanup policy.
#[pyclass(frozen, module = "_omni_control")]
pub struct GraphPolicy {
    graph: StageGraph,
}

#[pymethods]
impl GraphPolicy {
    /// ``sources[i]`` lists stage ``i``'s declared inputs; ``auxiliary`` covers
    /// ``max(len(sources), num_stages)`` stages.
    #[new]
    fn new(sources: Vec<Vec<StageId>>, auxiliary: Vec<bool>, num_stages: usize) -> PyResult<Self> {
        let graph = StageGraph::new(sources, auxiliary, num_stages).map_err(graph_error)?;
        Ok(Self { graph })
    }

    #[getter]
    fn num_stages(&self) -> usize {
        self.graph.num_stages()
    }

    #[pyo3(signature = (src, target=None))]
    fn next_stage(&self, src: StageId, target: Option<StageId>) -> PyResult<StageId> {
        self.graph.next_stage(src, target).map_err(graph_error)
    }

    fn successors(&self, src: StageId) -> Vec<StageId> {
        self.graph.successors(src)
    }

    fn prewarm_stages(&self, entry: StageId, final_stage: StageId) -> PyResult<Vec<StageId>> {
        self.graph
            .prewarm_stages(entry, final_stage)
            .map_err(graph_error)
    }

    fn upstream_source(&self, stage: StageId) -> StageId {
        self.graph.upstream_source(stage)
    }

    #[allow(clippy::too_many_arguments)]
    #[staticmethod]
    #[pyo3(signature = (
        req_state, *, stage_id, finished, segment_finished, cfg_companion, final_output,
        yield_stage, has_stage_metrics, async_chunk, pd_prefill_stage=None
    ))]
    fn plan_stage_output(
        req_state: &Bound<'_, PyAny>,
        stage_id: StageId,
        finished: bool,
        segment_finished: bool,
        cfg_companion: bool,
        final_output: bool,
        yield_stage: bool,
        has_stage_metrics: bool,
        async_chunk: bool,
        pd_prefill_stage: Option<StageId>,
    ) -> PyResult<GraphOutputPlan> {
        let event = StageOutputEvent {
            stage_id,
            finished,
            segment_finished,
            cfg_companion,
            stage_final_output: final_output,
            yield_stage,
            has_stage_metrics,
            async_chunk,
            pd_prefill_stage,
        };
        Ok(GraphOutputPlan {
            stage_id,
            plan: graph::plan_stage_output(&progress(req_state)?, &event),
        })
    }

    /// Adds the stage marks of ``plan`` to ``req_state``. A registered state's
    /// marks land in its Rust-owned progress.
    #[staticmethod]
    fn commit_stage_marks(
        req_state: &Bound<'_, PyAny>,
        plan: &Bound<'_, GraphOutputPlan>,
    ) -> PyResult<()> {
        let py = req_state.py();
        let plan = plan.get();
        let marks = [
            (
                plan.plan.mark_stage_finished,
                intern!(py, "finished_stage_ids"),
            ),
            (
                plan.plan.mark_final_output_finished,
                intern!(py, "finished_final_output_stage_ids"),
            ),
        ];
        for (mark, name) in marks {
            if mark {
                let field = req_state.getattr(name)?;
                if let Ok(view) = field.cast::<StageIdSet>() {
                    view.get().add(plan.stage_id);
                } else {
                    field.call_method1(intern!(py, "add"), (plan.stage_id,))?;
                }
            }
        }
        Ok(())
    }

    /// Returns ``skip``, ``defer_cfg`` or ``forward``. ``receives_async_chunks(stage)``
    /// and ``cfg_companions_pending()`` are called only when their answer can
    /// change the result.
    #[allow(clippy::too_many_arguments)]
    #[staticmethod]
    #[pyo3(signature = (
        req_state, *, next_stage, num_stages, finished, segment_finished, async_chunk,
        receives_async_chunks, cfg_companions_pending
    ))]
    fn forward_decision(
        req_state: &Bound<'_, PyAny>,
        next_stage: StageId,
        num_stages: usize,
        finished: bool,
        segment_finished: bool,
        async_chunk: bool,
        receives_async_chunks: &Bound<'_, PyAny>,
        cfg_companions_pending: &Bound<'_, PyAny>,
    ) -> PyResult<&'static str> {
        let check = ForwardCheck {
            next_stage,
            num_stages,
            finished,
            segment_finished,
            async_chunk,
        };
        let py = req_state.py();
        let state = RequestProgress {
            final_stage_id: req_state
                .getattr(intern!(py, "final_stage_id"))?
                .extract()?,
            skip_legacy_stage_forward: req_state
                .getattr(intern!(py, "skip_legacy_stage_forward"))?
                .is_truthy()?,
            submitted_stage_ids: stage_ids(&req_state.getattr(intern!(py, "stage_submit_ts"))?)?,
            ..session_flags(req_state)?
        };
        let decision = graph::forward_decision(
            &state,
            &check,
            |stage| receives_async_chunks.call1((stage,))?.is_truthy(),
            || cfg_companions_pending.call0()?.is_truthy(),
        )?;
        Ok(decision.as_str())
    }

    #[staticmethod]
    #[pyo3(signature = (req_state, *, finished, final_only))]
    fn first_forward_is_final(
        req_state: &Bound<'_, PyAny>,
        finished: bool,
        final_only: bool,
    ) -> PyResult<bool> {
        Ok(graph::first_forward_is_final(
            &session_flags(req_state)?,
            finished,
            final_only,
        ))
    }

    #[staticmethod]
    #[pyo3(signature = (req_state, *, state_live, finished, first_update_final))]
    fn needs_terminal_forward(
        req_state: &Bound<'_, PyAny>,
        state_live: bool,
        finished: bool,
        first_update_final: bool,
    ) -> PyResult<bool> {
        Ok(graph::needs_terminal_forward(
            &session_flags(req_state)?,
            state_live,
            finished,
            first_update_final,
        ))
    }

    /// Returns ``(flush_pending, cleanup)``.
    #[staticmethod]
    #[pyo3(signature = (req_state, *, has_pending, request_finished))]
    fn plan_completion(
        req_state: &Bound<'_, PyAny>,
        has_pending: bool,
        request_finished: bool,
    ) -> PyResult<(bool, bool)> {
        let py = req_state.py();
        let mut state = RequestProgress {
            session_owned: req_state
                .getattr(intern!(py, "session_owned"))?
                .is_truthy()?,
            ..RequestProgress::default()
        };
        if has_pending {
            state.submitted_stage_ids =
                stage_ids(&req_state.getattr(intern!(py, "stage_submit_ts"))?)?;
            state.finished_stage_ids =
                stage_ids(&req_state.getattr(intern!(py, "finished_stage_ids"))?)?;
        }
        let plan = graph::plan_completion(&state, has_pending, request_finished);
        Ok((plan.flush_pending, plan.cleanup))
    }

    /// Returns ``(terminal, mark_stage_finished, mark_final_output_finished)``.
    #[staticmethod]
    #[pyo3(signature = (req_state, *, stage_id, has_finish_reason, segment_finished))]
    fn plan_raw_terminal_mark(
        req_state: &Bound<'_, PyAny>,
        stage_id: StageId,
        has_finish_reason: bool,
        segment_finished: bool,
    ) -> PyResult<(bool, bool, bool)> {
        let mark = graph::plan_raw_terminal_mark(
            &final_targets(req_state)?,
            stage_id,
            has_finish_reason,
            segment_finished,
        );
        Ok((
            mark.terminal,
            mark.mark_stage_finished,
            mark.mark_final_output_finished,
        ))
    }

    /// Returns ``session``, ``flush_pending``, ``await_pending``, ``ignore`` or ``emit_empty``.
    #[staticmethod]
    #[pyo3(signature = (req_state, *, has_pending, final_output))]
    fn raw_terminal_action(
        req_state: &Bound<'_, PyAny>,
        has_pending: bool,
        final_output: bool,
    ) -> PyResult<&'static str> {
        let action =
            graph::plan_raw_terminal_finish(&progress(req_state)?, has_pending, final_output);
        Ok(action.as_str())
    }

    #[staticmethod]
    #[pyo3(signature = (*, final_output, stage_type))]
    fn collects_abort_outputs(final_output: bool, stage_type: &Bound<'_, PyAny>) -> PyResult<bool> {
        let diffusion = stage_type.eq(intern!(stage_type.py(), "diffusion"))?;
        Ok(graph::pool_collects_abort_outputs(final_output, diffusion))
    }

    #[staticmethod]
    #[pyo3(signature = (req_state, *, stage_id))]
    fn abort_output_targets(req_state: &Bound<'_, PyAny>, stage_id: StageId) -> PyResult<bool> {
        Ok(final_targets(req_state)?.targets_final_output(stage_id))
    }

    #[staticmethod]
    fn terminal_abort_flags(request_ids: Vec<String>) -> Vec<bool> {
        graph::terminal_abort_flags(&request_ids)
    }

    /// ``members`` holds ``(request_id, cfg_parent_id, companion_done)``. Returns
    /// the deduplicated batch and ``(parent_id, companion_id)`` orphan pairs.
    #[staticmethod]
    fn plan_cleanup(
        members: Vec<(String, Option<String>, bool)>,
    ) -> (Vec<String>, Vec<(String, String)>) {
        let members: Vec<CleanupMember> = members
            .into_iter()
            .map(|(request_id, cfg_parent, companion_done)| CleanupMember {
                request_id,
                cfg_parent,
                companion_done,
            })
            .collect();
        let plan = graph::plan_cleanup(&members);
        (plan.request_ids, plan.orphaned_parents)
    }

    #[staticmethod]
    fn extend_cleanup_ids(
        request_ids: Vec<String>,
        companion_groups: Vec<Vec<String>>,
    ) -> Vec<String> {
        graph::extend_cleanup_ids(request_ids, companion_groups)
    }
}
