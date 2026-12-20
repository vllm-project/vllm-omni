// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Python adapter for `omni_orchestrator::lifecycle`.
//!
//! Stage facts are read from the live orchestrator only when a decision needs
//! them: `stage_pools[i]` (`live_replica_ids()`, `stage_type`,
//! `takes_full_payload_input`, `per_sample_kv`, `will_watermark(params)`) and
//! the orchestrator hooks `_native_stage_profile(i)`,
//! `_stage_receives_async_chunks(i)` and `_per_sample_kv_limit(i)`. Nothing is
//! retained between calls and no payloads cross the boundary.

use omni_orchestrator::graph::StageId;
use omni_orchestrator::lifecycle::{
    self, Admission, Continuation, Decision, DispatchError, DispatchFacts, Failure, Rejection,
    ReplicaId, ReplicaLoss, StageProbe, StageProfile,
};
use pyo3::exceptions::{PyAttributeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyIterator, PyString};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LifecyclePolicy>()?;
    m.add_class::<LifecycleFailure>()?;
    m.add_class::<AdmissionRejection>()?;
    m.add_class::<ContinuationPlan>()?;
    m.add_class::<DispatchFailurePlan>()?;
    m.add_class::<StrandedRequests>()?;
    Ok(())
}

struct OrchestratorProbe<'py> {
    orchestrator: Bound<'py, PyAny>,
    pools: Bound<'py, PyAny>,
    params: Option<Bound<'py, PyAny>>,
}

impl<'py> OrchestratorProbe<'py> {
    fn new(orchestrator: &Bound<'py, PyAny>, params: Option<&Bound<'py, PyAny>>) -> PyResult<Self> {
        Ok(Self {
            pools: orchestrator.getattr(intern!(orchestrator.py(), "stage_pools"))?,
            orchestrator: orchestrator.clone(),
            params: params.cloned(),
        })
    }

    fn pool(&self, stage: StageId) -> PyResult<Bound<'py, PyAny>> {
        self.pools.get_item(stage)
    }

    fn params(&self, stage: StageId) -> PyResult<Bound<'py, PyAny>> {
        match &self.params {
            Some(params) => params.get_item(stage),
            None => Err(PyValueError::new_err("sampling params were not supplied")),
        }
    }

    fn hook(&self, name: &Bound<'py, PyString>, stage: StageId) -> PyResult<Bound<'py, PyAny>> {
        self.orchestrator.call_method1(name, (stage,))
    }
}

/// A request's `n`: a machine integer, or the Python object itself when it
/// is not an exact `int` that fits, compared and printed as Python does.
enum Samples<'py> {
    Int(i64),
    Object(Bound<'py, PyAny>),
}

impl<'py> StageProbe for OrchestratorProbe<'py> {
    type Error = PyErr;
    type Samples = Samples<'py>;

    fn has_live_replica(&mut self, stage: StageId) -> PyResult<bool> {
        let py = self.pools.py();
        self.pool(stage)?
            .call_method0(intern!(py, "live_replica_ids"))?
            .is_truthy()
    }

    fn stage_type(&mut self, stage: StageId) -> PyResult<Option<String>> {
        let py = self.pools.py();
        self.pool(stage)?
            .getattr(intern!(py, "stage_type"))?
            .extract()
    }

    fn profile(&mut self, stage: StageId) -> PyResult<StageProfile> {
        let py = self.pools.py();
        let (
            qwen3_omni,
            dflash,
            async_scheduling,
            prefix_caching,
            native_mrv2,
            native_qwen3_resumable,
            supports_duplex_mrv2,
        ) = self
            .hook(intern!(py, "_native_stage_profile"), stage)?
            .extract()?;
        Ok(StageProfile {
            qwen3_omni,
            dflash,
            async_scheduling,
            prefix_caching,
            native_mrv2,
            native_qwen3_resumable,
            supports_duplex_mrv2,
        })
    }

    fn receives_async_chunks(&mut self, stage: StageId) -> PyResult<bool> {
        let py = self.pools.py();
        self.hook(intern!(py, "_stage_receives_async_chunks"), stage)?
            .is_truthy()
    }

    fn takes_full_payload_input(&mut self, stage: StageId) -> PyResult<bool> {
        let py = self.pools.py();
        self.pool(stage)?
            .getattr(intern!(py, "takes_full_payload_input"))?
            .is_truthy()
    }

    fn per_sample_kv(&mut self, stage: StageId) -> PyResult<bool> {
        let py = self.pools.py();
        self.pool(stage)?
            .getattr(intern!(py, "per_sample_kv"))?
            .is_truthy()
    }

    fn per_sample_kv_limit(&mut self, stage: StageId) -> PyResult<Option<i64>> {
        let py = self.pools.py();
        let limit = self.hook(intern!(py, "_per_sample_kv_limit"), stage)?;
        if limit.is_instance_of::<PyFloat>() {
            return Ok(None);
        }
        limit.extract().map(Some)
    }

    fn samples(&mut self, stage: StageId) -> PyResult<Samples<'py>> {
        let py = self.pools.py();
        let n = match self.params(stage)?.getattr(intern!(py, "n")) {
            Ok(n) => n,
            Err(err) if err.is_instance_of::<PyAttributeError>(py) => return Ok(Samples::Int(1)),
            Err(err) => return Err(err),
        };
        if !n.is_truthy()? {
            return Ok(Samples::Int(1));
        }
        if n.is_exact_instance_of::<PyInt>() {
            if let Ok(value) = n.extract::<i64>() {
                return Ok(Samples::Int(value));
            }
        }
        Ok(Samples::Object(n))
    }

    fn samples_exceed(&mut self, n: &Samples<'py>, bound: i64) -> PyResult<bool> {
        match n {
            Samples::Int(value) => Ok(*value > bound),
            Samples::Object(n) => n.gt(bound),
        }
    }

    fn render_samples(&mut self, n: &Samples<'py>) -> PyResult<String> {
        match n {
            Samples::Int(value) => Ok(value.to_string()),
            Samples::Object(n) => {
                let py = n.py();
                let format = py
                    .import(intern!(py, "builtins"))?
                    .getattr(intern!(py, "format"))?;
                format.call1((n,))?.extract()
            }
        }
    }

    fn will_watermark(&mut self, stage: StageId) -> PyResult<bool> {
        let py = self.pools.py();
        let params = self.params(stage)?;
        self.pool(stage)?
            .call_method1(intern!(py, "will_watermark"), (params,))?
            .is_truthy()
    }
}

/// A request-scoped failure for the orchestrator's existing failure effects.
///
/// ``kind`` is ``"dead_stage"``, ``"dead_replica"`` or ``"client_error"``.
/// ``status_code`` and ``error_type`` are ``None`` when the defaults apply.
#[pyclass(frozen, module = "_omni_control")]
pub struct LifecycleFailure {
    failure: Failure,
}

#[pymethods]
impl LifecycleFailure {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.failure {
            Failure::DeadStage { .. } => "dead_stage",
            Failure::DeadReplica { .. } => "dead_replica",
            Failure::Client(_) => "client_error",
        }
    }

    #[getter]
    fn stage_id(&self) -> StageId {
        match &self.failure {
            Failure::DeadStage { stage } | Failure::DeadReplica { stage, .. } => *stage,
            Failure::Client(client) => client.stage,
        }
    }

    #[getter]
    fn replica_id(&self) -> Option<ReplicaId> {
        match self.failure {
            Failure::DeadReplica { replica, .. } => Some(replica),
            _ => None,
        }
    }

    /// Whether the dispatching request is failed first when its replica is evicted.
    #[getter]
    fn attributed(&self) -> bool {
        matches!(
            self.failure,
            Failure::DeadReplica {
                attributed: true,
                ..
            }
        )
    }

    #[getter]
    fn message(&self) -> Option<&str> {
        match &self.failure {
            Failure::Client(client) => Some(&client.message),
            _ => None,
        }
    }

    #[getter]
    fn status_code(&self) -> Option<i64> {
        match &self.failure {
            Failure::Client(client) => client.status,
            _ => None,
        }
    }

    #[getter]
    fn error_type(&self) -> Option<&str> {
        match &self.failure {
            Failure::Client(client) => client.error_type.as_deref(),
            _ => None,
        }
    }

    #[getter]
    fn release_owners(&self) -> bool {
        matches!(&self.failure, Failure::Client(client) if client.release_owners)
    }

    fn __repr__(&self) -> String {
        format!("LifecycleFailure({:?})", self.failure)
    }
}

fn failure(failure: Failure) -> LifecycleFailure {
    LifecycleFailure { failure }
}

/// A rejected admission and when the submission's artifact dirs are released.
#[pyclass(frozen, module = "_omni_control")]
pub struct AdmissionRejection {
    rejection: Rejection,
}

#[pymethods]
impl AdmissionRejection {
    #[getter]
    fn failure(&self) -> LifecycleFailure {
        failure(self.rejection.failure.clone())
    }

    /// Whether artifact dirs are released before the failure runs (else after).
    #[getter]
    fn release_artifacts_first(&self) -> bool {
        self.rejection.release_artifacts_first
    }

    fn __repr__(&self) -> String {
        format!("AdmissionRejection({:?})", self.rejection)
    }
}

/// Placement of a run request at its receiver stage, or its rejection.
#[pyclass(frozen, module = "_omni_control")]
pub struct ContinuationPlan {
    decision: Decision<Continuation>,
}

impl ContinuationPlan {
    fn accepted(&self) -> PyResult<&Continuation> {
        match &self.decision {
            Decision::Proceed(plan) => Ok(plan),
            Decision::Reject(_) => Err(PyValueError::new_err("continuation was rejected")),
        }
    }
}

#[pymethods]
impl ContinuationPlan {
    #[getter]
    fn failure(&self) -> Option<LifecycleFailure> {
        match &self.decision {
            Decision::Reject(rejection) => Some(failure(rejection.clone())),
            Decision::Proceed(_) => None,
        }
    }

    #[getter]
    fn final_stage_id(&self) -> PyResult<StageId> {
        Ok(self.accepted()?.final_stage)
    }

    #[getter]
    fn yield_stage_id(&self) -> PyResult<Option<StageId>> {
        Ok(self.accepted()?.yield_stage)
    }

    /// ``None`` when the receiver keeps its engine-core request metadata;
    /// otherwise the ``return_stage_payload`` flag for refreshing it.
    #[getter]
    fn stale_metadata(&self) -> PyResult<Option<bool>> {
        Ok(self.accepted()?.stale_metadata)
    }

    fn __repr__(&self) -> String {
        format!("ContinuationPlan({:?})", self.decision)
    }
}

/// Log record and failure for one rejected dispatch.
#[pyclass(frozen, module = "_omni_control")]
pub struct DispatchFailurePlan {
    plan: lifecycle::DispatchFailure,
}

#[pymethods]
impl DispatchFailurePlan {
    /// Python ``logging`` level number, or ``None`` when nothing is logged.
    #[getter]
    fn log_level(&self) -> Option<i32> {
        self.plan
            .log
            .as_ref()
            .map(|(level, _)| level.python_level())
    }

    #[getter]
    fn log_message(&self) -> Option<&str> {
        self.plan.log.as_ref().map(|(_, message)| message.as_str())
    }

    #[getter]
    fn failure(&self) -> LifecycleFailure {
        failure(self.plan.failure.clone())
    }

    fn __repr__(&self) -> String {
        format!("DispatchFailurePlan({:?})", self.plan)
    }
}

/// Lazily yields the ids of requests stranded by a lost replica.
///
/// Iterates ``(request_id, req_state)`` pairs; a pair's binding is read from
/// ``pool.get_bound_replica_id`` only when its request was submitted to the
/// stage, and only when the iterator reaches it.
#[pyclass(frozen, module = "_omni_control")]
pub struct StrandedRequests {
    loss: ReplicaLoss,
    requests: Py<PyIterator>,
    pool: Py<PyAny>,
}

#[pymethods]
impl StrandedRequests {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let pool = self.pool.bind(py);
        for item in self.requests.bind(py).clone() {
            let (request_id, state): (Bound<'py, PyAny>, Bound<'py, PyAny>) = item?.extract()?;
            let submitted = state
                .getattr(intern!(py, "stage_submit_ts"))?
                .contains(self.loss.stage)?;
            let stranded = self.loss.strands(submitted, || {
                pool.call_method1(intern!(py, "get_bound_replica_id"), (&request_id,))?
                    .extract::<Option<ReplicaId>>()
            })?;
            if stranded {
                return Ok(Some(request_id));
            }
        }
        Ok(None)
    }
}

fn dispatch_error(
    kind: &str,
    status_code: Option<i64>,
    error_type: Option<String>,
) -> PyResult<DispatchError> {
    Ok(match kind {
        "native_kv_handoff" => DispatchError::NativeKvHandoff,
        "stage_unavailable" => DispatchError::StageUnavailable,
        "engine_dead" => DispatchError::EngineDead,
        "overflow" => DispatchError::Overflow,
        "client" => match (status_code, error_type) {
            (Some(status), Some(error_type)) => DispatchError::Client { status, error_type },
            _ => {
                return Err(PyValueError::new_err(
                    "client dispatch errors need status_code and error_type",
                ))
            }
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown dispatch error kind {other:?}"
            )))
        }
    })
}

/// Stateless request lifecycle policy; every call reads the orchestrator's
/// current state and returns a plan the caller executes once.
#[pyclass(frozen, module = "_omni_control")]
pub struct LifecyclePolicy;

#[pymethods]
impl LifecyclePolicy {
    #[new]
    fn new() -> Self {
        Self
    }

    /// Admission of an ``add_request`` after any explicit replica reservation.
    /// Returns ``None`` to admit, else the rejection.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        orchestrator, sampling_params_list, *, entry_stage_id, final_stage_id, resumable,
        run_request, async_chunk
    ))]
    fn admit(
        &self,
        orchestrator: &Bound<'_, PyAny>,
        sampling_params_list: &Bound<'_, PyAny>,
        entry_stage_id: StageId,
        final_stage_id: StageId,
        resumable: bool,
        run_request: bool,
        async_chunk: bool,
    ) -> PyResult<Option<AdmissionRejection>> {
        let mut probe = OrchestratorProbe::new(orchestrator, Some(sampling_params_list))?;
        let request = Admission {
            entry: entry_stage_id,
            final_stage: final_stage_id,
            num_stages: len(&probe.pools)?,
            num_params: len(sampling_params_list)?,
            async_chunk,
            resumable,
            run_request,
        };
        Ok(lifecycle::admit(&mut probe, &request)?
            .map(|rejection| AdmissionRejection { rejection }))
    }

    /// Placement of a run request continuing at ``receiver_stage_id``.
    #[pyo3(signature = (orchestrator, *, receiver_stage_id, num_stages, async_chunk))]
    fn plan_continuation(
        &self,
        orchestrator: &Bound<'_, PyAny>,
        receiver_stage_id: StageId,
        num_stages: StageId,
        async_chunk: bool,
    ) -> PyResult<ContinuationPlan> {
        let mut probe = OrchestratorProbe::new(orchestrator, None)?;
        let decision =
            lifecycle::plan_continuation(&mut probe, receiver_stage_id, num_stages, async_chunk)?;
        Ok(ContinuationPlan { decision })
    }

    /// Failure plan for a dispatch that raised. ``error_kind`` is one of
    /// ``native_kv_handoff``, ``stage_unavailable``, ``engine_dead``,
    /// ``client`` (with ``status_code`` and ``error_type``) or ``overflow``.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        error_kind, *, operation, request_id, stage_id, error, bound_replica_id=None,
        pinned_replica_id=None, live_replica_ids=Vec::new(), session_owned=false,
        status_code=None, error_type=None
    ))]
    fn plan_dispatch_failure(
        &self,
        error_kind: &str,
        operation: &str,
        request_id: &str,
        stage_id: StageId,
        error: &str,
        bound_replica_id: Option<ReplicaId>,
        pinned_replica_id: Option<ReplicaId>,
        live_replica_ids: Vec<ReplicaId>,
        session_owned: bool,
        status_code: Option<i64>,
        error_type: Option<String>,
    ) -> PyResult<DispatchFailurePlan> {
        let kind = dispatch_error(error_kind, status_code, error_type)?;
        let facts = DispatchFacts {
            operation,
            request_id,
            stage: stage_id,
            error,
            bound_replica: bound_replica_id,
            pinned_replica: pinned_replica_id,
            live_replicas: &live_replica_ids,
            session_owned,
        };
        Ok(DispatchFailurePlan {
            plan: lifecycle::plan_dispatch_failure(&kind, &facts),
        })
    }

    /// Iterator over the ids in ``requests`` (``(request_id, req_state)``
    /// pairs) stranded when ``replica_id`` of ``stage_id`` was lost.
    #[pyo3(signature = (requests, pool, *, stage_id, replica_id, stage_has_live))]
    fn stranded_requests(
        &self,
        requests: &Bound<'_, PyAny>,
        pool: &Bound<'_, PyAny>,
        stage_id: StageId,
        replica_id: ReplicaId,
        stage_has_live: bool,
    ) -> PyResult<StrandedRequests> {
        Ok(StrandedRequests {
            loss: ReplicaLoss {
                stage: stage_id,
                replica: replica_id,
                stage_has_live,
            },
            requests: requests.try_iter()?.unbind(),
            pool: pool.clone().unbind(),
        })
    }
}

fn len(value: &Bound<'_, PyAny>) -> PyResult<StageId> {
    StageId::try_from(value.len()?).map_err(|err| PyValueError::new_err(err.to_string()))
}
