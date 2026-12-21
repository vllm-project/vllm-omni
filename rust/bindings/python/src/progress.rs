// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Rust-owned stage progress attached to registered request states.
//!
//! Registering an `OrchestratorRequestState` whose class sets
//! `_native_progress_enabled = True` moves its `final_output_stage_ids`,
//! `finished_final_output_stage_ids`, `finished_stage_ids` and
//! `stage_submit_ts` into one `omni_orchestrator::progress::StageProgress`
//! and replaces those attributes with views over it. The views keep the
//! set/dict operations the orchestrator and plugins use, so the Rust state is
//! the only copy. Views outlive deregistration with their state; other
//! objects are never changed.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use indexmap::IndexMap;
use omni_orchestrator::graph::StageId;
use omni_orchestrator::progress::{StageProgress, StageSet};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyKeyError, PyTypeError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyList, PySet, PyTuple};

pub(crate) type Shared = Arc<Mutex<StageProgress>>;

const SETS: [(&str, StageSet); 3] = [
    ("final_output_stage_ids", StageSet::FinalOutput),
    (
        "finished_final_output_stage_ids",
        StageSet::FinishedFinalOutput,
    ),
    ("finished_stage_ids", StageSet::Finished),
];
const SUBMIT_TS: &str = "stage_submit_ts";

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StageIdSet>()?;
    m.add_class::<StageSubmitTimes>()?;
    Ok(())
}

fn lock(progress: &Shared) -> MutexGuard<'_, StageProgress> {
    progress.lock().unwrap_or_else(PoisonError::into_inner)
}

fn stage(value: &Bound<'_, PyAny>) -> Option<StageId> {
    value.extract().ok()
}

/// Stage ids held by `value`: read from Rust for a view, iterated otherwise.
pub(crate) fn stage_ids(value: &Bound<'_, PyAny>) -> PyResult<BTreeSet<StageId>> {
    if let Ok(view) = value.cast::<StageIdSet>() {
        return Ok(view.get().ids());
    }
    if let Ok(view) = value.cast::<StageSubmitTimes>() {
        return Ok(lock(&view.get().progress)
            .submitted()
            .keys()
            .copied()
            .collect());
    }
    if value.is_none() {
        return Ok(BTreeSet::new());
    }
    value.try_iter()?.map(|item| item?.extract()).collect()
}

fn submit_times(value: &Bound<'_, PyAny>) -> PyResult<IndexMap<StageId, f64>> {
    if let Ok(view) = value.cast::<StageSubmitTimes>() {
        return Ok(lock(&view.get().progress).submitted().clone());
    }
    let mut times = IndexMap::new();
    for item in value.cast::<PyDict>()?.iter() {
        times.insert(item.0.extract()?, item.1.extract()?);
    }
    Ok(times)
}

fn shared_of(value: &Bound<'_, PyAny>) -> Option<Shared> {
    if let Ok(view) = value.cast::<StageIdSet>() {
        return Some(view.get().progress.clone());
    }
    value
        .cast::<StageSubmitTimes>()
        .ok()
        .map(|view| view.get().progress.clone())
}

/// Moves a marked state's progress into Rust and returns it; `None` leaves the
/// object untouched. The progress is `current` when given, else the one the
/// state already views, else new. Fields viewing it are kept; any other field
/// value is adopted as the new content of its slot.
pub(crate) fn install(
    state: &Bound<'_, PyAny>,
    current: Option<Shared>,
) -> PyResult<Option<Shared>> {
    let py = state.py();
    let enabled = state
        .get_type()
        .getattr_opt(intern!(py, "_native_progress_enabled"))?
        .is_some_and(|flag| flag.is(PyBool::new(py, true)));
    if !enabled {
        return Ok(None);
    }
    let values = SETS
        .iter()
        .map(|(name, _)| *name)
        .chain([SUBMIT_TS])
        .map(|name| state.getattr(name))
        .collect::<PyResult<Vec<_>>>()?;
    let progress = current
        .or_else(|| {
            let candidate = shared_of(values.first()?)?;
            values
                .iter()
                .all(|value| shared_of(value).is_some_and(|other| Arc::ptr_eq(&other, &candidate)))
                .then_some(candidate)
        })
        .unwrap_or_default();
    let owned = |value: &Bound<'_, PyAny>| {
        shared_of(value).is_some_and(|other| Arc::ptr_eq(&other, &progress))
    };
    let mut adopted = Vec::new();
    for ((name, kind), value) in SETS.into_iter().zip(&values) {
        let viewed = value
            .cast::<StageIdSet>()
            .is_ok_and(|view| view.get().kind == kind && owned(value));
        if !viewed {
            adopted.push((name, kind, stage_ids(value)?));
        }
    }
    let value = &values[SETS.len()];
    let times = match value.is_instance_of::<StageSubmitTimes>() && owned(value) {
        true => None,
        false => Some(submit_times(value)?),
    };
    for (name, kind, ids) in adopted {
        *lock(&progress).set_mut(kind) = ids;
        let view = StageIdSet {
            progress: progress.clone(),
            kind,
        };
        state.setattr(name, Bound::new(py, view)?)?;
    }
    if let Some(times) = times {
        lock(&progress).replace_submitted(times);
        let view = StageSubmitTimes {
            progress: progress.clone(),
        };
        state.setattr(SUBMIT_TS, Bound::new(py, view)?)?;
    }
    Ok(Some(progress))
}

/// Sorted snapshot of the three stage sets and the submitted stages in submission order.
pub(crate) type ProgressTuple = (Vec<StageId>, Vec<StageId>, Vec<StageId>, Vec<StageId>);

pub(crate) fn snapshot(progress: &Shared) -> ProgressTuple {
    let progress = lock(progress);
    let set = |kind| progress.set(kind).iter().copied().collect();
    (
        set(StageSet::FinalOutput),
        set(StageSet::FinishedFinalOutput),
        set(StageSet::Finished),
        progress.submitted().keys().copied().collect(),
    )
}

/// Set view of one stage set of a registered request's progress.
#[pyclass(frozen, module = "_omni_control", name = "StageIdSet")]
pub struct StageIdSet {
    progress: Shared,
    kind: StageSet,
}

impl StageIdSet {
    fn ids(&self) -> BTreeSet<StageId> {
        lock(&self.progress).set(self.kind).clone()
    }

    fn with<R>(&self, f: impl FnOnce(&mut BTreeSet<StageId>) -> R) -> R {
        f(lock(&self.progress).set_mut(self.kind))
    }

    fn as_set<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        match value.cast::<StageIdSet>() {
            Ok(view) => view.get().copy(value.py()).map(Bound::into_any),
            Err(_) => Ok(value.clone()),
        }
    }
}

#[pymethods]
impl StageIdSet {
    fn __len__(&self) -> usize {
        self.with(|set| set.len())
    }

    fn __contains__(&self, value: &Bound<'_, PyAny>) -> bool {
        stage(value).is_some_and(|id| self.with(|set| set.contains(&id)))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyList::new(py, self.ids())?.try_iter()?.into_any())
    }

    fn __richcmp__<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        op: CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.copy(other.py())?
            .rich_compare(Self::as_set(other)?, op)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.copy(py)?.repr()?.to_string())
    }

    pub(crate) fn add(&self, stage_id: StageId) {
        self.with(|set| set.insert(stage_id));
    }

    fn discard(&self, value: &Bound<'_, PyAny>) {
        if let Some(id) = stage(value) {
            self.with(|set| set.remove(&id));
        }
    }

    fn remove(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let removed = stage(value).is_some_and(|id| self.with(|set| set.remove(&id)));
        removed
            .then_some(())
            .ok_or_else(|| PyKeyError::new_err(value.clone().unbind()))
    }

    fn clear(&self) {
        self.with(BTreeSet::clear);
    }

    /// Plain ``set`` copy.
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        PySet::new(py, self.ids())
    }

    fn issubset(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(view) = other.cast::<StageIdSet>() {
            let mine = self.ids();
            return Ok(view.get().with(|set| mine.is_subset(set)));
        }
        self.copy(other.py())?
            .call_method1(intern!(other.py(), "issubset"), (other,))?
            .extract()
    }

    fn issuperset(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(view) = other.cast::<StageIdSet>() {
            let mine = self.ids();
            return Ok(view.get().with(|set| mine.is_superset(set)));
        }
        self.copy(other.py())?
            .call_method1(intern!(other.py(), "issuperset"), (other,))?
            .extract()
    }
}

/// ``stage_id -> submit wall time`` view of a registered request's progress.
#[pyclass(frozen, mapping, module = "_omni_control", name = "StageSubmitTimes")]
pub struct StageSubmitTimes {
    progress: Shared,
}

impl StageSubmitTimes {
    fn lock(&self) -> MutexGuard<'_, StageProgress> {
        lock(&self.progress)
    }

    fn lookup(&self, value: &Bound<'_, PyAny>) -> Option<f64> {
        let id = stage(value)?;
        self.lock().submitted().get(&id).copied()
    }

    fn entries(&self) -> Vec<(StageId, f64)> {
        self.lock()
            .submitted()
            .iter()
            .map(|(id, ts)| (*id, *ts))
            .collect()
    }
}

#[pymethods]
impl StageSubmitTimes {
    fn __len__(&self) -> usize {
        self.lock().submitted().len()
    }

    fn __contains__(&self, value: &Bound<'_, PyAny>) -> bool {
        self.lookup(value).is_some()
    }

    fn __getitem__(&self, value: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.lookup(value)
            .ok_or_else(|| PyKeyError::new_err(value.clone().unbind()))
    }

    fn __setitem__(&self, stage_id: &Bound<'_, PyAny>, submit_ts: f64) -> PyResult<()> {
        let id = stage(stage_id).ok_or_else(|| PyTypeError::new_err("stage ids must be int"))?;
        self.lock().submit(id, submit_ts);
        Ok(())
    }

    fn __delitem__(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.pop(value, &PyTuple::empty(value.py())).map(drop)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.keys(py)?.try_iter()?.into_any())
    }

    fn __richcmp__<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        op: CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = other.py();
        let other = match other.cast::<StageSubmitTimes>() {
            Ok(view) => view.get().copy(py)?.into_any(),
            Err(_) => other.clone(),
        };
        self.copy(py)?.rich_compare(other, op)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.copy(py)?.repr()?.to_string())
    }

    #[pyo3(signature = (stage_id, default=None))]
    fn get(
        &self,
        py: Python<'_>,
        stage_id: &Bound<'_, PyAny>,
        default: Option<Py<PyAny>>,
    ) -> Py<PyAny> {
        match self.lookup(stage_id) {
            Some(ts) => PyFloat::new(py, ts).into_any().unbind(),
            None => default.unwrap_or_else(|| py.None()),
        }
    }

    #[pyo3(signature = (stage_id, *default))]
    fn pop(
        &self,
        stage_id: &Bound<'_, PyAny>,
        default: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        let py = stage_id.py();
        if default.len() > 1 {
            return Err(PyTypeError::new_err("pop expected at most 2 arguments"));
        }
        match stage(stage_id).and_then(|id| self.lock().withdraw(id)) {
            Some(ts) => Ok(PyFloat::new(py, ts).into_any().unbind()),
            None if default.len() == 1 => Ok(default.get_item(0)?.unbind()),
            None => Err(PyKeyError::new_err(stage_id.clone().unbind())),
        }
    }

    fn clear(&self) {
        self.lock().clear_submitted();
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.entries().into_iter().map(|(id, _)| id))
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.entries().into_iter().map(|(_, ts)| ts))
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.entries())
    }

    /// Plain ``dict`` copy in submission order.
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let copy = PyDict::new(py);
        for (id, ts) in self.entries() {
            copy.set_item(id, ts)?;
        }
        Ok(copy)
    }
}
