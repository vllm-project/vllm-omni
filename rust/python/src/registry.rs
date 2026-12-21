// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::sync::{Mutex, MutexGuard, PoisonError};

use omni_orchestrator::registry::{Owner, Registry};

use crate::progress::{self, ProgressTuple, Shared};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyKeyError, PyTypeError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyString, PyTuple};
use pyo3::{PyTraverseError, PyVisit};

/// Insertion-ordered `request_id -> request state` mapping owned by Rust.
///
/// Replaces the orchestrator's `request_states` dict. Each registration of a
/// different state object starts a new generation that is never reissued, so
/// `retire(request_id, generation)` from a stale callback cannot remove a
/// later request under the same id. Duplex ownership (`session_id`,
/// `fence.epoch`, `is_control_plane`) is read from the state when stored and
/// again by `refresh` after the caller updates the fence. Storing a marked
/// `OrchestratorRequestState` moves its stage progress into the entry (see
/// `progress`). Iteration and views are snapshots, so callers may mutate the
/// registry while iterating.
#[pyclass(frozen, mapping, module = "_omni_control", name = "RequestRegistry")]
pub struct RequestRegistry {
    inner: Mutex<Registry<Slot>>,
}

struct Slot {
    state: Py<PyAny>,
    progress: Option<Shared>,
}

type OwnerTuple = (Option<String>, Option<i64>, bool);

fn key(key: &Bound<'_, PyAny>) -> Option<PyBackedStr> {
    key.extract().ok()
}

fn attr<'py>(
    obj: &Bound<'py, PyAny>,
    name: &Bound<'py, PyString>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(obj.getattr_opt(name)?.filter(|value| !value.is_none()))
}

/// Ownership of a state object; attributes of other types (mocks) count as absent.
fn owner_of(state: &Bound<'_, PyAny>) -> PyResult<Owner> {
    let py = state.py();
    let session_id = attr(state, intern!(py, "session_id"))?
        .filter(|value| value.is_instance_of::<PyString>())
        .map(|value| value.extract())
        .transpose()?;
    let epoch = match attr(state, intern!(py, "fence"))? {
        Some(fence) => attr(&fence, intern!(py, "epoch"))?
            .filter(|value| value.is_instance_of::<PyInt>() && !value.is_instance_of::<PyBool>())
            .map(|value| value.extract())
            .transpose()?,
        None => None,
    };
    let control_plane = attr(state, intern!(py, "is_control_plane"))?.is_some_and(|value| {
        value.is_instance_of::<PyBool>() && value.is_truthy().unwrap_or(false)
    });
    Ok(Owner {
        session_id,
        epoch,
        // Python checks the complete, opaque fence in SubmissionIdentity.
        turn_id: None,
        control_plane,
    })
}

impl RequestRegistry {
    fn lock(&self) -> MutexGuard<'_, Registry<Slot>> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lookup(&self, py: Python<'_>, request_id: &Bound<'_, PyAny>) -> Option<Py<PyAny>> {
        let request_id = key(request_id)?;
        self.lock()
            .get(&request_id)
            .map(|entry| entry.payload.state.clone_ref(py))
    }

    fn entries(&self, py: Python<'_>) -> Vec<(String, Py<PyAny>)> {
        self.lock()
            .iter()
            .map(|(id, entry)| (id.to_owned(), entry.payload.state.clone_ref(py)))
            .collect()
    }

    fn remove(&self, request_id: &Bound<'_, PyAny>) -> Option<Py<PyAny>> {
        let request_id = key(request_id)?;
        let entry = self.lock().remove(&request_id)?;
        Some(entry.payload.state)
    }
}

#[pymethods]
impl RequestRegistry {
    #[new]
    fn new() -> Self {
        Self {
            inner: Mutex::new(Registry::new()),
        }
    }

    fn __len__(&self) -> usize {
        self.lock().len()
    }

    fn __contains__(&self, request_id: &Bound<'_, PyAny>) -> bool {
        key(request_id).is_some_and(|id| self.lock().get(&id).is_some())
    }

    fn __getitem__(&self, py: Python<'_>, request_id: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.lookup(py, request_id)
            .ok_or_else(|| PyKeyError::new_err(request_id.clone().unbind()))
    }

    /// Re-storing the registered object keeps its generation and refreshes
    /// ownership and progress.
    fn __setitem__(&self, request_id: &Bound<'_, PyAny>, state: &Bound<'_, PyAny>) -> PyResult<()> {
        let request_id =
            key(request_id).ok_or_else(|| PyTypeError::new_err("request ids must be str"))?;
        let owner = owner_of(state)?;
        let registered = |inner: &Registry<Slot>| {
            inner
                .get(&request_id)
                .filter(|entry| entry.payload.state.as_ptr() == state.as_ptr())
                .map(|entry| entry.payload.progress.clone())
        };
        let current = registered(&self.lock());
        let progress = progress::install(state, current.clone().flatten())?;
        let replaced = {
            let mut inner = self.lock();
            if current.is_some() && registered(&inner).is_some() {
                inner.rebind(&request_id, owner);
                None
            } else {
                let slot = Slot {
                    state: state.clone().unbind(),
                    progress,
                };
                inner.insert(&request_id, slot, owner).1
            }
        };
        drop(replaced);
        Ok(())
    }

    fn __delitem__(&self, request_id: &Bound<'_, PyAny>) -> PyResult<()> {
        self.remove(request_id)
            .map(drop)
            .ok_or_else(|| PyKeyError::new_err(request_id.clone().unbind()))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.keys(py)?.try_iter()?.into_any())
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let other = match other.cast::<RequestRegistry>() {
            Ok(registry) => registry.get().snapshot(py)?.into_any(),
            Err(_) if other.is_instance_of::<PyDict>() => other.clone(),
            Err(_) => return Ok(py.NotImplemented()),
        };
        let equal = self.snapshot(py)?.eq(other)?;
        Ok(match op {
            CompareOp::Eq => PyBool::new(py, equal).to_owned().into_any().unbind(),
            CompareOp::Ne => PyBool::new(py, !equal).to_owned().into_any().unbind(),
            _ => py.NotImplemented(),
        })
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!("RequestRegistry({})", self.snapshot(py)?.repr()?))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Ok(inner) = self.inner.try_lock() {
            for (_, entry) in inner.iter() {
                visit.call(&entry.payload.state)?;
            }
        }
        Ok(())
    }

    fn __clear__(&self) {
        let drained = self.lock().drain();
        drop(drained);
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let ids: Vec<String> = self.lock().iter().map(|(id, _)| id.to_owned()).collect();
        PyList::new(py, ids)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.entries(py).into_iter().map(|(_, state)| state))
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.entries(py))
    }

    /// Ordered `dict` copy of the registry.
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snapshot = PyDict::new(py);
        for (request_id, state) in self.entries(py) {
            snapshot.set_item(request_id, state)?;
        }
        Ok(snapshot)
    }

    #[pyo3(signature = (request_id, default=None))]
    fn get(
        &self,
        py: Python<'_>,
        request_id: &Bound<'_, PyAny>,
        default: Option<Py<PyAny>>,
    ) -> Option<Py<PyAny>> {
        self.lookup(py, request_id).or(default)
    }

    #[pyo3(signature = (request_id, *default))]
    fn pop(
        &self,
        request_id: &Bound<'_, PyAny>,
        default: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        if default.len() > 1 {
            return Err(PyTypeError::new_err("pop expected at most 2 arguments"));
        }
        match self.remove(request_id) {
            Some(state) => Ok(state),
            None if default.len() == 1 => Ok(default.get_item(0)?.unbind()),
            None => Err(PyKeyError::new_err(request_id.clone().unbind())),
        }
    }

    fn clear(&self) {
        self.__clear__();
    }

    /// Generation of the live registration, or `None` when not registered.
    fn sequence(&self) -> u64 {
        self.lock().sequence()
    }

    fn superseded(&self, request_id: &Bound<'_, PyAny>, read_at: u64) -> bool {
        key(request_id).is_some_and(|id| self.lock().superseded(&id, read_at))
    }

    fn generation(&self, request_id: &str) -> Option<u64> {
        self.lock().generation(request_id)
    }

    fn is_current(&self, request_id: &str, generation: Option<u64>) -> bool {
        generation.is_some_and(|generation| self.lock().is_current(request_id, generation))
    }

    /// Removes and returns the state only while `generation` is its live registration.
    fn retire(&self, request_id: &str, generation: Option<u64>) -> Option<Py<PyAny>> {
        let entry = self.lock().retire(request_id, generation?)?;
        Some(entry.payload.state)
    }

    /// Registered stage progress as ``(final_output_stage_ids,
    /// finished_final_output_stage_ids, finished_stage_ids, submitted_stage_ids)``;
    /// ``None`` when the request is not registered or its state is unmarked.
    fn progress(&self, request_id: &str) -> Option<ProgressTuple> {
        let progress = self.lock().get(request_id)?.payload.progress.clone()?;
        Some(progress::snapshot(&progress))
    }

    /// Re-reads ownership after the caller mutated the state's fence; returns the generation.
    fn refresh(&self, py: Python<'_>, request_id: &str) -> PyResult<Option<u64>> {
        let Some((generation, state)) = self
            .lock()
            .get(request_id)
            .map(|entry| (entry.generation, entry.payload.state.clone_ref(py)))
        else {
            return Ok(None);
        };
        let owner = owner_of(state.bind(py))?;
        let mut inner = self.lock();
        Ok(if inner.is_current(request_id, generation) {
            inner.rebind(request_id, owner)
        } else {
            None
        })
    }

    /// `(session_id, epoch, is_control_plane)` held for a live request.
    fn owner(&self, request_id: &str) -> Option<OwnerTuple> {
        self.lock().get(request_id).map(|entry| {
            let owner = entry.owner.clone();
            (owner.session_id, owner.epoch, owner.control_plane)
        })
    }

    /// Control-plane sidecar request ids owned by `session_id`.
    fn session_sidecars(&self, session_id: &str) -> Vec<String> {
        self.lock()
            .session_sidecars(session_id)
            .into_iter()
            .map(str::to_owned)
            .collect()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RequestRegistry>()
}
