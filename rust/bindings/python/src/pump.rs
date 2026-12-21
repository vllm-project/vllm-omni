// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::mem;
use std::sync::{Mutex, MutexGuard, PoisonError};

use pyo3::exceptions::{
    PyBaseException, PyGeneratorExit, PyRuntimeError, PyStopIteration, PyTypeError, PyValueError,
};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyIterator, PySendResult, PyTuple, PyType};
use pyo3::{PyTraverseError, PyVisit};

const CO_ITERABLE_COROUTINE: u32 = 0x100;

/// Awaitable returned by `drive(driver, host)`.
///
/// Awaiting it runs `next = driver.advance(host, result)` on the awaiting
/// task, starting with `result = None`, and delegates to each returned
/// awaitable exactly like `result = await next` until `advance` returns
/// `None`; the await then evaluates to `None`. Awaitables that complete
/// without suspending are chained without yielding to the event loop.
///
/// Exceptions and cancellations thrown in by the task are forwarded to the
/// pending awaitable. When they escape it, the drive ends and they propagate
/// without another `advance` call; when the awaitable handles them and
/// returns a value, that value is the next `result`, as with `await`. A
/// `StopIteration` escaping `advance` becomes `RuntimeError`.
///
/// The drive holds the bound `advance`, `host` and pending awaitable only
/// while it is unfinished. It can be awaited once; reentrant `send`, `throw`
/// or `close` calls raise `ValueError`.
#[pyclass(frozen, module = "_omni_control", name = "Drive")]
pub struct Drive {
    state: Mutex<State>,
}

struct Frame {
    advance: Py<PyAny>,
    host: Py<PyAny>,
}

enum State {
    Pending { frame: Frame, awaited: bool },
    Suspended { frame: Frame, child: Py<PyIterator> },
    Running,
    Done,
}

enum Resume<'py> {
    Send(Bound<'py, PyAny>),
    Throw(PyErr),
}

fn executing() -> PyErr {
    PyValueError::new_err("drive already executing")
}

fn reused() -> PyErr {
    PyRuntimeError::new_err("cannot reuse already awaited drive")
}

fn close_child(child: &Bound<'_, PyIterator>) -> PyResult<()> {
    if let Some(close) = child.getattr_opt(intern!(child.py(), "close"))? {
        close.call0()?;
    }
    Ok(())
}

fn throw_to<'py>(child: &Bound<'py, PyIterator>, err: PyErr) -> PyResult<PySendResult<'py>> {
    let py = child.py();
    if err.is_instance_of::<PyGeneratorExit>(py) {
        close_child(child)?;
        return Err(err);
    }
    let Some(throw) = child.getattr_opt(intern!(py, "throw"))? else {
        return Err(err);
    };
    match throw.call1((err.into_value(py),)) {
        Ok(value) => Ok(PySendResult::Next(value)),
        Err(err) if err.is_instance_of::<PyStopIteration>(py) => Ok(PySendResult::Return(
            err.value(py).getattr(intern!(py, "value"))?,
        )),
        Err(err) => Err(err),
    }
}

/// Iterator that `await awaitable` would delegate to.
fn await_iter(awaitable: Bound<'_, PyAny>) -> PyResult<Bound<'_, PyIterator>> {
    static GENERATOR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    let py = awaitable.py();
    let ty = awaitable.get_type();
    if ty.is(GENERATOR.import(py, "types", "GeneratorType")?) {
        let flags: u32 = awaitable
            .getattr(intern!(py, "gi_code"))?
            .getattr(intern!(py, "co_flags"))?
            .extract()?;
        if flags & CO_ITERABLE_COROUTINE != 0 {
            return Ok(awaitable.cast_into()?);
        }
    }
    let Some(method) = ty
        .getattr_opt(intern!(py, "__await__"))?
        .filter(|method| !method.is_none())
    else {
        return Err(PyTypeError::new_err(format!(
            "object {} can't be used in 'await' expression",
            ty.name()?
        )));
    };
    match method.call1((&awaitable,))?.cast_into::<PyIterator>() {
        Ok(iter) => Ok(iter),
        Err(err) => Err(PyTypeError::new_err(format!(
            "__await__() returned non-iterator of type '{}'",
            err.into_inner().get_type().name()?
        ))),
    }
}

/// Exception for `generator.throw(typ, val, tb)` arguments.
fn thrown<'py>(
    typ: Bound<'py, PyAny>,
    val: Option<Bound<'py, PyAny>>,
    tb: Option<Bound<'py, PyAny>>,
) -> PyResult<PyErr> {
    let py = typ.py();
    let exc = if typ.is_instance_of::<PyBaseException>() {
        if val.is_some() {
            return Err(PyTypeError::new_err(
                "instance exception may not have a separate value",
            ));
        }
        typ
    } else if typ
        .cast::<PyType>()
        .is_ok_and(|ty| ty.is_subclass_of::<PyBaseException>().unwrap_or(false))
    {
        match val {
            Some(val) if val.is_instance(&typ)? => val,
            Some(val) => match val.cast::<PyTuple>() {
                Ok(args) => typ.call1(args)?,
                Err(_) => typ.call1((val,))?,
            },
            None => typ.call0()?,
        }
    } else {
        return Err(PyTypeError::new_err(format!(
            "exceptions must be classes or instances deriving from BaseException, not {}",
            typ.get_type().name()?
        )));
    };
    if let Some(tb) = tb {
        exc.setattr(intern!(py, "__traceback__"), tb)?;
    }
    Ok(PyErr::from_value(exc))
}

impl Frame {
    /// Advances until an awaitable suspends (`Some((child, yielded))`) or the driver finishes.
    fn run<'py>(
        &self,
        mut result: Bound<'py, PyAny>,
    ) -> PyResult<Option<(Bound<'py, PyIterator>, Bound<'py, PyAny>)>> {
        let py = result.py();
        loop {
            let next = self.advance.bind(py).call1((self.host.bind(py), result))?;
            if next.is_none() {
                return Ok(None);
            }
            let child = await_iter(next)?;
            match child.send(&py.None().into_bound(py))? {
                PySendResult::Next(value) => return Ok(Some((child, value))),
                PySendResult::Return(value) => result = value,
            }
        }
    }
}

impl Drive {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn take(&self) -> State {
        mem::replace(&mut *self.lock(), State::Running)
    }

    fn put(&self, state: State) {
        *self.lock() = state;
    }

    fn step(&self, py: Python<'_>, input: Resume<'_>) -> PyResult<Option<Py<PyAny>>> {
        let (frame, outcome) = match self.take() {
            State::Running => return Err(executing()),
            State::Done => {
                self.put(State::Done);
                return Err(match input {
                    Resume::Send(_) => reused(),
                    Resume::Throw(err) => err,
                });
            }
            State::Pending { frame, awaited } => match input {
                Resume::Send(value) if !value.is_none() => {
                    self.put(State::Pending { frame, awaited });
                    return Err(PyTypeError::new_err(
                        "can't send non-None value to a just-started drive",
                    ));
                }
                Resume::Send(value) => (frame, Ok(value)),
                Resume::Throw(err) => (frame, Err(err)),
            },
            State::Suspended { frame, child } => {
                let child = child.into_bound(py);
                let step = match input {
                    Resume::Send(value) => child.send(&value),
                    Resume::Throw(err) => throw_to(&child, err),
                };
                match step {
                    Ok(PySendResult::Next(value)) => {
                        self.put(State::Suspended {
                            frame,
                            child: child.unbind(),
                        });
                        return Ok(Some(value.unbind()));
                    }
                    Ok(PySendResult::Return(value)) => (frame, Ok(value)),
                    Err(err) => (frame, Err(err)),
                }
            }
        };
        match outcome.and_then(|result| frame.run(result)) {
            Ok(Some((child, value))) => {
                self.put(State::Suspended {
                    frame,
                    child: child.unbind(),
                });
                Ok(Some(value.unbind()))
            }
            Ok(None) => {
                self.put(State::Done);
                Ok(None)
            }
            Err(err) => {
                self.put(State::Done);
                Err(err)
            }
        }
    }

    fn resume(&self, py: Python<'_>, input: Resume<'_>) -> PyResult<Py<PyAny>> {
        match self.step(py, input) {
            Ok(Some(value)) => Ok(value),
            Ok(None) => Err(PyStopIteration::new_err(())),
            Err(err) if err.is_instance_of::<PyStopIteration>(py) => {
                let wrapped = PyRuntimeError::new_err("drive raised StopIteration");
                wrapped.set_cause(py, Some(err));
                Err(wrapped)
            }
            Err(err) => Err(err),
        }
    }
}

#[pymethods]
impl Drive {
    fn __await__(slf: Bound<'_, Self>) -> PyResult<Bound<'_, Self>> {
        match &mut *slf.get().lock() {
            State::Pending { awaited, .. } if !*awaited => *awaited = true,
            State::Running => return Err(executing()),
            _ => return Err(reused()),
        }
        Ok(slf)
    }

    fn __iter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.resume(py, Resume::Send(py.None().into_bound(py)))
    }

    fn send(&self, py: Python<'_>, value: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.resume(py, Resume::Send(value))
    }

    #[pyo3(signature = (typ, val=None, tb=None))]
    fn throw(
        &self,
        py: Python<'_>,
        typ: Bound<'_, PyAny>,
        val: Option<Bound<'_, PyAny>>,
        tb: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let err = thrown(typ, val, tb)?;
        self.resume(py, Resume::Throw(err))
    }

    /// Ends the drive and closes the pending awaitable; `advance` is not called again.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        match self.take() {
            State::Running => Err(executing()),
            State::Suspended { frame, child } => {
                self.put(State::Done);
                drop(frame);
                close_child(child.bind(py))
            }
            state => {
                self.put(State::Done);
                drop(state);
                Ok(())
            }
        }
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Ok(state) = self.state.try_lock() {
            let (frame, child) = match &*state {
                State::Pending { frame, .. } => (frame, None),
                State::Suspended { frame, child } => (frame, Some(child)),
                State::Running | State::Done => return Ok(()),
            };
            visit.call(&frame.advance)?;
            visit.call(&frame.host)?;
            if let Some(child) = child {
                visit.call(child)?;
            }
        }
        Ok(())
    }

    fn __clear__(&self) {
        let state = match &mut *self.lock() {
            State::Running => return,
            state => mem::replace(state, State::Done),
        };
        drop(state);
    }
}

/// Returns a `Drive` running `driver.advance(host, result)` on the awaiting task.
#[pyfunction]
fn drive(driver: &Bound<'_, PyAny>, host: Bound<'_, PyAny>) -> PyResult<Drive> {
    let advance = driver.getattr(intern!(driver.py(), "advance"))?;
    if !advance.is_callable() {
        return Err(PyTypeError::new_err("driver.advance must be callable"));
    }
    Ok(Drive {
        state: Mutex::new(State::Pending {
            frame: Frame {
                advance: advance.unbind(),
                host: host.unbind(),
            },
            awaited: false,
        }),
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Drive>()?;
    m.add_function(wrap_pyfunction!(drive, m)?)?;
    Ok(())
}
