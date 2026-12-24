// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Python adapter for `omni_orchestrator::outputs`.
//!
//! `OutputDriver.advance(host, result)` feeds `result` to the Rust output loop
//! and performs its effects on `host` until one has to be awaited; that
//! awaitable is returned, and `None` once the loop has ended. Synchronous host
//! calls run inline. The host is never retained; only the stage payload
//! tokens the loop is holding survive between calls.
//!
//! Host contract (see `vllm_omni.engine._native_outputs.NativeOutputPort`):
//! synchronous `_output_event_driven()`, `_output_shutdown()`,
//! `_output_stage_count()`, `_output_replicas(stage)`,
//! `_output_is_diffusion(stage)`, `_output_poll_diffusion(stage, replica)`,
//! `_output_absorb(stage, replica, output)`, `_output_started(output)`,
//! `_output_is_live(stage, replica)`, `_output_engine_dead(error)`,
//! `_output_note_loop(idle)`, `_output_report(stage, replica, error, reader)`,
//! `_record_dispatch_residence(stage, outputs, wait_ms, terminals)`, and the
//! event source primitives `_output_open()` -> monotonic now,
//! `_output_survey()` -> `(stages, readers, pollers)` where each stage is
//! `(stage_type | None, [(replica, client_id | None)])`, each reader
//! `(stage, replica, client_id, done)` and each poller `(stage, done)`, and
//! `_output_reconcile(retire_readers, start_readers, retire_pollers,
//! start_pollers, announce)`; awaitable `_output_sleep(seconds)`,
//! `_output_poll_llm(stage, replica, timeout_s)`,
//! `_output_process_diffusion(stage, output)`,
//! `_output_process_llm(stage, replica, raw)` -> `(outputs, terminals)`,
//! `_output_wait(deadline)` -> `(now, shutdown, reconcile, event)` with event
//! `None` or `(kind, stage, replica, payload, wait_ms)` and kind `llm`,
//! `diffusion` or `error`, `_handle_dead_replica(stage, replica, error)`,
//! `_handle_processed_outputs(stage, replica, outputs)` and
//! `_finish_raw_terminal_requests(stage, replica, terminals)`. Stage reads and
//! processing steps report a recoverable failure by returning the exception.
//! A diffusion output is recorded and routed as `[output]`, with an empty
//! terminal set.

use omni_orchestrator::outputs::{
    Effect, OutputError, OutputLoop, Outputs, ReaderView, Reply, SourceEvent, StageKind, StageView,
    Step, Topology, Wake,
};
use pyo3::exceptions::{PyBaseException, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyList, PySet, PyString, PyTuple};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<OutputDriver>()?;
    Ok(())
}

#[derive(Clone, Copy)]
enum Expect {
    Unit,
    Output,
    Processed,
    Wake,
}

enum Performed<'py> {
    Ready(Reply<Py<PyAny>>),
    Pending(Bound<'py, PyAny>, Expect),
}

/// Native owner of the orchestrator output loop for both turn-based and
/// full-duplex engines, in legacy polling and event-driven modes.
#[pyclass(module = "_omni_control")]
pub struct OutputDriver {
    core: OutputLoop<Py<PyAny>>,
    awaiting: Option<Expect>,
}

#[pymethods]
impl OutputDriver {
    #[new]
    fn new() -> Self {
        Self {
            core: OutputLoop::new(),
            awaiting: None,
        }
    }

    /// Resume with the result of the last awaitable (`None` on the first
    /// call); return the next awaitable, or `None` when the loop has ended.
    fn advance<'py>(
        &mut self,
        host: &Bound<'py, PyAny>,
        result: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let mut reply = match self.awaiting.take() {
            Some(expect) => parse(host, expect, result)?,
            None if result.is_none() => Reply::Start,
            None => return Err(PyTypeError::new_err("the first advance takes None")),
        };
        loop {
            let effect = match self.core.resume(reply).map_err(protocol)? {
                Step::Finished => return Ok(None),
                Step::Raise(error) => return Err(PyErr::from_value(error.bind(host.py()).clone())),
                Step::Effect(effect) => effect,
            };
            match perform(host, effect)? {
                Performed::Ready(next) => reply = next,
                Performed::Pending(awaitable, expect) => {
                    self.awaiting = Some(expect);
                    return Ok(Some(awaitable));
                }
            }
        }
    }

    #[getter]
    fn finished(&self) -> bool {
        self.core.is_over()
    }

    fn __repr__(&self) -> String {
        format!(
            "OutputDriver(mode={:?}, finished={})",
            self.core.mode(),
            self.core.is_over()
        )
    }
}

fn protocol(err: OutputError) -> PyErr {
    PyRuntimeError::new_err(err.to_string())
}

fn perform<'py>(
    host: &Bound<'py, PyAny>,
    effect: Effect<'_, Py<PyAny>>,
) -> PyResult<Performed<'py>> {
    let py = host.py();
    let ready = |reply| Ok(Performed::Ready(reply));
    let pending = |awaitable, expect| Ok(Performed::Pending(awaitable, expect));
    match effect {
        Effect::SelectMode => ready(flag(
            host.call_method0(intern!(py, "_output_event_driven"))?,
        )?),
        Effect::CheckShutdown => ready(flag(host.call_method0(intern!(py, "_output_shutdown"))?)?),
        Effect::CountStages => ready(Reply::Count(
            host.call_method0(intern!(py, "_output_stage_count"))?
                .extract()?,
        )),
        Effect::ListReplicas { stage } => {
            let replicas = host.call_method1(intern!(py, "_output_replicas"), (stage,))?;
            let ids = replicas
                .try_iter()?
                .map(|id| id?.extract())
                .collect::<PyResult<Vec<i64>>>()?;
            ready(Reply::Replicas(ids))
        }
        Effect::IsDiffusion { stage } => ready(flag(
            host.call_method1(intern!(py, "_output_is_diffusion"), (stage,))?,
        )?),
        Effect::PollDiffusion { stage, replica } => {
            let polled =
                host.call_method1(intern!(py, "_output_poll_diffusion"), (stage, replica))?;
            ready(parse(host, Expect::Output, &polled)?)
        }
        Effect::PollLlm {
            stage,
            replica,
            timeout_s,
        } => pending(
            host.call_method1(intern!(py, "_output_poll_llm"), (stage, replica, timeout_s))?,
            Expect::Output,
        ),
        Effect::Absorb {
            stage,
            replica,
            output,
        } => {
            let absorbed =
                host.call_method1(intern!(py, "_output_absorb"), (stage, replica, output))?;
            ready(fault_or(host, absorbed, flag)?)
        }
        Effect::Started { output } => {
            let started = host.call_method1(intern!(py, "_output_started"), (output,))?;
            ready(fault_or(host, started, flag)?)
        }
        Effect::ProcessDiffusion { stage, output } => pending(
            host.call_method1(intern!(py, "_output_process_diffusion"), (stage, output))?,
            Expect::Output,
        ),
        Effect::ProcessLlm {
            stage,
            replica,
            raw,
        } => pending(
            host.call_method1(intern!(py, "_output_process_llm"), (stage, replica, raw))?,
            Expect::Processed,
        ),
        Effect::OpenSource => ready(Reply::Clock(
            host.call_method0(intern!(py, "_output_open"))?.extract()?,
        )),
        Effect::Survey => ready(Reply::Topology(topology(
            &host.call_method0(intern!(py, "_output_survey"))?,
        )?)),
        Effect::Reconcile { plan, announce } => {
            host.call_method1(
                intern!(py, "_output_reconcile"),
                (
                    plan.retire_readers.clone(),
                    plan.start_readers.clone(),
                    plan.retire_pollers.clone(),
                    plan.start_pollers.clone(),
                    announce,
                ),
            )?;
            ready(Reply::Done)
        }
        Effect::Wait { deadline } => pending(
            host.call_method1(intern!(py, "_output_wait"), (deadline,))?,
            Expect::Wake,
        ),
        Effect::IsLive { stage, replica } => ready(flag(
            host.call_method1(intern!(py, "_output_is_live"), (stage, replica))?,
        )?),
        Effect::Recover {
            stage,
            replica,
            error,
        } => pending(
            host.call_method1(intern!(py, "_handle_dead_replica"), (stage, replica, error))?,
            Expect::Unit,
        ),
        Effect::Report {
            stage,
            replica,
            error,
            reader,
        } => {
            host.call_method1(
                intern!(py, "_output_report"),
                (stage, replica, error, reader),
            )?;
            ready(Reply::Done)
        }
        Effect::Record {
            stage,
            outputs,
            wait_ms,
            terminals,
        } => {
            let terminals = request_ids(py, terminals)?;
            host.call_method1(
                intern!(py, "_record_dispatch_residence"),
                (stage, output_list(py, outputs)?, wait_ms, terminals),
            )?;
            ready(Reply::Done)
        }
        Effect::Route {
            stage,
            replica,
            outputs,
        } => pending(
            host.call_method1(
                intern!(py, "_handle_processed_outputs"),
                (stage, replica, output_list(py, outputs)?),
            )?,
            Expect::Unit,
        ),
        Effect::Finish {
            stage,
            replica,
            terminals,
        } => {
            let terminals = request_ids(py, terminals)?;
            pending(
                host.call_method1(
                    intern!(py, "_finish_raw_terminal_requests"),
                    (stage, replica, terminals),
                )?,
                Expect::Unit,
            )
        }
        Effect::NoteLoop { idle } => {
            host.call_method1(intern!(py, "_output_note_loop"), (idle,))?;
            ready(Reply::Done)
        }
        Effect::Sleep { seconds } => pending(
            host.call_method1(intern!(py, "_output_sleep"), (seconds,))?,
            Expect::Unit,
        ),
    }
}

fn output_list<'py>(
    py: Python<'py>,
    outputs: Outputs<'_, Py<PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    match outputs {
        Outputs::Batch(batch) => Ok(batch.bind(py).clone()),
        Outputs::One(output) => Ok(PyList::new(py, [output])?.into_any()),
    }
}

fn request_ids<'py>(py: Python<'py>, ids: Option<&Py<PyAny>>) -> PyResult<Bound<'py, PyAny>> {
    match ids {
        Some(ids) => Ok(ids.bind(py).clone()),
        None => Ok(PySet::empty(py)?.into_any()),
    }
}

fn flag(value: Bound<'_, PyAny>) -> PyResult<Reply<Py<PyAny>>> {
    Ok(Reply::Flag(value.is_truthy()?))
}

fn fault_or<'py>(
    host: &Bound<'py, PyAny>,
    value: Bound<'py, PyAny>,
    ok: impl FnOnce(Bound<'py, PyAny>) -> PyResult<Reply<Py<PyAny>>>,
) -> PyResult<Reply<Py<PyAny>>> {
    if value.is_instance_of::<PyBaseException>() {
        let dead = engine_dead(host, &value)?;
        return Ok(Reply::Fault {
            error: value.unbind(),
            dead,
        });
    }
    ok(value)
}

fn engine_dead(host: &Bound<'_, PyAny>, error: &Bound<'_, PyAny>) -> PyResult<bool> {
    host.call_method1(intern!(host.py(), "_output_engine_dead"), (error,))?
        .is_truthy()
}

fn parse(
    host: &Bound<'_, PyAny>,
    expect: Expect,
    value: &Bound<'_, PyAny>,
) -> PyResult<Reply<Py<PyAny>>> {
    let value = value.clone();
    match expect {
        Expect::Unit => Ok(Reply::Done),
        Expect::Output => fault_or(host, value, |value| {
            Ok(Reply::Output((!value.is_none()).then(|| value.unbind())))
        }),
        Expect::Processed => fault_or(host, value, |value| {
            let (outputs, terminals): (Py<PyAny>, Py<PyAny>) = value.extract()?;
            Ok(Reply::Processed { outputs, terminals })
        }),
        Expect::Wake => wake(host, value),
    }
}

type Surveyed = (
    Vec<(Option<String>, Vec<(i64, Option<u64>)>)>,
    Vec<(usize, i64, u64, bool)>,
    Vec<(usize, bool)>,
);

fn topology(value: &Bound<'_, PyAny>) -> PyResult<Topology> {
    let (stages, readers, pollers): Surveyed = value.extract()?;
    let stages = stages
        .into_iter()
        .map(|(stage_type, replicas)| StageView {
            kind: match stage_type.as_deref() {
                None => StageKind::Pending,
                Some("diffusion") => StageKind::Diffusion,
                Some(_) => StageKind::Llm,
            },
            replicas,
        })
        .collect();
    let readers = readers
        .into_iter()
        .map(|(stage, replica, client, done)| ReaderView {
            stage,
            replica,
            client,
            done,
        })
        .collect();
    Ok(Topology {
        stages,
        readers,
        pollers,
    })
}

fn wake(host: &Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<Reply<Py<PyAny>>> {
    let (now, shutdown, reconcile, item): (f64, bool, bool, Bound<'_, PyAny>) =
        value.extract().map_err(|_| {
            PyTypeError::new_err("output wait must return (now, shutdown, reconcile, event)")
        })?;
    let event = if item.is_none() {
        None
    } else {
        Some(event(host, item)?)
    };
    Ok(Reply::Woke(Wake {
        now,
        shutdown,
        reconcile,
        event,
    }))
}

fn event(host: &Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<SourceEvent<Py<PyAny>>> {
    let item = value
        .cast_into::<PyTuple>()
        .map_err(|_| PyTypeError::new_err("output event must be a tuple"))?;
    let kind = item.get_item(0)?.cast_into::<PyString>()?;
    let (_, stage, replica, payload, wait_ms): (
        Bound<'_, PyAny>,
        usize,
        i64,
        Bound<'_, PyAny>,
        f64,
    ) = item.extract()?;
    let event = match kind.to_str()? {
        "llm" => SourceEvent::Llm {
            stage,
            replica,
            raw: payload.unbind(),
            wait_ms,
        },
        "diffusion" => SourceEvent::Diffusion {
            stage,
            replica,
            output: payload.unbind(),
            wait_ms,
        },
        "error" => {
            let dead = engine_dead(host, &payload)?;
            SourceEvent::Failed {
                stage,
                replica,
                error: payload.unbind(),
                dead,
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown output event kind {other:?}"
            )))
        }
    };
    Ok(event)
}
