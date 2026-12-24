// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Python adapter for `omni_orchestrator::requests`.
//!
//! `RequestDriver.advance(host, result)` resumes the native request loop on
//! the orchestrator `host` and returns the next awaitable, or `None` once the
//! loop has finished. The caller awaits each awaitable on its own event loop
//! and passes its value to the next call. The driver keeps only the current
//! message between calls; the host is borrowed for one call at a time.
//!
//! Message classes come from `host._native_request_classes`, in the order
//! `NextStageInputMessage`, `AddCompanionRequestMessage`,
//! `RegisterRemoteReplicaMessage`, `UnregisterRemoteReplicaMessage`,
//! `ShutdownRequestMessage`. The loop runs in duplex mode when
//! `host._native_duplex` is set.
//!
//! While `host._native_abort_latches` holds request IDs, the driver keeps the
//! messages the core sets aside and awaits
//! `host._native_receive_released(request_ids)` instead of the queue's `get`;
//! shutdown passes the dropped messages to `host._native_discard_deferred`.
//! A message's request IDs are its `request_id`, `request_ids`,
//! `companion_id` and `parent_id` string fields.

use omni_orchestrator::requests::{
    Effect, LogRecord, MessageClass, MessageType, Mode, Outcome, RequestError, RequestLoop,
    RequestPort, Step,
};
use std::collections::HashMap;

use pyo3::exceptions::{PyAttributeError, PyRuntimeError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

const LOGGER: &str = "vllm_omni.engine.orchestrator";
const CLASSES: [MessageClass; 5] = [
    MessageClass::NextStageInput,
    MessageClass::AddCompanion,
    MessageClass::RegisterReplica,
    MessageClass::UnregisterReplica,
    MessageClass::Shutdown,
];

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RequestDriver>()?;
    Ok(())
}

struct HostPort<'a, 'py> {
    host: &'a Bound<'py, PyAny>,
    message: Option<Bound<'py, PyAny>>,
    class: Option<MessageClass>,
    kind: Option<Bound<'py, PyAny>>,
    deferred: &'a mut HashMap<u64, Py<PyAny>>,
}

impl<'py> HostPort<'_, 'py> {
    fn py(&self) -> Python<'py> {
        self.host.py()
    }

    fn message(&self) -> PyResult<&Bound<'py, PyAny>> {
        self.message
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("RequestDriver has no current message"))
    }

    fn replace(&mut self, message: Option<Bound<'py, PyAny>>) -> Option<Bound<'py, PyAny>> {
        self.class = None;
        self.kind = None;
        std::mem::replace(&mut self.message, message)
    }

    fn latches(&self) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = self.py();
        optional_attr(self.host, intern!(py, "_native_abort_latches"))
    }

    fn attr(&self, name: &Bound<'py, PyString>) -> PyResult<Bound<'py, PyAny>> {
        self.host.getattr(name)
    }

    fn logger(&self) -> PyResult<Bound<'py, PyAny>> {
        let py = self.py();
        py.import(intern!(py, "logging"))?
            .call_method1(intern!(py, "getLogger"), (LOGGER,))
    }
}

impl RequestPort for HostPort<'_, '_> {
    type Error = PyErr;

    fn message_class(&mut self) -> PyResult<MessageClass> {
        if let Some(class) = self.class {
            return Ok(class);
        }
        let py = self.py();
        let classes = self.attr(intern!(py, "_native_request_classes"))?;
        let classes = classes.cast::<PyTuple>()?;
        if classes.len() != CLASSES.len() {
            return Err(PyRuntimeError::new_err(
                "_native_request_classes must list five message classes",
            ));
        }
        let message = self.message()?;
        let mut class = MessageClass::Other;
        for (candidate, kind) in classes.iter().zip(CLASSES) {
            if message.is_instance(&candidate)? {
                class = kind;
                break;
            }
        }
        self.class = Some(class);
        Ok(class)
    }

    fn message_type(&mut self) -> PyResult<MessageType> {
        let py = self.py();
        let kind = self.message()?.getattr(intern!(py, "type"))?;
        let parsed = match kind.cast::<PyString>() {
            Ok(text) => MessageType::from_field(&text.to_cow()?),
            Err(_) => MessageType::Other,
        };
        self.kind = Some(kind);
        Ok(parsed)
    }

    fn sharing_unavailable(&mut self) -> PyResult<bool> {
        let py = self.py();
        let sharing = self.attr(intern!(py, "weight_sharing"))?;
        if sharing.is_none() {
            return Ok(false);
        }
        sharing.getattr(intern!(py, "state"))?.ne("READY")
    }

    fn has_shared_admission(&mut self) -> PyResult<bool> {
        let py = self.py();
        Ok(!self.attr(intern!(py, "_shared_requests"))?.is_none())
    }

    fn shared_enqueue(&mut self) -> PyResult<bool> {
        let py = self.py();
        self.attr(intern!(py, "_shared_requests"))?
            .call_method1(intern!(py, "enqueue"), (self.message()?,))?
            .is_truthy()
    }

    fn session_accepts(&mut self) -> PyResult<bool> {
        let py = self.py();
        self.attr(intern!(py, "session_manager"))?
            .call_method1(intern!(py, "accepts"), (self.message()?,))?
            .is_truthy()
    }

    fn session_dispatch(&mut self) -> PyResult<()> {
        let py = self.py();
        self.attr(intern!(py, "session_manager"))?
            .call_method1(intern!(py, "dispatch"), (self.message()?,))?;
        Ok(())
    }

    fn has_membership(&mut self) -> PyResult<bool> {
        let py = self.py();
        Ok(!self.attr(intern!(py, "_membership"))?.is_none())
    }

    fn monitor_registered_replica(&mut self) -> PyResult<()> {
        let py = self.py();
        let message = self.message()?;
        self.attr(intern!(py, "_orch_monitor"))?.call_method1(
            intern!(py, "register_replica"),
            (
                message.getattr(intern!(py, "stage_id"))?,
                message.getattr(intern!(py, "replica_id"))?,
            ),
        )?;
        Ok(())
    }

    fn signal_shutdown(&mut self) -> PyResult<()> {
        let py = self.py();
        self.attr(intern!(py, "_shutdown_event"))?
            .call_method0(intern!(py, "set"))?;
        Ok(())
    }

    fn mark_clients_shutting_down(&mut self) -> PyResult<()> {
        let py = self.py();
        let flag = intern!(py, "_shutting_down");
        for pool in self.attr(intern!(py, "stage_pools"))?.try_iter()? {
            for client in pool?.getattr(intern!(py, "clients"))?.try_iter()? {
                let client = client?;
                if !client.is_none() && client.hasattr(flag)? {
                    client.setattr(flag, true)?;
                }
            }
        }
        Ok(())
    }

    fn log(&mut self, record: LogRecord) -> PyResult<()> {
        let py = self.py();
        let logger = self.logger()?;
        match record {
            LogRecord::ShutdownReceived => {
                logger.call_method1(
                    intern!(py, "info"),
                    ("[Orchestrator] Received shutdown signal",),
                )?;
            }
            LogRecord::UnknownMessageType => {
                let kind = match self.kind.take() {
                    Some(kind) => kind,
                    None => self.message()?.getattr(intern!(py, "type"))?,
                };
                logger.call_method1(
                    intern!(py, "warning"),
                    ("[Orchestrator] Unknown message type: %s", kind),
                )?;
            }
            LogRecord::DeferredDropped(count) => {
                logger.call_method1(
                    intern!(py, "warning"),
                    (
                        "[Orchestrator] Dropping %d request messages deferred behind abort cleanup",
                        count,
                    ),
                )?;
            }
        }
        Ok(())
    }

    fn abort_pending(&mut self) -> PyResult<bool> {
        match self.latches()? {
            Some(latches) => latches.is_truthy(),
            None => Ok(false),
        }
    }

    fn request_ids(&mut self) -> PyResult<Vec<String>> {
        let py = self.py();
        let message = self.message()?.clone();
        let mut ids = Vec::new();
        for name in [
            intern!(py, "request_id"),
            intern!(py, "companion_id"),
            intern!(py, "parent_id"),
        ] {
            if let Some(value) = optional_attr(&message, name)? {
                push_id(&mut ids, &value)?;
            }
        }
        if let Some(values) = optional_attr(&message, intern!(py, "request_ids"))? {
            if !values.is_instance_of::<PyString>() {
                for value in values.try_iter()? {
                    push_id(&mut ids, &value?)?;
                }
            }
        }
        Ok(ids)
    }

    fn latched(&mut self, request_id: &str) -> PyResult<bool> {
        let Some(latches) = self.latches()? else {
            return Ok(false);
        };
        let py = self.py();
        latches
            .call_method1(intern!(py, "get"), (request_id,))?
            .is_truthy()
    }

    fn defer(&mut self, token: u64) -> PyResult<()> {
        let message = self
            .replace(None)
            .ok_or_else(|| PyRuntimeError::new_err("RequestDriver has no current message"))?;
        self.deferred.insert(token, message.unbind());
        Ok(())
    }

    fn restore(&mut self, token: u64) -> PyResult<()> {
        let py = self.py();
        let message = self
            .deferred
            .remove(&token)
            .ok_or_else(|| PyRuntimeError::new_err("RequestDriver lost a deferred message"))?;
        self.replace(Some(message.into_bound(py)));
        Ok(())
    }

    fn discard_deferred(&mut self) -> PyResult<()> {
        let py = self.py();
        let mut held: Vec<_> = self.deferred.drain().collect();
        held.sort_unstable_by_key(|(token, _)| *token);
        let messages = PyList::new(py, held.into_iter().map(|(_, message)| message))?;
        self.host
            .call_method1(intern!(py, "_native_discard_deferred"), (messages,))?;
        Ok(())
    }

    fn received(&mut self) -> PyResult<bool> {
        Ok(self.message.is_some())
    }
}

fn optional_attr<'py>(
    object: &Bound<'py, PyAny>,
    name: &Bound<'py, PyString>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match object.getattr(name) {
        Ok(value) if value.is_none() => Ok(None),
        Ok(value) => Ok(Some(value)),
        Err(error) if error.is_instance_of::<PyAttributeError>(object.py()) => Ok(None),
        Err(error) => Err(error),
    }
}

fn push_id(ids: &mut Vec<String>, value: &Bound<'_, PyAny>) -> PyResult<()> {
    if let Ok(text) = value.cast::<PyString>() {
        let id = text.to_cow()?.into_owned();
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(())
}

fn start_effect<'py>(
    host: &Bound<'py, PyAny>,
    message: Option<&Bound<'py, PyAny>>,
    effect: Effect,
    waiting: &[String],
) -> PyResult<Bound<'py, PyAny>> {
    let py = host.py();
    match effect {
        Effect::Receive => {
            return host
                .getattr(intern!(py, "request_async_queue"))?
                .call_method0(intern!(py, "get"));
        }
        Effect::ReceiveOrRelease => {
            return host.call_method1(
                intern!(py, "_native_receive_released"),
                (PyList::new(py, waiting)?,),
            );
        }
        _ => {}
    }
    let message =
        message.ok_or_else(|| PyRuntimeError::new_err("RequestDriver has no current message"))?;
    let handler = match effect {
        Effect::Receive | Effect::ReceiveOrRelease => unreachable!(),
        Effect::NextStageInput => intern!(py, "_handle_next_stage_input"),
        Effect::AddRequest => intern!(py, "_handle_add_request"),
        Effect::StreamingUpdate => intern!(py, "_handle_streaming_update"),
        Effect::AppendText => intern!(py, "_handle_append_text"),
        Effect::AddCompanion => intern!(py, "_handle_add_companion"),
        Effect::EnqueueInteraction => intern!(py, "_enqueue_interaction"),
        Effect::SharedSubmission => intern!(py, "_native_shared_submission"),
        Effect::Abort => intern!(py, "_handle_abort"),
        Effect::CollectiveRpc => intern!(py, "_handle_collective_rpc"),
        Effect::RegisterReplica => {
            return host.getattr(intern!(py, "_membership"))?.call_method1(
                intern!(py, "handle_register"),
                (
                    message.getattr(intern!(py, "stage_id"))?,
                    message.getattr(intern!(py, "replica_id"))?,
                ),
            );
        }
        Effect::UnregisterReplica => {
            return host.getattr(intern!(py, "_membership"))?.call_method1(
                intern!(py, "handle_unregister"),
                (
                    message.getattr(intern!(py, "stage_id"))?,
                    message.getattr(intern!(py, "input_addr"))?,
                ),
            );
        }
    };
    host.call_method1(handler, (message,))
}

fn session_mode(host: &Bound<'_, PyAny>) -> PyResult<Mode> {
    let py = host.py();
    match host.getattr(intern!(py, "_native_duplex")) {
        Ok(duplex) if !duplex.is_none() => Ok(Mode::Duplex),
        Ok(_) => Ok(Mode::Turn),
        Err(error) if error.is_instance_of::<PyAttributeError>(py) => Ok(Mode::Turn),
        Err(error) => Err(error),
    }
}

fn into_py_err(error: RequestError<PyErr>) -> PyErr {
    match error {
        RequestError::Port(error) => error,
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// Native request loop of a turn-based or duplex orchestrator.
///
/// `RequestDriver()` runs the request handler until a shutdown message.
/// `RequestDriver.for_message(msg)` runs one `_dispatch_message(msg)`, whose
/// result is then available as `consumed`. A driver whose `advance` raised
/// cannot be advanced again.
#[pyclass(module = "_omni_control")]
pub struct RequestDriver {
    core: Option<RequestLoop>,
    single: bool,
    message: Option<Py<PyAny>>,
    deferred: HashMap<u64, Py<PyAny>>,
    receiving: Option<Effect>,
    failed: bool,
    outcome: Option<Outcome>,
}

#[pymethods]
impl RequestDriver {
    #[new]
    fn new() -> Self {
        Self {
            core: None,
            single: false,
            message: None,
            deferred: HashMap::new(),
            receiving: None,
            failed: false,
            outcome: None,
        }
    }

    #[staticmethod]
    fn for_message(message: Py<PyAny>) -> Self {
        Self {
            single: true,
            message: Some(message),
            ..Self::new()
        }
    }

    /// Resumes with the value of the previous awaitable (`None` at first).
    fn advance<'py>(
        &mut self,
        host: &Bound<'py, PyAny>,
        result: Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        if self.failed || self.outcome.is_some() {
            return Err(PyRuntimeError::new_err(
                "RequestDriver cannot advance after it finished or failed",
            ));
        }
        self.failed = true;
        let py = host.py();
        match self.receiving.take() {
            Some(Effect::ReceiveOrRelease) if result.is_none() => self.message = None,
            Some(_) => self.message = Some(result.unbind()),
            None => {}
        }
        let core = match &mut self.core {
            Some(core) => core,
            None => {
                let mode = session_mode(host)?;
                self.core.insert(if self.single {
                    RequestLoop::message(mode)
                } else {
                    RequestLoop::handler(mode)
                })
            }
        };
        let mut port = HostPort {
            host,
            message: self.message.take().map(|message| message.into_bound(py)),
            class: None,
            kind: None,
            deferred: &mut self.deferred,
        };
        let resumed = core.resume(&mut port);
        let message = port.message.take();
        self.message = message.as_ref().map(|message| message.clone().unbind());
        let step = resumed.map_err(into_py_err)?;
        match step {
            Step::Await(effect) => {
                let awaitable = start_effect(host, message.as_ref(), effect, core.waiting_ids())?;
                if matches!(effect, Effect::Receive | Effect::ReceiveOrRelease) {
                    self.message = None;
                    self.receiving = Some(effect);
                }
                self.failed = false;
                Ok(Some(awaitable))
            }
            Step::Done(outcome) => {
                self.outcome = Some(outcome);
                self.message = None;
                self.deferred.clear();
                self.failed = false;
                Ok(None)
            }
        }
    }

    /// Whether the dispatch consumed its message; available once finished.
    #[getter]
    fn consumed(&self) -> PyResult<bool> {
        match self.outcome {
            Some(Outcome::Dispatched(consumed)) => Ok(consumed),
            _ => Err(PyRuntimeError::new_err(
                "RequestDriver.consumed is only set by a finished for_message driver",
            )),
        }
    }

    #[getter]
    fn finished(&self) -> bool {
        self.outcome.is_some()
    }

    /// Release pending messages if the host was cancelled or failed before shutdown.
    fn drain_deferred(&mut self) -> Vec<Py<PyAny>> {
        self.deferred.drain().map(|(_, msg)| msg).collect()
    }

    /// Number of request-queue messages held back behind abort cleanup.
    #[getter]
    fn deferred(&self) -> usize {
        self.deferred.len()
    }

    #[getter]
    fn duplex(&self) -> Option<bool> {
        self.core.as_ref().map(|core| core.mode() == Mode::Duplex)
    }
}
