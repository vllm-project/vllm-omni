// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Request-queue event loop of the orchestrator, without I/O.
//!
//! [`RequestLoop`] owns the order in which `vllm_omni/engine/orchestrator.py`
//! (`OrchestratorBase._request_handler`, `Orchestrator._dispatch_message`)
//! and `vllm_omni/engine/duplex_orchestrator.py`
//! (`DuplexOrchestrator._dispatch_message`) inspect and act on one
//! request-queue message. Facts about the current message and synchronous
//! effects go through a [`RequestPort`]. Each asynchronous effect is returned
//! as an [`Effect`] for the caller to await before calling
//! [`RequestLoop::resume`] again. The message itself, the queues, the session
//! manager and every handler remain owned by the caller.
//!
//! While native abort cleanup holds request IDs, the request handler sets
//! aside each message that would admit a held ID, and every later message
//! that shares an ID with a message set aside. Set-aside messages are handled
//! in arrival order per ID once their IDs are released, so unrelated messages
//! and shutdown are not queued behind the cleanup. Shutdown drops them.

use std::collections::VecDeque;

use thiserror::Error;

/// Session mode of the orchestrator that owns the request queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Turn,
    Duplex,
}

/// The message's class, which takes precedence over its editable `type` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageClass {
    NextStageInput,
    AddCompanion,
    RegisterReplica,
    UnregisterReplica,
    Shutdown,
    Other,
}

/// The message's `type` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageType {
    AddRequest,
    StreamingUpdate,
    AppendText,
    AddCompanionRequest,
    Interaction,
    Abort,
    CollectiveRpc,
    Other,
}

impl MessageType {
    /// Classifies a `type` field value; any other value is [`MessageType::Other`].
    pub fn from_field(value: &str) -> Self {
        match value {
            "add_request" => Self::AddRequest,
            "streaming_update" => Self::StreamingUpdate,
            "append_text" => Self::AppendText,
            "add_companion_request" => Self::AddCompanionRequest,
            "interaction" => Self::Interaction,
            "abort" => Self::Abort,
            "collective_rpc" => Self::CollectiveRpc,
            _ => Self::Other,
        }
    }
}

/// Log records emitted by the loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogRecord {
    /// Info: a shutdown message was received.
    ShutdownReceived,
    /// Warning: the message matched no route; carries its `type` field.
    UnknownMessageType,
    /// Warning: shutdown dropped this many messages set aside behind abort cleanup.
    DeferredDropped(usize),
}

/// Facts and synchronous effects about the current message and its orchestrator.
///
/// Every method is called at most once per message, at the point where the
/// Python source reads the same fact or performs the same effect, except that
/// the deferral methods may read a message's class, type and request IDs
/// before it is handled.
pub trait RequestPort {
    type Error;

    /// The current message's class.
    fn message_class(&mut self) -> Result<MessageClass, Self::Error>;
    /// The current message's `type` field.
    fn message_type(&mut self) -> Result<MessageType, Self::Error>;
    /// A weight-sharing group exists and its state is not `READY`.
    fn sharing_unavailable(&mut self) -> Result<bool, Self::Error>;
    /// A shared request queue admits requests for a weight-sharing group.
    fn has_shared_admission(&mut self) -> Result<bool, Self::Error>;
    /// Offers the message to the shared request queue; true when it was queued.
    fn shared_enqueue(&mut self) -> Result<bool, Self::Error>;
    /// The duplex session manager accepts the message.
    fn session_accepts(&mut self) -> Result<bool, Self::Error>;
    /// Hands the message to the duplex session manager without awaiting it.
    fn session_dispatch(&mut self) -> Result<(), Self::Error>;
    /// A membership controller handles remote replicas.
    fn has_membership(&mut self) -> Result<bool, Self::Error>;
    /// Records the registered replica with the orchestrator monitor.
    fn monitor_registered_replica(&mut self) -> Result<(), Self::Error>;
    /// Sets the orchestrator's shutdown event.
    fn signal_shutdown(&mut self) -> Result<(), Self::Error>;
    /// Marks every stage client that supports it as shutting down.
    fn mark_clients_shutting_down(&mut self) -> Result<(), Self::Error>;
    /// Emits a log record about the current message.
    fn log(&mut self, record: LogRecord) -> Result<(), Self::Error>;
    /// Native abort cleanup still holds at least one request ID.
    ///
    /// Explicitly return false only for synchronous cleanup. Ports that can
    /// overlap cleanup and admission must implement the deferral hooks below.
    fn abort_pending(&mut self) -> Result<bool, Self::Error>;
    /// The request IDs the current message admits or addresses.
    fn request_ids(&mut self) -> Result<Vec<String>, Self::Error> {
        Ok(Vec::new())
    }
    /// Native abort cleanup still holds `request_id`.
    fn latched(&mut self, _request_id: &str) -> Result<bool, Self::Error> {
        Ok(false)
    }
    /// Sets the current message aside under `token`; none is current afterwards.
    fn defer(&mut self, _token: u64) -> Result<(), Self::Error> {
        Ok(())
    }
    /// Makes the message set aside under `token` current again.
    fn restore(&mut self, _token: u64) -> Result<(), Self::Error> {
        Ok(())
    }
    /// Drops every message still set aside; none of them is handled.
    fn discard_deferred(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
    /// [`Effect::ReceiveOrRelease`] produced a message, which is now current.
    fn received(&mut self) -> Result<bool, Self::Error> {
        Ok(true)
    }
}

/// An asynchronous effect the caller awaits on the current message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    /// Waits for the next request-queue message, which becomes current.
    Receive,
    /// Waits for the next request-queue message or until abort cleanup
    /// releases any of [`RequestLoop::waiting_ids`]; a message becomes current
    /// only in the first case.
    ReceiveOrRelease,
    NextStageInput,
    AddRequest,
    StreamingUpdate,
    AppendText,
    AddCompanion,
    EnqueueInteraction,
    /// Dispatches a companion inside its parent's shared admission slot.
    SharedSubmission,
    Abort,
    CollectiveRpc,
    RegisterReplica,
    UnregisterReplica,
}

/// How a finished loop ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The request handler received a shutdown message.
    Shutdown,
    /// A single dispatch finished; true when it consumed the message.
    Dispatched(bool),
}

/// The caller's next action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Await(Effect),
    Done(Outcome),
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RequestError<E> {
    #[error("{0}")]
    Port(E),
    #[error("sharing group is unavailable; stopping request admission")]
    SharingUnavailable,
    #[error("the request loop has finished or failed")]
    Finished,
}

impl<E> From<E> for RequestError<E> {
    fn from(error: E) -> Self {
        Self::Port(error)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scope {
    Handler,
    Message,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Then {
    Next,
    MonitorReplica,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Start,
    Received,
    Polled,
    Awaiting(Then),
    Done,
}

#[derive(Debug, Clone)]
struct Held {
    token: u64,
    ids: Vec<String>,
    admits: bool,
}

enum Dispatch {
    Session,
    Await(Effect),
    Declined,
}

/// One request handler loop, or one dispatch of a single message.
#[derive(Debug, Clone)]
pub struct RequestLoop {
    mode: Mode,
    scope: Scope,
    state: State,
    deferred: VecDeque<Held>,
    next_token: u64,
    waiting: Vec<String>,
}

impl RequestLoop {
    /// The request handler: receive and handle messages until shutdown.
    pub fn handler(mode: Mode) -> Self {
        Self {
            mode,
            scope: Scope::Handler,
            state: State::Start,
            deferred: VecDeque::new(),
            next_token: 0,
            waiting: Vec::new(),
        }
    }

    /// One `_dispatch_message` call on a message the caller already holds.
    pub fn message(mode: Mode) -> Self {
        Self {
            mode,
            scope: Scope::Message,
            state: State::Start,
            deferred: VecDeque::new(),
            next_token: 0,
            waiting: Vec::new(),
        }
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn is_finished(&self) -> bool {
        self.state == State::Done
    }

    /// Number of messages set aside behind abort cleanup.
    pub fn deferred(&self) -> usize {
        self.deferred.len()
    }

    /// Request IDs whose release the pending [`Effect::ReceiveOrRelease`] waits for.
    pub fn waiting_ids(&self) -> &[String] {
        &self.waiting
    }

    /// Continues after the previous [`Step::Await`] completed, or starts the loop.
    ///
    /// An error, including one from the port, ends the loop; it must not be
    /// resumed afterwards.
    pub fn resume<P: RequestPort>(&mut self, port: &mut P) -> Result<Step, RequestError<P::Error>> {
        let state = std::mem::replace(&mut self.state, State::Done);
        let step = match (self.scope, state) {
            (_, State::Done) => return Err(RequestError::Finished),
            (Scope::Message, State::Start) => match self.dispatch(port, None)? {
                Dispatch::Session => Step::Done(Outcome::Dispatched(true)),
                Dispatch::Await(effect) => self.wait(effect, Then::Next),
                Dispatch::Declined => Step::Done(Outcome::Dispatched(false)),
            },
            (Scope::Message, State::Awaiting(_)) => Step::Done(Outcome::Dispatched(true)),
            (Scope::Handler, State::Start) => self.next(port)?,
            (Scope::Handler, State::Awaiting(then)) => {
                if then == Then::MonitorReplica {
                    port.monitor_registered_replica()?;
                }
                self.next(port)?
            }
            (Scope::Message, State::Received | State::Polled) => {
                return Err(RequestError::Finished)
            }
            (Scope::Handler, State::Received) => self.intake(port)?,
            (Scope::Handler, State::Polled) => {
                if port.received()? {
                    self.intake(port)?
                } else {
                    self.next(port)?
                }
            }
        };
        Ok(step)
    }

    fn receive(&mut self) -> Step {
        self.state = State::Received;
        Step::Await(Effect::Receive)
    }

    fn wait(&mut self, effect: Effect, then: Then) -> Step {
        self.state = State::Awaiting(then);
        Step::Await(effect)
    }

    fn next<P: RequestPort>(&mut self, port: &mut P) -> Result<Step, RequestError<P::Error>> {
        while !self.deferred.is_empty() {
            let Some(token) = self.release(port)? else {
                self.state = State::Polled;
                return Ok(Step::Await(Effect::ReceiveOrRelease));
            };
            port.restore(token)?;
            let kind = port.message_type()?;
            if let Some(step) = self.handle(port, kind)? {
                return Ok(step);
            }
        }
        Ok(self.receive())
    }

    fn intake<P: RequestPort>(&mut self, port: &mut P) -> Result<Step, RequestError<P::Error>> {
        let kind = port.message_type()?;
        if !self.deferred.is_empty() || port.abort_pending()? {
            let ids = port.request_ids()?;
            if !ids.is_empty() {
                let admits = matches!(
                    kind,
                    MessageType::AddRequest
                        | MessageType::AddCompanionRequest
                        | MessageType::StreamingUpdate
                ) || matches!(
                    port.message_class()?,
                    MessageClass::NextStageInput | MessageClass::AddCompanion
                );
                if self.blocked(port, &ids, admits)? {
                    let token = self.next_token;
                    self.next_token += 1;
                    port.defer(token)?;
                    self.deferred.push_back(Held { token, ids, admits });
                    return self.next(port);
                }
            }
        }
        match self.handle(port, kind)? {
            Some(step) => Ok(step),
            None => self.next(port),
        }
    }

    fn blocked<P: RequestPort>(
        &self,
        port: &mut P,
        ids: &[String],
        admits: bool,
    ) -> Result<bool, P::Error> {
        if self.deferred.iter().any(|held| shares(&held.ids, ids)) {
            return Ok(true);
        }
        if admits {
            for id in ids {
                if port.latched(id)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn release<P: RequestPort>(&mut self, port: &mut P) -> Result<Option<u64>, P::Error> {
        let mut waiting = Vec::new();
        for (index, held) in self.deferred.iter().enumerate() {
            if self
                .deferred
                .iter()
                .take(index)
                .any(|earlier| shares(&earlier.ids, &held.ids))
            {
                continue;
            }
            let mut latched = Vec::new();
            if held.admits {
                for id in &held.ids {
                    if port.latched(id)? {
                        latched.push(id.clone());
                    }
                }
            }
            if latched.is_empty() {
                self.waiting.clear();
                return Ok(self.deferred.remove(index).map(|held| held.token));
            }
            waiting.extend(latched);
        }
        waiting.sort_unstable();
        waiting.dedup();
        self.waiting = waiting;
        Ok(None)
    }

    fn handle<P: RequestPort>(
        &mut self,
        port: &mut P,
        kind: MessageType,
    ) -> Result<Option<Step>, RequestError<P::Error>> {
        if port.sharing_unavailable()? {
            return Err(RequestError::SharingUnavailable);
        }
        if port.has_shared_admission()? {
            if port.shared_enqueue()? {
                return Ok(None);
            }
            if port.message_class()? == MessageClass::AddCompanion {
                return Ok(Some(self.wait(Effect::SharedSubmission, Then::Next)));
            }
        }
        match self.dispatch(port, Some(kind))? {
            Dispatch::Session => return Ok(None),
            Dispatch::Await(effect) => return Ok(Some(self.wait(effect, Then::Next))),
            Dispatch::Declined => {}
        }
        match kind {
            MessageType::Abort => return Ok(Some(self.wait(Effect::Abort, Then::Next))),
            MessageType::CollectiveRpc => {
                return Ok(Some(self.wait(Effect::CollectiveRpc, Then::Next)))
            }
            _ => {}
        }
        match port.message_class()? {
            MessageClass::RegisterReplica if port.has_membership()? => Ok(Some(
                self.wait(Effect::RegisterReplica, Then::MonitorReplica),
            )),
            MessageClass::UnregisterReplica if port.has_membership()? => {
                Ok(Some(self.wait(Effect::UnregisterReplica, Then::Next)))
            }
            MessageClass::RegisterReplica | MessageClass::UnregisterReplica => Ok(None),
            MessageClass::Shutdown => {
                port.log(LogRecord::ShutdownReceived)?;
                if !self.deferred.is_empty() {
                    port.log(LogRecord::DeferredDropped(self.deferred.len()))?;
                    self.deferred.clear();
                    self.waiting.clear();
                    port.discard_deferred()?;
                }
                port.signal_shutdown()?;
                port.mark_clients_shutting_down()?;
                Ok(Some(Step::Done(Outcome::Shutdown)))
            }
            _ => {
                port.log(LogRecord::UnknownMessageType)?;
                Ok(None)
            }
        }
    }

    fn dispatch<P: RequestPort>(
        &self,
        port: &mut P,
        kind: Option<MessageType>,
    ) -> Result<Dispatch, P::Error> {
        if self.mode == Mode::Duplex && port.session_accepts()? {
            port.session_dispatch()?;
            return Ok(Dispatch::Session);
        }
        if port.message_class()? == MessageClass::NextStageInput {
            return Ok(Dispatch::Await(Effect::NextStageInput));
        }
        let kind = match kind {
            Some(kind) => kind,
            None => port.message_type()?,
        };
        Ok(match kind {
            MessageType::AddRequest => Dispatch::Await(Effect::AddRequest),
            MessageType::StreamingUpdate => Dispatch::Await(Effect::StreamingUpdate),
            MessageType::AppendText => Dispatch::Await(Effect::AppendText),
            MessageType::AddCompanionRequest => Dispatch::Await(Effect::AddCompanion),
            MessageType::Interaction => Dispatch::Await(Effect::EnqueueInteraction),
            _ => Dispatch::Declined,
        })
    }
}

fn shares(left: &[String], right: &[String]) -> bool {
    left.iter().any(|id| right.contains(id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[derive(Debug, Clone)]
    struct Msg {
        class: MessageClass,
        kind: &'static str,
        session: bool,
        ids: Vec<&'static str>,
    }

    fn msg(class: MessageClass, kind: &'static str) -> Msg {
        Msg {
            class,
            kind,
            session: false,
            ids: Vec::new(),
        }
    }

    fn with_ids(class: MessageClass, kind: &'static str, ids: &[&'static str]) -> Msg {
        Msg {
            ids: ids.to_vec(),
            ..msg(class, kind)
        }
    }

    fn session(kind: &'static str) -> Msg {
        Msg {
            class: MessageClass::Other,
            kind,
            session: true,
            ids: Vec::new(),
        }
    }

    #[derive(Default)]
    struct Fake {
        inbox: VecDeque<Msg>,
        current: Option<Msg>,
        sharing: Option<bool>,
        shared: Option<Vec<&'static str>>,
        membership: bool,
        fail_on: Option<&'static str>,
        log: Vec<String>,
        latched: Vec<&'static str>,
        held: Vec<(u64, Msg)>,
    }

    impl Fake {
        fn current(&self) -> &Msg {
            self.current.as_ref().expect("no current message")
        }

        fn note(&mut self, what: &'static str) -> Result<(), String> {
            self.log.push(what.to_string());
            if self.fail_on == Some(what) {
                return Err(format!("{what} failed"));
            }
            Ok(())
        }
    }

    impl RequestPort for Fake {
        type Error = String;

        fn message_class(&mut self) -> Result<MessageClass, String> {
            Ok(self.current().class)
        }

        fn message_type(&mut self) -> Result<MessageType, String> {
            Ok(MessageType::from_field(self.current().kind))
        }

        fn sharing_unavailable(&mut self) -> Result<bool, String> {
            Ok(self.sharing == Some(false))
        }

        fn has_shared_admission(&mut self) -> Result<bool, String> {
            Ok(self.shared.is_some())
        }

        fn shared_enqueue(&mut self) -> Result<bool, String> {
            let kind = self.current().kind;
            let queued = self
                .shared
                .as_ref()
                .is_some_and(|kinds| kinds.contains(&kind));
            if queued {
                self.log.push(format!("enqueue {kind}"));
            }
            Ok(queued)
        }

        fn session_accepts(&mut self) -> Result<bool, String> {
            Ok(self.current().session)
        }

        fn session_dispatch(&mut self) -> Result<(), String> {
            let kind = self.current().kind;
            self.log.push(format!("session {kind}"));
            Ok(())
        }

        fn has_membership(&mut self) -> Result<bool, String> {
            Ok(self.membership)
        }

        fn monitor_registered_replica(&mut self) -> Result<(), String> {
            self.note("monitor")
        }

        fn signal_shutdown(&mut self) -> Result<(), String> {
            self.note("signal")
        }

        fn mark_clients_shutting_down(&mut self) -> Result<(), String> {
            self.note("mark")
        }

        fn log(&mut self, record: LogRecord) -> Result<(), String> {
            match record {
                LogRecord::ShutdownReceived => self.note("log shutdown"),
                LogRecord::UnknownMessageType => {
                    let kind = self.current().kind;
                    self.log.push(format!("log unknown {kind}"));
                    Ok(())
                }
                LogRecord::DeferredDropped(count) => {
                    self.log.push(format!("log dropped {count}"));
                    Ok(())
                }
            }
        }

        fn abort_pending(&mut self) -> Result<bool, String> {
            Ok(!self.latched.is_empty())
        }

        fn request_ids(&mut self) -> Result<Vec<String>, String> {
            self.note("ids")?;
            Ok(self.current().ids.iter().map(|id| id.to_string()).collect())
        }

        fn latched(&mut self, request_id: &str) -> Result<bool, String> {
            Ok(self.latched.contains(&request_id))
        }

        fn defer(&mut self, token: u64) -> Result<(), String> {
            let message = self.current.take().expect("no current message");
            self.log.push(format!("defer {}", message.ids.join(",")));
            self.held.push((token, message));
            Ok(())
        }

        fn restore(&mut self, token: u64) -> Result<(), String> {
            let index = self.held.iter().position(|(held, _)| *held == token);
            let (_, message) = self.held.remove(index.expect("unknown token"));
            self.log.push(format!("restore {}", message.ids.join(",")));
            self.current = Some(message);
            Ok(())
        }

        fn discard_deferred(&mut self) -> Result<(), String> {
            self.log.push(format!("discard {}", self.held.len()));
            self.held.clear();
            Ok(())
        }

        fn received(&mut self) -> Result<bool, String> {
            Ok(self.current.is_some())
        }
    }

    fn run(mode: Mode, fake: &mut Fake) -> Result<Outcome, RequestError<String>> {
        let mut core = RequestLoop::handler(mode);
        loop {
            match core.resume(fake)? {
                Step::Done(outcome) => return Ok(outcome),
                Step::Await(Effect::Receive) => match fake.inbox.pop_front() {
                    Some(next) => fake.current = Some(next),
                    None => return Ok(Outcome::Dispatched(false)),
                },
                Step::Await(Effect::ReceiveOrRelease) => {
                    fake.log
                        .push(format!("wait {}", core.waiting_ids().join(",")));
                    match fake.inbox.pop_front() {
                        Some(next) if next.kind == "!release" => {
                            fake.latched.clear();
                            fake.current = None;
                        }
                        Some(next) => fake.current = Some(next),
                        None => return Ok(Outcome::Dispatched(false)),
                    }
                }
                Step::Await(effect) => {
                    let kind = fake.current().kind;
                    fake.log.push(format!("{effect:?} {kind}"));
                }
            }
        }
    }

    fn dispatch_one(mode: Mode, fake: &mut Fake, message: Msg) -> (bool, Vec<String>) {
        fake.current = Some(message);
        fake.log.clear();
        let mut core = RequestLoop::message(mode);
        loop {
            match core.resume(fake).unwrap() {
                Step::Done(Outcome::Dispatched(consumed)) => {
                    assert!(core.is_finished());
                    return (consumed, std::mem::take(&mut fake.log));
                }
                Step::Done(Outcome::Shutdown) => panic!("dispatch never shuts down"),
                Step::Await(Effect::Receive) => panic!("dispatch never receives"),
                Step::Await(effect) => fake.log.push(format!("{effect:?}")),
            }
        }
    }

    #[test]
    fn turn_routes_by_class_then_type_until_shutdown() {
        let mut fake = Fake {
            inbox: VecDeque::from([
                msg(MessageClass::NextStageInput, "add_request"),
                msg(MessageClass::Other, "add_request"),
                msg(MessageClass::Other, "streaming_update"),
                msg(MessageClass::Other, "append_text"),
                msg(MessageClass::AddCompanion, "add_companion_request"),
                msg(MessageClass::Other, "interaction"),
                msg(MessageClass::Other, "abort"),
                msg(MessageClass::Other, "collective_rpc"),
                msg(MessageClass::Shutdown, "abort"),
                msg(MessageClass::Other, "bogus"),
                msg(MessageClass::Shutdown, "shutdown"),
                msg(MessageClass::Other, "add_request"),
            ]),
            ..Fake::default()
        };
        assert_eq!(run(Mode::Turn, &mut fake), Ok(Outcome::Shutdown));
        assert_eq!(
            fake.log,
            [
                "NextStageInput add_request",
                "AddRequest add_request",
                "StreamingUpdate streaming_update",
                "AppendText append_text",
                "AddCompanion add_companion_request",
                "EnqueueInteraction interaction",
                "Abort abort",
                "CollectiveRpc collective_rpc",
                "Abort abort",
                "log unknown bogus",
                "log shutdown",
                "signal",
                "mark",
            ]
        );
        assert_eq!(fake.inbox.len(), 1);
    }

    #[test]
    fn duplex_session_messages_take_precedence_without_awaiting() {
        let mut fake = Fake {
            inbox: VecDeque::from([
                session("add_request"),
                session("open"),
                msg(MessageClass::NextStageInput, "next_stage_input"),
                msg(MessageClass::Other, "add_request"),
                msg(MessageClass::Shutdown, "shutdown"),
            ]),
            ..Fake::default()
        };
        assert_eq!(run(Mode::Duplex, &mut fake), Ok(Outcome::Shutdown));
        assert_eq!(
            fake.log,
            [
                "session add_request",
                "session open",
                "NextStageInput next_stage_input",
                "AddRequest add_request",
                "log shutdown",
                "signal",
                "mark",
            ]
        );
    }

    #[test]
    fn turn_ignores_session_acceptance() {
        let mut fake = Fake {
            inbox: VecDeque::from([session("add_request"), session("open")]),
            ..Fake::default()
        };
        assert_eq!(run(Mode::Turn, &mut fake), Ok(Outcome::Dispatched(false)));
        assert_eq!(fake.log, ["AddRequest add_request", "log unknown open"]);
    }

    #[test]
    fn membership_messages_need_a_controller() {
        let inbox = || {
            VecDeque::from([
                msg(MessageClass::RegisterReplica, "register_remote_replica"),
                msg(MessageClass::UnregisterReplica, "unregister_remote_replica"),
                msg(MessageClass::RegisterReplica, "abort"),
            ])
        };
        let mut without = Fake {
            inbox: inbox(),
            ..Fake::default()
        };
        run(Mode::Turn, &mut without).unwrap();
        assert_eq!(without.log, ["Abort abort"]);
        let mut with = Fake {
            inbox: inbox(),
            membership: true,
            ..Fake::default()
        };
        run(Mode::Turn, &mut with).unwrap();
        assert_eq!(
            with.log,
            [
                "RegisterReplica register_remote_replica",
                "monitor",
                "UnregisterReplica unregister_remote_replica",
                "Abort abort",
            ]
        );
    }

    #[test]
    fn shared_admission_queues_before_dispatch_and_gates_companions() {
        let mut fake = Fake {
            inbox: VecDeque::from([
                msg(MessageClass::Other, "add_request"),
                msg(MessageClass::AddCompanion, "add_companion_request"),
                msg(MessageClass::Other, "abort"),
                msg(MessageClass::Shutdown, "shutdown"),
            ]),
            sharing: Some(true),
            shared: Some(vec!["add_request"]),
            ..Fake::default()
        };
        assert_eq!(run(Mode::Turn, &mut fake), Ok(Outcome::Shutdown));
        assert_eq!(
            fake.log,
            [
                "enqueue add_request",
                "SharedSubmission add_companion_request",
                "Abort abort",
                "log shutdown",
                "signal",
                "mark",
            ]
        );
    }

    #[test]
    fn unavailable_sharing_stops_before_any_route_and_ends_the_loop() {
        let mut fake = Fake {
            inbox: VecDeque::from([
                msg(MessageClass::Other, "abort"),
                msg(MessageClass::Shutdown, "shutdown"),
            ]),
            sharing: Some(false),
            shared: Some(vec![]),
            ..Fake::default()
        };
        let mut core = RequestLoop::handler(Mode::Turn);
        assert_eq!(core.resume(&mut fake), Ok(Step::Await(Effect::Receive)));
        fake.current = fake.inbox.pop_front();
        assert_eq!(
            core.resume(&mut fake),
            Err(RequestError::SharingUnavailable)
        );
        assert!(fake.log.is_empty());
        assert_eq!(core.resume(&mut fake), Err(RequestError::Finished));
    }

    #[test]
    fn port_errors_end_the_loop_where_they_occur() {
        let mut fake = Fake {
            inbox: VecDeque::from([
                msg(MessageClass::RegisterReplica, "register_remote_replica"),
                msg(MessageClass::Shutdown, "shutdown"),
            ]),
            membership: true,
            fail_on: Some("monitor"),
            ..Fake::default()
        };
        assert_eq!(
            run(Mode::Turn, &mut fake),
            Err(RequestError::Port("monitor failed".to_string()))
        );
        assert_eq!(fake.inbox.len(), 1);

        let mut fake = Fake {
            inbox: VecDeque::from([msg(MessageClass::Shutdown, "shutdown")]),
            fail_on: Some("signal"),
            ..Fake::default()
        };
        assert!(run(Mode::Turn, &mut fake).is_err());
        assert_eq!(fake.log, ["log shutdown", "signal"]);
    }

    #[test]
    fn finished_handler_cannot_resume() {
        let mut fake = Fake {
            inbox: VecDeque::from([msg(MessageClass::Shutdown, "shutdown")]),
            ..Fake::default()
        };
        let mut core = RequestLoop::handler(Mode::Duplex);
        assert_eq!(core.mode(), Mode::Duplex);
        assert_eq!(core.resume(&mut fake), Ok(Step::Await(Effect::Receive)));
        fake.current = fake.inbox.pop_front();
        assert_eq!(core.resume(&mut fake), Ok(Step::Done(Outcome::Shutdown)));
        assert!(core.is_finished());
        assert_eq!(core.resume(&mut fake), Err(RequestError::Finished));
    }

    #[test]
    fn single_dispatch_uses_the_handler_routes() {
        let mut fake = Fake::default();
        let cases = [
            (
                Mode::Turn,
                msg(MessageClass::NextStageInput, "abort"),
                true,
                vec!["NextStageInput"],
            ),
            (
                Mode::Turn,
                msg(MessageClass::Other, "add_request"),
                true,
                vec!["AddRequest"],
            ),
            (
                Mode::Turn,
                msg(MessageClass::AddCompanion, "add_companion_request"),
                true,
                vec!["AddCompanion"],
            ),
            (
                Mode::Turn,
                msg(MessageClass::Other, "append_text"),
                true,
                vec!["AppendText"],
            ),
            (
                Mode::Turn,
                msg(MessageClass::Other, "interaction"),
                true,
                vec!["EnqueueInteraction"],
            ),
            (Mode::Turn, msg(MessageClass::Other, "abort"), false, vec![]),
            (
                Mode::Turn,
                msg(MessageClass::Shutdown, "shutdown"),
                false,
                vec![],
            ),
            (Mode::Turn, session("add_request"), true, vec!["AddRequest"]),
            (
                Mode::Duplex,
                session("add_request"),
                true,
                vec!["session add_request"],
            ),
            (
                Mode::Duplex,
                msg(MessageClass::Other, "streaming_update"),
                true,
                vec!["StreamingUpdate"],
            ),
            (
                Mode::Duplex,
                msg(MessageClass::Other, "collective_rpc"),
                false,
                vec![],
            ),
        ];
        for (mode, message, consumed, effects) in cases {
            let (got, log) = dispatch_one(mode, &mut fake, message.clone());
            assert_eq!(
                (got, log),
                (consumed, effects.iter().map(|s| s.to_string()).collect()),
                "{mode:?} {message:?}"
            );
        }
    }

    #[test]
    fn single_dispatch_reads_type_only_after_class_and_session() {
        struct Strict(MessageClass, bool);
        impl RequestPort for Strict {
            type Error = &'static str;
            fn abort_pending(&mut self) -> Result<bool, Self::Error> {
                Err("single dispatch must not poll aborts")
            }
            fn message_class(&mut self) -> Result<MessageClass, Self::Error> {
                Ok(self.0)
            }
            fn message_type(&mut self) -> Result<MessageType, Self::Error> {
                Err("type read")
            }
            fn sharing_unavailable(&mut self) -> Result<bool, Self::Error> {
                Err("sharing read")
            }
            fn has_shared_admission(&mut self) -> Result<bool, Self::Error> {
                Err("shared read")
            }
            fn shared_enqueue(&mut self) -> Result<bool, Self::Error> {
                Err("enqueue")
            }
            fn session_accepts(&mut self) -> Result<bool, Self::Error> {
                Ok(self.1)
            }
            fn session_dispatch(&mut self) -> Result<(), Self::Error> {
                Ok(())
            }
            fn has_membership(&mut self) -> Result<bool, Self::Error> {
                Err("membership read")
            }
            fn monitor_registered_replica(&mut self) -> Result<(), Self::Error> {
                Err("monitor")
            }
            fn signal_shutdown(&mut self) -> Result<(), Self::Error> {
                Err("signal")
            }
            fn mark_clients_shutting_down(&mut self) -> Result<(), Self::Error> {
                Err("mark")
            }
            fn log(&mut self, _: LogRecord) -> Result<(), Self::Error> {
                Err("log")
            }
        }
        let mut core = RequestLoop::message(Mode::Turn);
        let mut port = Strict(MessageClass::NextStageInput, true);
        assert_eq!(
            core.resume(&mut port),
            Ok(Step::Await(Effect::NextStageInput))
        );
        assert_eq!(
            core.resume(&mut port),
            Ok(Step::Done(Outcome::Dispatched(true)))
        );
        let mut core = RequestLoop::message(Mode::Duplex);
        let mut port = Strict(MessageClass::Other, true);
        assert_eq!(
            core.resume(&mut port),
            Ok(Step::Done(Outcome::Dispatched(true)))
        );
        let mut core = RequestLoop::message(Mode::Duplex);
        let mut port = Strict(MessageClass::Other, false);
        assert_eq!(core.resume(&mut port), Err(RequestError::Port("type read")));
        assert_eq!(core.resume(&mut port), Err(RequestError::Finished));
    }

    #[test]
    fn message_types_classify_known_fields() {
        assert_eq!(
            MessageType::from_field("collective_rpc"),
            MessageType::CollectiveRpc
        );
        assert_eq!(
            MessageType::from_field("add_companion_request"),
            MessageType::AddCompanionRequest
        );
        assert_eq!(MessageType::from_field("shutdown"), MessageType::Other);
        assert_eq!(MessageType::from_field("Abort"), MessageType::Other);
    }

    fn ids_of(class: MessageClass, kind: &'static str, id: &'static str) -> Msg {
        with_ids(class, kind, &[id])
    }

    #[test]
    fn latched_retry_waits_while_unrelated_requests_and_its_followers_keep_order() {
        let mut fake = Fake {
            latched: vec!["x"],
            ..Fake::default()
        };
        fake.inbox = VecDeque::from([
            ids_of(MessageClass::Other, "add_request", "x"),
            ids_of(MessageClass::Other, "streaming_update", "x"),
            ids_of(MessageClass::Other, "add_request", "y"),
            msg(MessageClass::Other, "!release"),
            msg(MessageClass::Shutdown, "shutdown"),
        ]);
        assert_eq!(run(Mode::Turn, &mut fake), Ok(Outcome::Shutdown));
        assert_eq!(
            fake.log,
            [
                "ids",
                "defer x",
                "wait x",
                "ids",
                "defer x",
                "wait x",
                "ids",
                "AddRequest add_request",
                "wait x",
                "restore x",
                "AddRequest add_request",
                "restore x",
                "StreamingUpdate streaming_update",
                "log shutdown",
                "signal",
                "mark",
            ]
        );
        assert!(fake.held.is_empty());
    }

    #[test]
    fn latched_streaming_updates_keep_their_place_around_a_retry() {
        for mode in [Mode::Turn, Mode::Duplex] {
            for (first, second) in [
                ("streaming_update", "add_request"),
                ("add_request", "streaming_update"),
            ] {
                let mut fake = Fake {
                    latched: vec!["x"],
                    ..Fake::default()
                };
                fake.inbox = VecDeque::from([
                    ids_of(MessageClass::Other, first, "x"),
                    ids_of(MessageClass::Other, second, "x"),
                    ids_of(MessageClass::Other, "streaming_update", "x"),
                    ids_of(MessageClass::Other, "streaming_update", "y"),
                    msg(MessageClass::Other, "!release"),
                    msg(MessageClass::Shutdown, "shutdown"),
                ]);
                assert_eq!(run(mode, &mut fake), Ok(Outcome::Shutdown));
                let handled: Vec<&str> = fake
                    .log
                    .iter()
                    .filter(|entry| !entry.starts_with("ids") && !entry.starts_with("wait"))
                    .map(String::as_str)
                    .collect();
                let effect = |kind: &str| match kind {
                    "add_request" => "AddRequest add_request",
                    _ => "StreamingUpdate streaming_update",
                };
                assert_eq!(
                    handled,
                    [
                        "defer x",
                        "defer x",
                        "defer x",
                        "StreamingUpdate streaming_update",
                        "restore x",
                        effect(first),
                        "restore x",
                        effect(second),
                        "restore x",
                        "StreamingUpdate streaming_update",
                        "log shutdown",
                        "signal",
                        "mark",
                    ],
                    "{mode:?} {first} before {second}"
                );
            }
        }
    }

    #[test]
    fn released_retry_runs_before_the_next_receive() {
        let mut fake = Fake {
            latched: vec!["x"],
            ..Fake::default()
        };
        fake.inbox = VecDeque::from([
            ids_of(MessageClass::NextStageInput, "add_request", "x"),
            ids_of(MessageClass::Other, "abort", "x"),
        ]);
        let mut core = RequestLoop::handler(Mode::Turn);
        assert_eq!(core.resume(&mut fake), Ok(Step::Await(Effect::Receive)));
        fake.current = fake.inbox.pop_front();
        assert_eq!(
            core.resume(&mut fake),
            Ok(Step::Await(Effect::ReceiveOrRelease))
        );
        assert_eq!(core.waiting_ids(), ["x"]);
        assert_eq!(core.deferred(), 1);
        fake.current = fake.inbox.pop_front();
        assert_eq!(
            core.resume(&mut fake),
            Ok(Step::Await(Effect::ReceiveOrRelease))
        );
        assert_eq!(core.deferred(), 2);
        fake.latched.clear();
        fake.current = None;
        assert_eq!(
            core.resume(&mut fake),
            Ok(Step::Await(Effect::NextStageInput))
        );
        assert_eq!(fake.current().kind, "add_request");
        assert_eq!(core.resume(&mut fake), Ok(Step::Await(Effect::Abort)));
        assert_eq!(core.deferred(), 0);
        assert_eq!(core.resume(&mut fake), Ok(Step::Await(Effect::Receive)));
    }

    #[test]
    fn shutdown_drops_deferred_messages_without_handling_them() {
        let mut fake = Fake {
            latched: vec!["p"],
            ..Fake::default()
        };
        fake.inbox = VecDeque::from([
            with_ids(
                MessageClass::AddCompanion,
                "add_companion_request",
                &["c", "p"],
            ),
            ids_of(MessageClass::Other, "abort", "c"),
            msg(MessageClass::Shutdown, "shutdown"),
        ]);
        assert_eq!(run(Mode::Turn, &mut fake), Ok(Outcome::Shutdown));
        assert_eq!(
            fake.log,
            [
                "ids",
                "defer c,p",
                "wait p",
                "ids",
                "defer c",
                "wait p",
                "ids",
                "log shutdown",
                "log dropped 2",
                "discard 2",
                "signal",
                "mark",
            ]
        );
    }

    #[test]
    fn latches_block_only_admissions_and_are_ignored_without_any() {
        let mut fake = Fake {
            latched: vec!["x"],
            ..Fake::default()
        };
        fake.inbox = VecDeque::from([
            ids_of(MessageClass::Other, "abort", "x"),
            ids_of(MessageClass::Other, "add_request", "z"),
            msg(MessageClass::Shutdown, "shutdown"),
        ]);
        assert_eq!(run(Mode::Turn, &mut fake), Ok(Outcome::Shutdown));
        assert_eq!(
            fake.log,
            [
                "ids",
                "Abort abort",
                "ids",
                "AddRequest add_request",
                "ids",
                "log shutdown",
                "signal",
                "mark",
            ]
        );
        let mut fake = Fake {
            inbox: VecDeque::from([
                ids_of(MessageClass::Other, "add_request", "x"),
                msg(MessageClass::Shutdown, "shutdown"),
            ]),
            ..Fake::default()
        };
        assert_eq!(run(Mode::Turn, &mut fake), Ok(Outcome::Shutdown));
        assert!(!fake.log.iter().any(|entry| entry == "ids"));
    }

    #[test]
    fn single_dispatch_never_defers() {
        let mut fake = Fake {
            latched: vec!["x"],
            ..Fake::default()
        };
        let message = ids_of(MessageClass::Other, "add_request", "x");
        assert_eq!(
            dispatch_one(Mode::Turn, &mut fake, message),
            (true, vec!["AddRequest".to_string()])
        );
    }
}
