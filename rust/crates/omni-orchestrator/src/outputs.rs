// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Stage output loop owned by the native control backend.
//!
//! [`OutputLoop`] sequences everything the Python orchestrator's
//! `_orchestration_loop` (legacy polling) and `_orchestration_loop_event_driven`
//! did between I/O calls: which replica is read next, when the loop goes idle
//! and how long it sleeps, how a stage output is processed, that routing
//! happens before raw terminals are finished, how a dead replica is recovered,
//! and whether a failure ends the loop quietly (shutdown) or is raised.
//!
//! In event mode the loop also schedules the event source: after each single
//! wait it reads the readiness flags (shutdown, membership wake-up, timeout,
//! ready item) and decides whether to stop, reconcile the replica readers,
//! go idle or dispatch, and it computes each reconcile [`Plan`] from a
//! [`Topology`] snapshot.
//!
//! The loop never performs I/O. Each [`OutputLoop::resume`] call consumes the
//! [`Reply`] to the previous [`Effect`] and returns the next [`Step`]. Stage
//! payloads, request-id sets and errors are opaque tokens `P` that the loop
//! only holds and hands back.

use std::collections::HashSet;

use thiserror::Error;

pub type StageId = usize;
pub type ReplicaId = i64;

/// Timeout of one legacy LLM replica poll.
pub const POLL_TIMEOUT_S: f64 = 0.001;
/// Legacy sleep after a cycle in which no replica produced routed output.
pub const IDLE_SLEEP_S: f64 = 0.001;
/// Interval of the scheduled reader reconcile in event mode.
pub const RECONCILE_INTERVAL_S: f64 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Poll,
    Events,
}

/// Processed outputs of one stage read.
#[derive(Debug, PartialEq)]
pub enum Outputs<'a, P> {
    /// The processed LLM output list.
    Batch(&'a P),
    /// A single diffusion output, routed as a one-element list.
    One(&'a P),
}

/// One I/O request. Payload references point into the loop's own state.
#[derive(Debug, PartialEq)]
pub enum Effect<'a, P> {
    /// Whether the event-driven source is enabled: [`Reply::Flag`].
    SelectMode,
    /// [`Reply::Flag`].
    CheckShutdown,
    /// [`Reply::Count`].
    CountStages,
    /// Replicas currently available on `stage`: [`Reply::Replicas`].
    ListReplicas { stage: StageId },
    /// [`Reply::Flag`].
    IsDiffusion { stage: StageId },
    /// [`Reply::Output`] or [`Reply::Fault`].
    PollDiffusion { stage: StageId, replica: ReplicaId },
    /// [`Reply::Output`] or [`Reply::Fault`].
    PollLlm {
        stage: StageId,
        replica: ReplicaId,
        timeout_s: f64,
    },
    /// Consume the output if it only carries metrics: [`Reply::Flag`] or [`Reply::Fault`].
    Absorb {
        stage: StageId,
        replica: ReplicaId,
        output: &'a P,
    },
    /// Whether the diffusion output only marks a request start: [`Reply::Flag`] or [`Reply::Fault`].
    Started { output: &'a P },
    /// [`Reply::Output`] with a value, or [`Reply::Fault`].
    ProcessDiffusion { stage: StageId, output: &'a P },
    /// [`Reply::Processed`] or [`Reply::Fault`].
    ProcessLlm {
        stage: StageId,
        replica: ReplicaId,
        raw: &'a P,
    },
    /// Start the event source: [`Reply::Clock`] with the current monotonic time.
    OpenSource,
    /// Snapshot stages and running readers: [`Reply::Topology`].
    Survey,
    /// Retire and start readers and pollers as planned; `announce` marks the
    /// first reconcile. [`Reply::Done`].
    Reconcile { plan: &'a Plan, announce: bool },
    /// One wait for a ready item, shutdown or a membership wake-up, bounded by
    /// the monotonic `deadline`: [`Reply::Woke`].
    Wait { deadline: f64 },
    /// Whether the replica is still live: [`Reply::Flag`].
    IsLive { stage: StageId, replica: ReplicaId },
    /// Evict the replica and fail its requests: [`Reply::Done`].
    Recover {
        stage: StageId,
        replica: ReplicaId,
        error: &'a P,
    },
    /// Log a failure about to be raised: [`Reply::Done`].
    Report {
        stage: StageId,
        replica: ReplicaId,
        error: &'a P,
        reader: bool,
    },
    /// Record dispatch residence of an event: [`Reply::Done`].
    Record {
        stage: StageId,
        outputs: Outputs<'a, P>,
        wait_ms: f64,
        terminals: Option<&'a P>,
    },
    /// Route processed outputs: [`Reply::Done`].
    Route {
        stage: StageId,
        replica: ReplicaId,
        outputs: Outputs<'a, P>,
    },
    /// Finish raw terminals left without a processed output: [`Reply::Done`].
    Finish {
        stage: StageId,
        replica: ReplicaId,
        terminals: Option<&'a P>,
    },
    /// [`Reply::Done`].
    NoteLoop { idle: bool },
    /// [`Reply::Done`].
    Sleep { seconds: f64 },
}

#[derive(Debug, PartialEq)]
pub enum Reply<P> {
    /// The first reply; nothing was requested yet.
    Start,
    Done,
    Flag(bool),
    Count(usize),
    Replicas(Vec<ReplicaId>),
    Output(Option<P>),
    Processed {
        outputs: P,
        terminals: P,
    },
    /// A recoverable failure of a stage read or processing step.
    Fault {
        error: P,
        dead: bool,
    },
    Clock(f64),
    Topology(Topology),
    Woke(Wake<P>),
}

/// Readiness reported by one [`Effect::Wait`].
#[derive(Debug, PartialEq)]
pub struct Wake<P> {
    /// Monotonic time after the wait.
    pub now: f64,
    pub shutdown: bool,
    /// A membership change asked for a reconcile.
    pub reconcile: bool,
    pub event: Option<SourceEvent<P>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageKind {
    /// No live replica yet.
    Pending,
    Llm,
    Diffusion,
}

/// One stage of a [`Topology`]; `replicas` lists the available LLM replicas
/// with the identity of their client, if any.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageView {
    pub kind: StageKind,
    pub replicas: Vec<(ReplicaId, Option<u64>)>,
}

/// A running LLM replica reader and the client identity it reads from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReaderView {
    pub stage: StageId,
    pub replica: ReplicaId,
    pub client: u64,
    pub done: bool,
}

/// Stages (indexed by stage id), readers and diffusion pollers `(stage, done)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Topology {
    pub stages: Vec<StageView>,
    pub readers: Vec<ReaderView>,
    pub pollers: Vec<(StageId, bool)>,
}

/// Reader changes, applied retirements first.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    pub retire_readers: Vec<(StageId, ReplicaId)>,
    pub start_readers: Vec<(StageId, ReplicaId)>,
    pub retire_pollers: Vec<StageId>,
    pub start_pollers: Vec<StageId>,
}

impl Plan {
    /// Keep one reader per available LLM replica with a client and one poller
    /// per diffusion stage. A reader that ended is left alone until its queued
    /// failure is handled; a reader of a swapped client is replaced; readers and
    /// pollers of anything no longer available are retired.
    pub fn for_topology(topology: &Topology) -> Self {
        let mut plan = Plan::default();
        let mut live = HashSet::new();
        let mut live_pools = HashSet::new();
        for (stage, view) in topology.stages.iter().enumerate() {
            match view.kind {
                StageKind::Pending => {}
                StageKind::Diffusion => {
                    live_pools.insert(stage);
                    let running = topology
                        .pollers
                        .iter()
                        .any(|&(id, done)| id == stage && !done);
                    if !running {
                        plan.start_pollers.push(stage);
                    }
                }
                StageKind::Llm => {
                    for &(replica, client) in &view.replicas {
                        let Some(client) = client else { continue };
                        live.insert((stage, replica));
                        let reader = topology
                            .readers
                            .iter()
                            .find(|r| r.stage == stage && r.replica == replica);
                        match reader {
                            None => plan.start_readers.push((stage, replica)),
                            Some(r) if r.done || r.client == client => {}
                            Some(_) => {
                                plan.retire_readers.push((stage, replica));
                                plan.start_readers.push((stage, replica));
                            }
                        }
                    }
                }
            }
        }
        for r in &topology.readers {
            if !live.contains(&(r.stage, r.replica)) {
                plan.retire_readers.push((r.stage, r.replica));
            }
        }
        for &(stage, _) in &topology.pollers {
            if !live_pools.contains(&stage) {
                plan.retire_pollers.push(stage);
            }
        }
        plan
    }
}

#[derive(Debug, PartialEq)]
pub enum SourceEvent<P> {
    Llm {
        stage: StageId,
        replica: ReplicaId,
        raw: P,
        wait_ms: f64,
    },
    Diffusion {
        stage: StageId,
        replica: ReplicaId,
        output: P,
        wait_ms: f64,
    },
    /// A reader failed; `replica` is negative when no replica is to blame.
    Failed {
        stage: StageId,
        replica: ReplicaId,
        error: P,
        dead: bool,
    },
}

#[derive(Debug, PartialEq)]
pub enum Step<'a, P> {
    Effect(Effect<'a, P>),
    /// The loop ended because of shutdown.
    Finished,
    /// The loop ended with this error, which must be raised.
    Raise(&'a P),
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum OutputError {
    #[error("output loop already ended")]
    Ended,
    #[error("output loop awaiting {expected} got {got} reply")]
    Unexpected {
        expected: &'static str,
        got: &'static str,
    },
}

#[derive(Debug)]
enum Wait<P> {
    Start,
    Mode,
    CycleShutdown,
    StageCount,
    Replicas,
    ReplicaShutdown,
    Kind,
    Polling { diffusion: bool },
    Absorbing { output: P },
    Starting { output: P },
    ProcessingDiffusion { output: P },
    ProcessingLlm { raw: P },
    Recording { batch: Batch<P> },
    Routing { batch: Batch<P> },
    Finishing { terminals: Option<P> },
    Noting { idle: bool },
    Sleeping { idle: bool },
    Opening,
    Surveying { then: Then<P> },
    Reconciling { plan: Plan, then: Then<P> },
    Waiting,
    Live { error: P },
    Recovering { error: P },
    FaultShutdown { error: P, reader: bool },
    Reporting { error: P, reader: bool },
    Failed { error: P },
    Ended,
}

#[derive(Debug)]
enum Then<P> {
    Wait,
    Idle,
    Dispatch(SourceEvent<P>),
}

#[derive(Debug)]
enum Batch<P> {
    Llm { outputs: P, terminals: P },
    Diffusion { output: P },
}

impl<P> Batch<P> {
    fn outputs(&self) -> Outputs<'_, P> {
        match self {
            Batch::Llm { outputs, .. } => Outputs::Batch(outputs),
            Batch::Diffusion { output } => Outputs::One(output),
        }
    }

    fn terminals(&self) -> Option<&P> {
        match self {
            Batch::Llm { terminals, .. } => Some(terminals),
            Batch::Diffusion { .. } => None,
        }
    }

    fn into_terminals(self) -> Option<P> {
        match self {
            Batch::Llm { terminals, .. } => Some(terminals),
            Batch::Diffusion { .. } => None,
        }
    }
}

impl<P> Wait<P> {
    fn name(&self) -> &'static str {
        match self {
            Wait::Start => "start",
            Wait::Mode => "mode",
            Wait::CycleShutdown | Wait::ReplicaShutdown | Wait::FaultShutdown { .. } => "shutdown",
            Wait::StageCount => "stage count",
            Wait::Replicas => "replicas",
            Wait::Kind => "stage kind",
            Wait::Polling { .. } => "poll",
            Wait::Absorbing { .. } => "absorb",
            Wait::Starting { .. } => "started",
            Wait::ProcessingDiffusion { .. } | Wait::ProcessingLlm { .. } => "process",
            Wait::Recording { .. } => "record",
            Wait::Routing { .. } => "route",
            Wait::Finishing { .. } => "finish",
            Wait::Noting { .. } => "note",
            Wait::Sleeping { .. } => "sleep",
            Wait::Opening => "clock",
            Wait::Surveying { .. } => "topology",
            Wait::Reconciling { .. } => "reconcile",
            Wait::Waiting => "wake",
            Wait::Live { .. } => "liveness",
            Wait::Recovering { .. } => "recover",
            Wait::Reporting { .. } => "report",
            Wait::Failed { .. } | Wait::Ended => "nothing",
        }
    }

    fn fallible(&self) -> bool {
        matches!(
            self,
            Wait::Polling { .. }
                | Wait::Absorbing { .. }
                | Wait::Starting { .. }
                | Wait::ProcessingDiffusion { .. }
                | Wait::ProcessingLlm { .. }
        )
    }
}

impl<P> Reply<P> {
    fn name(&self) -> &'static str {
        match self {
            Reply::Start => "start",
            Reply::Done => "done",
            Reply::Flag(_) => "flag",
            Reply::Count(_) => "count",
            Reply::Replicas(_) => "replicas",
            Reply::Output(_) => "output",
            Reply::Processed { .. } => "processed",
            Reply::Fault { .. } => "fault",
            Reply::Clock(_) => "clock",
            Reply::Topology(_) => "topology",
            Reply::Woke(_) => "wake",
        }
    }
}

/// Sequencer of one orchestrator output loop, in either mode.
#[derive(Debug)]
pub struct OutputLoop<P> {
    wait: Wait<P>,
    mode: Mode,
    stage: StageId,
    replica: ReplicaId,
    wait_ms: f64,
    stage_count: usize,
    replicas: Vec<ReplicaId>,
    cursor: usize,
    idle: bool,
    deadline: f64,
    announced: bool,
}

impl<P> Default for OutputLoop<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P> OutputLoop<P> {
    pub fn new() -> Self {
        Self {
            wait: Wait::Start,
            mode: Mode::Poll,
            stage: 0,
            replica: 0,
            wait_ms: 0.0,
            stage_count: 0,
            replicas: Vec::new(),
            cursor: 0,
            idle: true,
            deadline: 0.0,
            announced: false,
        }
    }

    /// The mode chosen by the first [`Effect::SelectMode`] reply.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn is_over(&self) -> bool {
        matches!(self.wait, Wait::Failed { .. } | Wait::Ended)
    }

    /// Apply the reply to the pending effect and return the next step.
    ///
    /// A reply that does not answer the pending effect ends the loop.
    pub fn resume(&mut self, reply: Reply<P>) -> Result<Step<'_, P>, OutputError> {
        let wait = std::mem::replace(&mut self.wait, Wait::Ended);
        self.wait = self.transition(wait, reply)?;
        Ok(self.step())
    }

    fn transition(&mut self, wait: Wait<P>, reply: Reply<P>) -> Result<Wait<P>, OutputError> {
        if let Reply::Fault { error, dead } = reply {
            if wait.fallible() {
                return Ok(self.fault(error, dead));
            }
            return Err(unexpected(&wait, "fault"));
        }
        Ok(match (wait, reply) {
            (Wait::Start, Reply::Start) => Wait::Mode,
            (Wait::Mode, Reply::Flag(events)) => {
                if events {
                    self.mode = Mode::Events;
                    Wait::Opening
                } else {
                    self.mode = Mode::Poll;
                    Wait::CycleShutdown
                }
            }
            (Wait::CycleShutdown, Reply::Flag(shutdown)) => {
                if shutdown {
                    Wait::Ended
                } else if self.mode == Mode::Events {
                    Wait::Waiting
                } else {
                    self.idle = true;
                    Wait::StageCount
                }
            }
            (Wait::StageCount, Reply::Count(count)) => {
                self.stage_count = count;
                self.stage = 0;
                if count == 0 {
                    Wait::Noting { idle: self.idle }
                } else {
                    Wait::Replicas
                }
            }
            (Wait::Replicas, Reply::Replicas(replicas)) => {
                self.replicas = replicas;
                self.cursor = 0;
                self.next_replica()
            }
            (Wait::ReplicaShutdown, Reply::Flag(shutdown)) => {
                if shutdown {
                    Wait::Ended
                } else {
                    self.replica = self.replicas[self.cursor];
                    self.cursor += 1;
                    Wait::Kind
                }
            }
            (Wait::Kind, Reply::Flag(diffusion)) => Wait::Polling { diffusion },
            (Wait::Polling { .. }, Reply::Output(None)) => self.next_replica(),
            (Wait::Polling { diffusion: true }, Reply::Output(Some(output))) => {
                Wait::Absorbing { output }
            }
            (Wait::Polling { diffusion: false }, Reply::Output(Some(raw))) => {
                Wait::ProcessingLlm { raw }
            }
            (Wait::Absorbing { .. }, Reply::Flag(true)) => self.handled(),
            (Wait::Absorbing { output }, Reply::Flag(false)) => Wait::Starting { output },
            (Wait::Starting { output }, Reply::Flag(true)) => {
                self.processed(Batch::Diffusion { output })
            }
            (Wait::Starting { output }, Reply::Flag(false)) => Wait::ProcessingDiffusion { output },
            (Wait::ProcessingDiffusion { .. }, Reply::Output(None)) => self.handled(),
            (Wait::ProcessingDiffusion { .. }, Reply::Output(Some(output))) => {
                self.processed(Batch::Diffusion { output })
            }
            (Wait::ProcessingLlm { .. }, Reply::Processed { outputs, terminals }) => {
                self.processed(Batch::Llm { outputs, terminals })
            }
            (Wait::Recording { batch }, Reply::Done) => Wait::Routing { batch },
            (Wait::Routing { batch }, Reply::Done) => Wait::Finishing {
                terminals: batch.into_terminals(),
            },
            (Wait::Finishing { .. }, Reply::Done) => self.handled(),
            (Wait::Noting { idle }, Reply::Done) => match self.mode {
                Mode::Poll => Wait::Sleeping { idle },
                Mode::Events => Wait::CycleShutdown,
            },
            (Wait::Sleeping { .. }, Reply::Done) => Wait::CycleShutdown,
            (Wait::Opening, Reply::Clock(now)) => {
                self.deadline = now + RECONCILE_INTERVAL_S;
                Wait::Surveying { then: Then::Wait }
            }
            (Wait::Surveying { then }, Reply::Topology(topology)) => Wait::Reconciling {
                plan: Plan::for_topology(&topology),
                then,
            },
            (Wait::Reconciling { then, .. }, Reply::Done) => {
                self.announced = true;
                self.then(then)
            }
            (Wait::Waiting, Reply::Woke(wake)) => self.woke(wake),
            (Wait::Live { error }, Reply::Flag(true)) => Wait::Recovering { error },
            (Wait::Live { .. }, Reply::Flag(false)) => Wait::Surveying { then: Then::Wait },
            (Wait::Recovering { .. }, Reply::Done) => match self.mode {
                Mode::Poll => self.next_replica(),
                Mode::Events => Wait::Surveying { then: Then::Wait },
            },
            (Wait::FaultShutdown { error, reader }, Reply::Flag(shutdown)) => {
                if shutdown {
                    Wait::Ended
                } else {
                    Wait::Reporting { error, reader }
                }
            }
            (Wait::Reporting { error, .. }, Reply::Done) => Wait::Failed { error },
            (Wait::Failed { .. } | Wait::Ended, _) => return Err(OutputError::Ended),
            (wait, reply) => return Err(unexpected(&wait, reply.name())),
        })
    }

    fn step(&self) -> Step<'_, P> {
        let (stage, replica) = (self.stage, self.replica);
        Step::Effect(match &self.wait {
            Wait::Start | Wait::Ended => return Step::Finished,
            Wait::Failed { error } => return Step::Raise(error),
            Wait::Mode => Effect::SelectMode,
            Wait::CycleShutdown | Wait::ReplicaShutdown | Wait::FaultShutdown { .. } => {
                Effect::CheckShutdown
            }
            Wait::StageCount => Effect::CountStages,
            Wait::Replicas => Effect::ListReplicas { stage },
            Wait::Kind => Effect::IsDiffusion { stage },
            Wait::Polling { diffusion: true } => Effect::PollDiffusion { stage, replica },
            Wait::Polling { diffusion: false } => Effect::PollLlm {
                stage,
                replica,
                timeout_s: POLL_TIMEOUT_S,
            },
            Wait::Absorbing { output } => Effect::Absorb {
                stage,
                replica,
                output,
            },
            Wait::Starting { output } => Effect::Started { output },
            Wait::ProcessingDiffusion { output } => Effect::ProcessDiffusion { stage, output },
            Wait::ProcessingLlm { raw } => Effect::ProcessLlm {
                stage,
                replica,
                raw,
            },
            Wait::Recording { batch } => Effect::Record {
                stage,
                outputs: batch.outputs(),
                wait_ms: self.wait_ms,
                terminals: batch.terminals(),
            },
            Wait::Routing { batch } => Effect::Route {
                stage,
                replica,
                outputs: batch.outputs(),
            },
            Wait::Finishing { terminals } => Effect::Finish {
                stage,
                replica,
                terminals: terminals.as_ref(),
            },
            Wait::Noting { idle } => Effect::NoteLoop { idle: *idle },
            Wait::Sleeping { idle } => Effect::Sleep {
                seconds: if *idle { IDLE_SLEEP_S } else { 0.0 },
            },
            Wait::Opening => Effect::OpenSource,
            Wait::Surveying { .. } => Effect::Survey,
            Wait::Reconciling { plan, .. } => Effect::Reconcile {
                plan,
                announce: !self.announced,
            },
            Wait::Waiting => Effect::Wait {
                deadline: self.deadline,
            },
            Wait::Live { .. } => Effect::IsLive { stage, replica },
            Wait::Recovering { error } => Effect::Recover {
                stage,
                replica,
                error,
            },
            Wait::Reporting { error, reader } => Effect::Report {
                stage,
                replica,
                error,
                reader: *reader,
            },
        })
    }

    fn next_replica(&mut self) -> Wait<P> {
        if self.cursor < self.replicas.len() {
            return Wait::ReplicaShutdown;
        }
        if self.stage + 1 < self.stage_count {
            self.stage += 1;
            return Wait::Replicas;
        }
        Wait::Noting { idle: self.idle }
    }

    fn handled(&mut self) -> Wait<P> {
        match self.mode {
            Mode::Poll => {
                self.idle = false;
                self.next_replica()
            }
            Mode::Events => Wait::Noting { idle: false },
        }
    }

    fn processed(&mut self, batch: Batch<P>) -> Wait<P> {
        match self.mode {
            Mode::Poll => Wait::Routing { batch },
            Mode::Events => Wait::Recording { batch },
        }
    }

    fn fault(&mut self, error: P, dead: bool) -> Wait<P> {
        match (dead, self.mode) {
            (true, Mode::Poll) => Wait::Recovering { error },
            (true, Mode::Events) => Wait::Live { error },
            (false, _) => Wait::FaultShutdown {
                error,
                reader: false,
            },
        }
    }

    fn woke(&mut self, wake: Wake<P>) -> Wait<P> {
        if wake.shutdown {
            return Wait::Ended;
        }
        let then = match wake.event {
            Some(event) => Then::Dispatch(event),
            None if wake.reconcile => Then::Wait,
            None => Then::Idle,
        };
        if wake.reconcile || wake.now >= self.deadline {
            self.deadline = wake.now + RECONCILE_INTERVAL_S;
            return Wait::Surveying { then };
        }
        self.then(then)
    }

    fn then(&mut self, then: Then<P>) -> Wait<P> {
        match then {
            Then::Wait => Wait::CycleShutdown,
            Then::Idle => Wait::Noting { idle: true },
            Then::Dispatch(event) => self.dispatch(event),
        }
    }

    fn dispatch(&mut self, event: SourceEvent<P>) -> Wait<P> {
        match event {
            SourceEvent::Llm {
                stage,
                replica,
                raw,
                wait_ms,
            } => {
                self.at(stage, replica, wait_ms);
                Wait::ProcessingLlm { raw }
            }
            SourceEvent::Diffusion {
                stage,
                replica,
                output,
                wait_ms,
            } => {
                self.at(stage, replica, wait_ms);
                Wait::Absorbing { output }
            }
            SourceEvent::Failed {
                stage,
                replica,
                error,
                dead,
            } => {
                self.at(stage, replica, 0.0);
                if dead && replica >= 0 {
                    Wait::Live { error }
                } else {
                    Wait::FaultShutdown {
                        error,
                        reader: true,
                    }
                }
            }
        }
    }

    fn at(&mut self, stage: StageId, replica: ReplicaId, wait_ms: f64) {
        self.stage = stage;
        self.replica = replica;
        self.wait_ms = wait_ms;
    }
}

fn unexpected<P>(wait: &Wait<P>, got: &'static str) -> OutputError {
    OutputError::Unexpected {
        expected: wait.name(),
        got,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, VecDeque};

    enum Item {
        Out(&'static str),
        Dead,
        Boom,
    }

    #[derive(Default)]
    struct Sim {
        events_mode: bool,
        stages: Vec<(bool, Vec<ReplicaId>)>,
        queues: HashMap<(StageId, ReplicaId), VecDeque<Item>>,
        wakes: VecDeque<Wake<String>>,
        topology: Topology,
        live: Vec<(StageId, ReplicaId)>,
        shutdown: bool,
        shutdown_after_sleeps: usize,
        shutdown_on_route: bool,
        shutdown_on_fault: bool,
        sleeps: usize,
        log: Vec<String>,
    }

    impl Sim {
        fn poll(stages: Vec<(bool, Vec<ReplicaId>)>, sleeps: usize) -> Self {
            Self {
                stages,
                shutdown_after_sleeps: sleeps,
                ..Self::default()
            }
        }

        fn events(wakes: Vec<Wake<String>>) -> Self {
            Self {
                events_mode: true,
                wakes: wakes.into(),
                ..Self::default()
            }
        }

        fn queue(mut self, stage: StageId, replica: ReplicaId, items: Vec<Item>) -> Self {
            self.queues.insert((stage, replica), items.into());
            self
        }

        fn fault(&mut self, error: &str, dead: bool) -> Reply<String> {
            if self.shutdown_on_fault {
                self.shutdown = true;
            }
            Reply::Fault {
                error: error.into(),
                dead,
            }
        }

        fn perform(&mut self, effect: Effect<'_, String>) -> Reply<String> {
            let (entry, reply) = match effect {
                Effect::SelectMode => ("mode".into(), Reply::Flag(self.events_mode)),
                Effect::CheckShutdown => ("shutdown?".into(), Reply::Flag(self.shutdown)),
                Effect::CountStages => ("stages".into(), Reply::Count(self.stages.len())),
                Effect::ListReplicas { stage } => (
                    format!("replicas {stage}"),
                    Reply::Replicas(self.stages[stage].1.clone()),
                ),
                Effect::IsDiffusion { stage } => {
                    (format!("kind {stage}"), Reply::Flag(self.stages[stage].0))
                }
                Effect::PollDiffusion { stage, replica }
                | Effect::PollLlm { stage, replica, .. } => {
                    let label = format!("poll {stage}/{replica}");
                    let item = self
                        .queues
                        .get_mut(&(stage, replica))
                        .and_then(VecDeque::pop_front);
                    let reply = match item {
                        None => Reply::Output(None),
                        Some(Item::Out(token)) => Reply::Output(Some(token.into())),
                        Some(Item::Dead) => self.fault("dead", true),
                        Some(Item::Boom) => self.fault("boom", false),
                    };
                    (label, reply)
                }
                Effect::Absorb { output, .. } => (
                    format!("absorb {output}"),
                    Reply::Flag(output.starts_with("metrics")),
                ),
                Effect::Started { output } => (
                    format!("started? {output}"),
                    Reply::Flag(output.starts_with("started")),
                ),
                Effect::ProcessDiffusion { stage, output } => (
                    format!("process {stage} {output}"),
                    Reply::Output(Some(format!("p:{output}"))),
                ),
                Effect::ProcessLlm {
                    stage,
                    replica,
                    raw,
                } => {
                    let label = format!("process {stage}/{replica} {raw}");
                    let reply = match raw.as_str() {
                        "dead" => self.fault("dead", true),
                        "boom" => self.fault("boom", false),
                        _ => Reply::Processed {
                            outputs: format!("p:{raw}"),
                            terminals: format!("t:{raw}"),
                        },
                    };
                    (label, reply)
                }
                Effect::OpenSource => ("open".into(), Reply::Clock(10.0)),
                Effect::Survey => ("survey".into(), Reply::Topology(self.topology.clone())),
                Effect::Reconcile { announce, .. } => {
                    (format!("reconcile announce={announce}"), Reply::Done)
                }
                Effect::Wait { deadline } => {
                    let wake = self.wakes.pop_front().unwrap_or(Wake {
                        now: deadline,
                        shutdown: true,
                        reconcile: false,
                        event: None,
                    });
                    (format!("wait {deadline}"), Reply::Woke(wake))
                }
                Effect::IsLive { stage, replica } => (
                    format!("live? {stage}/{replica}"),
                    Reply::Flag(self.live.contains(&(stage, replica))),
                ),
                Effect::Recover {
                    stage,
                    replica,
                    error,
                } => {
                    self.live.retain(|slot| *slot != (stage, replica));
                    (format!("recover {stage}/{replica} {error}"), Reply::Done)
                }
                Effect::Report {
                    stage,
                    replica,
                    error,
                    reader,
                } => (
                    format!("report {stage}/{replica} {error} reader={reader}"),
                    Reply::Done,
                ),
                Effect::Record {
                    stage,
                    outputs,
                    wait_ms,
                    terminals,
                } => (
                    format!(
                        "record {stage} {} {wait_ms} {}",
                        shown(outputs),
                        terminals.map_or("-", String::as_str)
                    ),
                    Reply::Done,
                ),
                Effect::Route {
                    stage,
                    replica,
                    outputs,
                } => {
                    if self.shutdown_on_route {
                        self.shutdown = true;
                    }
                    (
                        format!("route {stage}/{replica} {}", shown(outputs)),
                        Reply::Done,
                    )
                }
                Effect::Finish {
                    stage,
                    replica,
                    terminals,
                } => (
                    format!(
                        "finish {stage}/{replica} {}",
                        terminals.map_or("-", String::as_str)
                    ),
                    Reply::Done,
                ),
                Effect::NoteLoop { idle } => (format!("note idle={idle}"), Reply::Done),
                Effect::Sleep { seconds } => {
                    self.sleeps += 1;
                    if self.sleeps >= self.shutdown_after_sleeps {
                        self.shutdown = true;
                    }
                    (format!("sleep {seconds}"), Reply::Done)
                }
            };
            self.log.push(entry);
            reply
        }

        fn run(&mut self) -> (OutputLoop<String>, Result<(), String>) {
            let mut lp = OutputLoop::<String>::new();
            let mut reply = Reply::Start;
            let outcome = loop {
                match lp.resume(reply).expect("protocol") {
                    Step::Finished => break Ok(()),
                    Step::Raise(error) => break Err(error.clone()),
                    Step::Effect(effect) => reply = self.perform(effect),
                }
            };
            (lp, outcome)
        }
    }

    fn shown(outputs: Outputs<'_, String>) -> String {
        match outputs {
            Outputs::Batch(batch) => batch.clone(),
            Outputs::One(output) => format!("[{output}]"),
        }
    }

    fn effects(log: &[String]) -> Vec<&str> {
        log.iter()
            .map(String::as_str)
            .filter(|e| *e != "shutdown?")
            .collect()
    }

    fn llm(stage: StageId, replica: ReplicaId, raw: &str, wait_ms: f64) -> SourceEvent<String> {
        SourceEvent::Llm {
            stage,
            replica,
            raw: raw.into(),
            wait_ms,
        }
    }

    fn ready(now: f64, event: SourceEvent<String>) -> Wake<String> {
        Wake {
            now,
            shutdown: false,
            reconcile: false,
            event: Some(event),
        }
    }

    fn item(event: SourceEvent<String>) -> Wake<String> {
        ready(10.0, event)
    }

    fn quiet(now: f64, reconcile: bool) -> Wake<String> {
        Wake {
            now,
            shutdown: false,
            reconcile,
            event: None,
        }
    }

    const OPENED: [&str; 5] = [
        "mode",
        "open",
        "survey",
        "reconcile announce=true",
        "wait 10.5",
    ];

    fn failed(stage: StageId, replica: ReplicaId, dead: bool) -> SourceEvent<String> {
        SourceEvent::Failed {
            stage,
            replica,
            error: "err".into(),
            dead,
        }
    }

    #[test]
    fn poll_routes_before_finishing_and_paces_idle_cycles() {
        let mut sim = Sim::poll(vec![(false, vec![0, 1]), (true, vec![0])], 2).queue(
            0,
            1,
            vec![Item::Out("a")],
        );
        let (lp, outcome) = sim.run();
        assert_eq!(outcome, Ok(()));
        assert_eq!(lp.mode(), Mode::Poll);
        assert!(lp.is_over());
        let cycle = |busy: &[&'static str], idle: bool, sleep: &'static str| {
            let mut out = vec![
                "stages",
                "replicas 0",
                "kind 0",
                "poll 0/0",
                "kind 0",
                "poll 0/1",
            ];
            out.extend_from_slice(busy);
            out.extend(["replicas 1", "kind 1", "poll 1/0"]);
            out.push(if idle {
                "note idle=true"
            } else {
                "note idle=false"
            });
            out.push(sleep);
            out
        };
        let mut expected = vec!["mode"];
        expected.extend(cycle(
            &["process 0/1 a", "route 0/1 p:a", "finish 0/1 t:a"],
            false,
            "sleep 0",
        ));
        expected.extend(cycle(&[], true, "sleep 0.001"));
        assert_eq!(effects(&sim.log), expected);
        let checks = sim.log.iter().filter(|e| *e == "shutdown?").count();
        assert_eq!(checks, 2 * 3 + 2 + 1);
    }

    #[test]
    fn poll_checks_shutdown_before_every_replica() {
        let mut sim =
            Sim::poll(vec![(false, vec![0, 1])], usize::MAX).queue(0, 0, vec![Item::Out("a")]);
        sim.shutdown_on_route = true;
        let (_, outcome) = sim.run();
        assert_eq!(outcome, Ok(()));
        let tail: Vec<&str> = sim.log.iter().rev().take(3).map(String::as_str).collect();
        assert_eq!(tail, ["shutdown?", "finish 0/0 t:a", "route 0/0 p:a"]);
        assert!(!sim.log.iter().any(|e| e == "poll 0/1"));
    }

    #[test]
    fn poll_recovers_dead_replica_without_marking_activity() {
        let mut sim = Sim::poll(vec![(false, vec![0, 1]), (true, vec![2])], 1)
            .queue(0, 0, vec![Item::Dead])
            .queue(1, 2, vec![Item::Dead]);
        let (_, outcome) = sim.run();
        assert_eq!(outcome, Ok(()));
        assert_eq!(
            effects(&sim.log),
            [
                "mode",
                "stages",
                "replicas 0",
                "kind 0",
                "poll 0/0",
                "recover 0/0 dead",
                "kind 0",
                "poll 0/1",
                "replicas 1",
                "kind 1",
                "poll 1/2",
                "recover 1/2 dead",
                "note idle=true",
                "sleep 0.001",
            ]
        );
    }

    #[test]
    fn poll_failure_is_raised_after_report_unless_shutting_down() {
        let mut sim = Sim::poll(vec![(false, vec![0])], usize::MAX).queue(0, 0, vec![Item::Boom]);
        let (mut lp, outcome) = sim.run();
        assert_eq!(outcome, Err("boom".into()));
        assert_eq!(
            &sim.log[sim.log.len() - 3..],
            ["poll 0/0", "shutdown?", "report 0/0 boom reader=false"]
        );
        assert!(lp.is_over());
        assert_eq!(lp.resume(Reply::Done).unwrap_err(), OutputError::Ended);

        let mut sim = Sim::poll(vec![(true, vec![0])], usize::MAX).queue(0, 0, vec![Item::Boom]);
        sim.shutdown_on_fault = true;
        let (_, outcome) = sim.run();
        assert_eq!(outcome, Ok(()));
        assert_eq!(sim.log.last().unwrap(), "shutdown?");
        assert!(!sim.log.iter().any(|e| e.starts_with("report")));
    }

    #[test]
    fn diffusion_metrics_and_start_markers_skip_routing_or_processing() {
        let mut sim = Sim::poll(vec![(true, vec![0])], 3).queue(
            0,
            0,
            vec![Item::Out("metrics"), Item::Out("started"), Item::Out("img")],
        );
        let (_, outcome) = sim.run();
        assert_eq!(outcome, Ok(()));
        let head = ["stages", "replicas 0", "kind 0", "poll 0/0"];
        let mut expected = vec!["mode"];
        expected.extend(head);
        expected.extend(["absorb metrics", "note idle=false", "sleep 0"]);
        expected.extend(head);
        expected.extend([
            "absorb started",
            "started? started",
            "route 0/0 [started]",
            "finish 0/0 -",
        ]);
        expected.extend(["note idle=false", "sleep 0"]);
        expected.extend(head);
        expected.extend([
            "absorb img",
            "started? img",
            "process 0 img",
            "route 0/0 [p:img]",
            "finish 0/0 -",
        ]);
        expected.extend(["note idle=false", "sleep 0"]);
        assert_eq!(effects(&sim.log), expected);
    }

    #[test]
    fn events_dispatch_in_source_order_without_polling() {
        let mut sim = Sim::events(vec![
            item(llm(0, 1, "a", 2.5)),
            quiet(10.25, false),
            item(SourceEvent::Diffusion {
                stage: 1,
                replica: 0,
                output: "img".into(),
                wait_ms: 1.0,
            }),
            item(SourceEvent::Diffusion {
                stage: 1,
                replica: 0,
                output: "metrics".into(),
                wait_ms: 0.0,
            }),
        ]);
        let (lp, outcome) = sim.run();
        assert_eq!(outcome, Ok(()));
        assert_eq!(lp.mode(), Mode::Events);
        assert_eq!(effects(&sim.log)[..5], OPENED);
        assert_eq!(
            effects(&sim.log)[5..],
            [
                "process 0/1 a",
                "record 0 p:a 2.5 t:a",
                "route 0/1 p:a",
                "finish 0/1 t:a",
                "note idle=false",
                "wait 10.5",
                "note idle=true",
                "wait 10.5",
                "absorb img",
                "started? img",
                "process 1 img",
                "record 1 [p:img] 1 -",
                "route 1/0 [p:img]",
                "finish 1/0 -",
                "note idle=false",
                "wait 10.5",
                "absorb metrics",
                "note idle=false",
                "wait 10.5",
            ]
        );
    }

    #[test]
    fn events_reconcile_on_wake_up_and_schedule_even_under_traffic() {
        let mut sim = Sim::events(vec![
            quiet(10.25, true),
            ready(10.5, llm(0, 0, "a", 0.0)),
            ready(11.0, llm(0, 0, "b", 0.0)),
            quiet(12.0, false),
            Wake {
                now: 12.25,
                shutdown: false,
                reconcile: true,
                event: Some(llm(0, 0, "c", 0.0)),
            },
            Wake {
                now: 12.5,
                shutdown: true,
                reconcile: true,
                event: Some(llm(0, 0, "stale", 0.0)),
            },
        ]);
        let (_, outcome) = sim.run();
        assert_eq!(outcome, Ok(()));
        let handled = |raw: &'static str| {
            [
                format!("process 0/0 {raw}"),
                format!("record 0 p:{raw} 0 t:{raw}"),
                format!("route 0/0 p:{raw}"),
                format!("finish 0/0 t:{raw}"),
                "note idle=false".into(),
            ]
        };
        let mut expected: Vec<String> = OPENED.iter().map(|e| e.to_string()).collect();
        expected.extend(["survey", "reconcile announce=false", "wait 10.75"].map(String::from));
        expected.extend(handled("a"));
        expected.extend(["wait 10.75", "survey", "reconcile announce=false"].map(String::from));
        expected.extend(handled("b"));
        expected.extend(
            [
                "wait 11.5",
                "survey",
                "reconcile announce=false",
                "note idle=true",
                "wait 12.5",
                "survey",
                "reconcile announce=false",
            ]
            .map(String::from),
        );
        expected.extend(handled("c"));
        expected.push("wait 12.75".into());
        assert_eq!(effects(&sim.log), expected);
    }

    #[test]
    fn events_recover_live_dead_replicas_once_and_reconcile() {
        let mut sim = Sim::events(vec![
            item(failed(0, 1, true)),
            item(failed(0, 1, true)),
            item(llm(0, 2, "dead", 0.0)),
        ]);
        sim.live = vec![(0, 1), (0, 2)];
        let (_, outcome) = sim.run();
        assert_eq!(outcome, Ok(()));
        assert_eq!(
            effects(&sim.log)[5..],
            [
                "live? 0/1",
                "recover 0/1 err",
                "survey",
                "reconcile announce=false",
                "wait 10.5",
                "live? 0/1",
                "survey",
                "reconcile announce=false",
                "wait 10.5",
                "process 0/2 dead",
                "live? 0/2",
                "recover 0/2 dead",
                "survey",
                "reconcile announce=false",
                "wait 10.5",
            ]
        );
        assert!(sim.live.is_empty());
    }

    #[test]
    fn events_unattributed_or_fatal_failures_raise_unless_shutting_down() {
        for (failure, report) in [
            (failed(1, -1, true), "report 1/-1 err reader=true"),
            (failed(0, 0, false), "report 0/0 err reader=true"),
        ] {
            let mut sim = Sim::events(vec![item(failure)]);
            sim.live = vec![(0, 0), (1, 0)];
            let (_, outcome) = sim.run();
            assert_eq!(outcome, Err("err".into()));
            assert_eq!(&sim.log[6..], ["shutdown?", report]);
        }
        let mut sim = Sim::events(vec![item(llm(0, 0, "boom", 0.0))]);
        sim.shutdown_on_fault = true;
        let (_, outcome) = sim.run();
        assert_eq!(outcome, Ok(()));
        assert_eq!(&sim.log[6..], ["process 0/0 boom", "shutdown?"]);
    }

    #[test]
    fn events_stop_on_shutdown_before_waiting() {
        let mut sim = Sim::events(vec![item(llm(0, 0, "a", 0.0))]);
        sim.shutdown_on_route = true;
        let (_, outcome) = sim.run();
        assert_eq!(outcome, Ok(()));
        assert_eq!(
            sim.log[sim.log.len() - 4..],
            [
                "route 0/0 p:a",
                "finish 0/0 t:a",
                "note idle=false",
                "shutdown?"
            ]
        );
    }

    #[test]
    fn plan_tracks_available_replicas_clients_and_diffusion_stages() {
        let reader = |replica, client, done| ReaderView {
            stage: 0,
            replica,
            client,
            done,
        };
        let topology = Topology {
            stages: vec![
                StageView {
                    kind: StageKind::Llm,
                    replicas: vec![
                        (0, Some(1)),
                        (1, Some(2)),
                        (2, None),
                        (4, Some(7)),
                        (5, Some(6)),
                    ],
                },
                StageView {
                    kind: StageKind::Pending,
                    replicas: vec![],
                },
                StageView {
                    kind: StageKind::Diffusion,
                    replicas: vec![],
                },
                StageView {
                    kind: StageKind::Diffusion,
                    replicas: vec![],
                },
            ],
            readers: vec![
                reader(0, 1, false),
                reader(1, 9, false),
                reader(3, 5, false),
                reader(2, 3, false),
                reader(4, 8, true),
            ],
            pollers: vec![(2, true), (3, false), (1, false)],
        };
        assert_eq!(
            Plan::for_topology(&topology),
            Plan {
                retire_readers: vec![(0, 1), (0, 3), (0, 2)],
                start_readers: vec![(0, 1), (0, 5)],
                retire_pollers: vec![1],
                start_pollers: vec![2],
            }
        );
        assert_eq!(Plan::for_topology(&Topology::default()), Plan::default());
    }

    #[test]
    fn replies_must_answer_the_pending_effect() {
        let mut lp = OutputLoop::<String>::new();
        assert_eq!(
            lp.resume(Reply::Done).unwrap_err(),
            OutputError::Unexpected {
                expected: "start",
                got: "done"
            }
        );
        assert!(lp.is_over());

        let mut lp = OutputLoop::<String>::new();
        assert_eq!(
            lp.resume(Reply::Start).unwrap(),
            Step::Effect(Effect::SelectMode)
        );
        assert_eq!(
            lp.resume(Reply::Flag(true)).unwrap(),
            Step::Effect(Effect::OpenSource)
        );
        assert_eq!(
            lp.resume(Reply::Clock(1.0)).unwrap(),
            Step::Effect(Effect::Survey)
        );
        assert_eq!(
            lp.resume(Reply::Topology(Topology::default())).unwrap(),
            Step::Effect(Effect::Reconcile {
                plan: &Plan::default(),
                announce: true
            })
        );
        assert_eq!(
            lp.resume(Reply::Done).unwrap(),
            Step::Effect(Effect::CheckShutdown)
        );
        assert_eq!(
            lp.resume(Reply::Flag(false)).unwrap(),
            Step::Effect(Effect::Wait { deadline: 1.5 })
        );
        let event = SourceEvent::Diffusion {
            stage: 0,
            replica: 0,
            output: "x".into(),
            wait_ms: 0.0,
        };
        lp.resume(Reply::Woke(ready(1.0, event))).unwrap();
        lp.resume(Reply::Flag(false)).unwrap();
        lp.resume(Reply::Flag(true)).unwrap();
        assert_eq!(
            lp.resume(Reply::Fault {
                error: "late".into(),
                dead: false
            })
            .unwrap_err(),
            OutputError::Unexpected {
                expected: "record",
                got: "fault"
            }
        );
        assert_eq!(lp.resume(Reply::Done).unwrap_err(), OutputError::Ended);
    }
}
