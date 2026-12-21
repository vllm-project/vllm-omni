// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Native orchestration without embedded Python: the request loop, the output
//! loop, the stage graph, duplex routing and the request registry drive a
//! scripted in-process stage transport through whole request lifecycles.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::convert::Infallible;

use omni_orchestrator::duplex::{self, InterceptDecision, StageOutputFacts};
use omni_orchestrator::graph::{
    self, Delivery, ForwardCheck, ForwardDecision, RawTerminalAction, RequestProgress, StageGraph,
    StageOutputEvent,
};
use omni_orchestrator::outputs::{self, OutputLoop, Outputs, ReplicaId, Reply, SourceEvent};
use omni_orchestrator::registry::{Owner, Registry, Submission};
use omni_orchestrator::requests::{
    self, LogRecord, MessageClass, MessageType, Mode, Outcome, RequestLoop, RequestPort,
};

const FINAL_OUTPUT: [bool; 3] = [false, true, true];
const SESSION: &str = "sess";
const SIDECAR: &str = "duplex-s.c2Vzcw.e.0.r.turn_controller";

fn data_plane(epoch: i64) -> String {
    format!("duplex-s.c2Vzcw.e.{epoch}.r.stage0")
}

#[derive(Debug, Clone, PartialEq)]
struct Out {
    submission: Submission,
    stage: i64,
    text: Option<String>,
    finished: bool,
    failed: bool,
}

impl Out {
    fn id(&self) -> &str {
        self.submission.request_id()
    }

    fn registration(&self) -> (String, u64) {
        let generation = self
            .submission
            .generation()
            .expect("issued to a registration");
        (self.id().to_owned(), generation)
    }
}

type Batch = Vec<Out>;

#[derive(Debug, Clone, Copy)]
enum Session {
    Open,
    Turn(i64),
    /// Next turn of the epoch's data-plane request under the same registration.
    Advance(i64),
    Cancel,
    Close,
}

#[derive(Debug, Clone)]
enum Msg {
    Add(&'static str, i64),
    Abort(&'static str),
    Session(Session),
    Shutdown,
}

#[derive(Default)]
struct Front {
    current: Option<Msg>,
    dispatched: Vec<Session>,
    shutdown: bool,
    clients_marked: bool,
    logs: Vec<LogRecord>,
}

impl RequestPort for Front {
    type Error = Infallible;

    fn abort_pending(&mut self) -> Result<bool, Infallible> {
        Ok(false) // The scripted transport aborts synchronously.
    }

    fn message_class(&mut self) -> Result<MessageClass, Infallible> {
        Ok(match self.current {
            Some(Msg::Shutdown) => MessageClass::Shutdown,
            _ => MessageClass::Other,
        })
    }

    fn message_type(&mut self) -> Result<MessageType, Infallible> {
        Ok(MessageType::from_field(match self.current {
            Some(Msg::Add(..)) => "add_request",
            Some(Msg::Abort(_)) => "abort",
            Some(Msg::Session(_)) => "duplex_session",
            Some(Msg::Shutdown) | None => "shutdown",
        }))
    }

    fn sharing_unavailable(&mut self) -> Result<bool, Infallible> {
        Ok(false)
    }

    fn has_shared_admission(&mut self) -> Result<bool, Infallible> {
        Ok(false)
    }

    fn shared_enqueue(&mut self) -> Result<bool, Infallible> {
        unreachable!("no shared admission queue")
    }

    fn session_accepts(&mut self) -> Result<bool, Infallible> {
        Ok(matches!(self.current, Some(Msg::Session(_))))
    }

    fn session_dispatch(&mut self) -> Result<(), Infallible> {
        let Some(Msg::Session(task)) = self.current.take() else {
            unreachable!("dispatch of a declined message")
        };
        self.dispatched.push(task);
        Ok(())
    }

    fn has_membership(&mut self) -> Result<bool, Infallible> {
        Ok(false)
    }

    fn monitor_registered_replica(&mut self) -> Result<(), Infallible> {
        unreachable!("no membership controller")
    }

    fn signal_shutdown(&mut self) -> Result<(), Infallible> {
        self.shutdown = true;
        Ok(())
    }

    fn mark_clients_shutting_down(&mut self) -> Result<(), Infallible> {
        self.clients_marked = true;
        Ok(())
    }

    fn log(&mut self, record: LogRecord) -> Result<(), Infallible> {
        self.logs.push(record);
        Ok(())
    }
}

/// Stage engines that finish every submission at once on a round-robin replica.
struct Stages {
    replicas: Vec<Vec<ReplicaId>>,
    turns: Vec<usize>,
    outbox: BTreeMap<(usize, ReplicaId), VecDeque<Out>>,
    silent: HashSet<(String, i64)>,
    /// Submissions that fail; each entry applies once.
    failing: HashSet<(String, i64)>,
    submitted: Vec<(String, i64)>,
}

impl Stages {
    fn new(replicas: Vec<Vec<ReplicaId>>) -> Self {
        Self {
            turns: vec![0; replicas.len()],
            replicas,
            outbox: BTreeMap::new(),
            silent: HashSet::new(),
            failing: HashSet::new(),
            submitted: Vec::new(),
        }
    }

    fn submit(&mut self, stage: i64, submission: Submission) {
        let index = stage as usize;
        let pool = &self.replicas[index];
        let replica = pool[self.turns[index] % pool.len()];
        self.turns[index] += 1;
        let key = (submission.request_id().to_owned(), stage);
        let failed = self.failing.remove(&key);
        let text = (!failed && !self.silent.contains(&key)).then(|| format!("{}@{stage}", key.0));
        self.submitted.push(key);
        self.outbox
            .entry((index, replica))
            .or_default()
            .push_back(Out {
                submission,
                stage,
                text,
                finished: true,
                failed,
            });
    }

    fn take(&mut self, stage: usize, replica: ReplicaId) -> Option<Batch> {
        let queue = self.outbox.get_mut(&(stage, replica))?;
        (!queue.is_empty()).then(|| queue.drain(..).collect())
    }

    fn next_ready(&mut self) -> Option<(usize, ReplicaId, Batch)> {
        let (&(stage, replica), queue) = self.outbox.iter_mut().find(|(_, q)| !q.is_empty())?;
        Some((stage, replica, queue.drain(..).collect()))
    }

    fn idle(&self) -> bool {
        self.outbox.values().all(VecDeque::is_empty)
    }

    fn stages_of(&self, id: &str) -> Vec<i64> {
        self.submitted
            .iter()
            .filter(|(request, _)| request == id)
            .map(|&(_, stage)| stage)
            .collect()
    }
}

struct Runtime {
    graph: StageGraph,
    registry: Registry<RequestProgress>,
    stages: Stages,
    handler: RequestLoop,
    front: Front,
    inbox: VecDeque<Msg>,
    receiving: bool,
    events: bool,
    runners: HashSet<String>,
    client: Vec<(String, i64, Option<String>, bool)>,
    session: Vec<(String, &'static str)>,
    stale: Vec<(String, u64)>,
    late_failures: Vec<(String, u64)>,
    dropped: Vec<String>,
    recorded: usize,
}

impl Runtime {
    fn perform(&mut self, effect: outputs::Effect<'_, Batch>) -> Reply<Batch> {
        use outputs::Effect;
        match effect {
            Effect::SelectMode => Reply::Flag(self.events),
            Effect::CheckShutdown => Reply::Flag(self.front.shutdown),
            Effect::CountStages => Reply::Count(self.graph.num_stages()),
            Effect::ListReplicas { stage } => Reply::Replicas(self.stages.replicas[stage].clone()),
            Effect::IsDiffusion { .. } => Reply::Flag(false),
            Effect::PollLlm { stage, replica, .. } => {
                Reply::Output(self.stages.take(stage, replica))
            }
            Effect::ProcessLlm { raw, .. } => Reply::Processed {
                outputs: raw.iter().filter(|o| o.text.is_some()).cloned().collect(),
                terminals: raw.iter().filter(|o| o.finished).cloned().collect(),
            },
            Effect::OpenSource => Reply::Clock(0.0),
            Effect::Survey => Reply::Topology(outputs::Topology {
                stages: self
                    .stages
                    .replicas
                    .iter()
                    .map(|reps| outputs::StageView {
                        kind: outputs::StageKind::Llm,
                        replicas: reps.iter().map(|&rep| (rep, Some(rep as u64))).collect(),
                    })
                    .collect(),
                ..Default::default()
            }),
            Effect::Reconcile { .. } => Reply::Done,
            Effect::Wait { .. } => Reply::Woke(outputs::Wake {
                now: 0.0,
                shutdown: self.front.shutdown,
                reconcile: false,
                event: self
                    .stages
                    .next_ready()
                    .map(|(stage, replica, raw)| SourceEvent::Llm {
                        stage,
                        replica,
                        raw,
                        wait_ms: 0.0,
                    }),
            }),
            Effect::Record { .. } => {
                self.recorded += 1;
                Reply::Done
            }
            Effect::Route {
                outputs: Outputs::Batch(outputs),
                ..
            } => {
                outputs.iter().for_each(|out| self.route(out));
                Reply::Done
            }
            Effect::Finish { terminals, .. } => {
                terminals
                    .into_iter()
                    .flatten()
                    .for_each(|out| self.finish(out));
                Reply::Done
            }
            Effect::NoteLoop { .. } => {
                self.pump();
                Reply::Done
            }
            Effect::Sleep { .. } => Reply::Done,
            other => panic!("unscripted output effect {other:?}"),
        }
    }

    fn quiet(&self) -> bool {
        self.receiving && self.inbox.is_empty() && self.stages.idle()
    }

    fn pump(&mut self) {
        while !self.handler.is_finished() {
            if self.receiving {
                let Some(message) = self.inbox.pop_front() else {
                    return;
                };
                self.front.current = Some(message);
            }
            let step = self.handler.resume(&mut self.front).expect("request loop");
            for task in std::mem::take(&mut self.front.dispatched) {
                self.run_session(task);
            }
            self.receiving = false;
            match step {
                requests::Step::Await(requests::Effect::Receive) => self.receiving = true,
                requests::Step::Await(effect) => self.admit(effect),
                requests::Step::Done(outcome) => assert_eq!(outcome, Outcome::Shutdown),
            }
        }
    }

    fn admit(&mut self, effect: requests::Effect) {
        match (effect, self.front.current.take()) {
            (requests::Effect::AddRequest, Some(Msg::Add(id, final_stage))) => {
                let progress = RequestProgress {
                    final_stage_id: final_stage,
                    submitted_stage_ids: [0].into(),
                    ..Default::default()
                };
                let (_, replaced) = self.registry.insert(id, progress, Owner::default());
                assert!(replaced.is_none(), "{id} is still live");
                self.stages.submit(0, self.registry.submission(id));
            }
            (requests::Effect::Abort, Some(Msg::Abort(id))) => {
                self.registry.remove(id).expect("abort of a live request");
            }
            other => panic!("unscripted request effect {other:?}"),
        }
    }

    fn run_session(&mut self, task: Session) {
        let owner = |epoch, turn_id, control_plane| Owner {
            session_id: Some(SESSION.to_owned()),
            epoch,
            turn_id,
            control_plane,
        };
        let progress = || RequestProgress {
            submitted_stage_ids: [0].into(),
            session_owned: true,
            ..Default::default()
        };
        match task {
            Session::Open => {
                self.runners.insert(SESSION.to_owned());
                self.registry
                    .insert(SIDECAR, progress(), owner(None, None, true));
                self.stages.submit(0, self.registry.submission(SIDECAR));
            }
            Session::Turn(epoch) => {
                let id = data_plane(epoch);
                self.registry
                    .insert(&id, progress(), owner(Some(epoch), Some(0), false));
                self.stages.submit(0, self.registry.submission(&id));
            }
            Session::Advance(epoch) => {
                let id = data_plane(epoch);
                let turn = self.registry.get(&id).expect("live turn").owner.turn_id;
                let next = turn.map(|turn| turn + 1);
                self.registry.rebind(&id, owner(Some(epoch), next, false));
                self.stages.submit(0, self.registry.submission(&id));
            }
            Session::Cancel => {
                let owned: Vec<String> = self
                    .registry
                    .iter()
                    .filter(|(_, entry)| entry.owner.session_id.as_deref() == Some(SESSION))
                    .map(|(id, _)| id.to_owned())
                    .collect();
                for id in duplex::data_plane_request_ids(owned.iter().map(String::as_str), true) {
                    self.registry.remove(id);
                }
            }
            Session::Close => {
                self.runners.remove(SESSION);
                let sidecars: Vec<String> = self
                    .registry
                    .session_sidecars(SESSION)
                    .into_iter()
                    .map(str::to_owned)
                    .collect();
                for id in sidecars {
                    self.registry.remove(&id);
                }
            }
        }
    }

    fn route(&mut self, out: &Out) {
        let Some((owner, progress)) = self.registry.current_mut(&out.submission, false) else {
            return self.stale.push(out.registration());
        };
        if self.handler.mode() == Mode::Duplex {
            let session = owner.session_id.as_deref();
            let facts = StageOutputFacts {
                request_id: out.id(),
                stage_id: out.stage,
                fenced: session.is_some(),
                runner_present: session.is_some_and(|s| self.runners.contains(s)),
                control_plane: owner.control_plane,
                streaming_enabled: true,
                poll_segment_finished: None,
                segment_finished: false,
                output_finished: out.finished,
            };
            let lane = match duplex::intercept_stage_output(&facts) {
                InterceptDecision::NotSessionOwned => None,
                InterceptDecision::Drop => return self.dropped.push(out.id().to_owned()),
                InterceptDecision::TurnController => Some("controller"),
                InterceptDecision::StageOutput(c) if c.segment_finished => Some("segment"),
                InterceptDecision::StageOutput(_) => Some("partial"),
            };
            if let Some(lane) = lane {
                return self.session.push((out.id().to_owned(), lane));
            }
        }
        let event = StageOutputEvent {
            stage_id: out.stage,
            finished: out.finished,
            stage_final_output: FINAL_OUTPUT[out.stage as usize],
            ..Default::default()
        };
        let plan = graph::plan_stage_output(progress, &event);
        mark(
            progress,
            out.stage,
            plan.mark_stage_finished,
            plan.mark_final_output_finished,
        );
        if plan.delivery == Delivery::Emit {
            self.client.push((
                out.id().to_owned(),
                out.stage,
                out.text.clone(),
                plan.message_finished,
            ));
        }
        let check = ForwardCheck {
            next_stage: self.graph.next_stage(out.stage, None).unwrap(),
            num_stages: self.graph.num_stages(),
            finished: out.finished,
            ..Default::default()
        };
        let forward = graph::forward_decision(
            progress,
            &check,
            |_| Ok::<_, Infallible>(false),
            || Ok(false),
        )
        .unwrap();
        if forward == ForwardDecision::Forward {
            progress.submitted_stage_ids.insert(check.next_stage);
            self.stages.submit(check.next_stage, out.submission.clone());
        }
        if graph::plan_completion(progress, false, plan.request_finished).cleanup {
            self.retire(out);
        }
    }

    /// Late successes are recorded as stale by `route`; late failures here.
    fn finish(&mut self, out: &Out) {
        let Some((_, progress)) = self.registry.current_mut(&out.submission, false) else {
            if out.failed {
                self.late_failures.push(out.registration());
            }
            return;
        };
        if out.failed {
            let error = Some("failed".to_owned());
            self.client
                .push((out.id().to_owned(), out.stage, error, true));
            return self.retire(out);
        }
        let raw = graph::plan_raw_terminal_mark(progress, out.stage, out.finished, false);
        mark(
            progress,
            out.stage,
            raw.mark_stage_finished,
            raw.mark_final_output_finished,
        );
        let action =
            graph::plan_raw_terminal_finish(progress, false, FINAL_OUTPUT[out.stage as usize]);
        if action == RawTerminalAction::EmitEmptyTerminal {
            self.client
                .push((out.id().to_owned(), out.stage, None, true));
            self.retire(out);
        }
    }

    fn retire(&mut self, out: &Out) {
        self.registry
            .retire(out.id(), out.submission.generation().unwrap())
            .expect("current request");
    }

    fn client_of(&self, id: &str) -> Vec<(i64, Option<&str>, bool)> {
        self.client
            .iter()
            .filter(|(request, ..)| request == id)
            .map(|(_, stage, text, finished)| (*stage, text.as_deref(), *finished))
            .collect()
    }

    fn live_ids(&self) -> Vec<&str> {
        self.registry.iter().map(|(id, _)| id).collect()
    }
}

fn mark(progress: &mut RequestProgress, stage: i64, finished: bool, final_output: bool) {
    if finished {
        progress.finished_stage_ids.insert(stage);
    }
    if final_output {
        progress.finished_final_output_stage_ids.insert(stage);
    }
}

struct Driver {
    outputs: OutputLoop<Batch>,
    reply: Option<Reply<Batch>>,
    rt: Runtime,
}

impl Driver {
    fn new(mode: Mode, events: bool) -> Self {
        let graph = StageGraph::new(vec![vec![], vec![0], vec![1]], vec![false; 3], 3).unwrap();
        let rt = Runtime {
            graph,
            registry: Registry::new(),
            stages: Stages::new(vec![vec![0, 1], vec![0], vec![0]]),
            handler: RequestLoop::handler(mode),
            front: Front::default(),
            inbox: VecDeque::new(),
            receiving: false,
            events,
            runners: HashSet::new(),
            client: Vec::new(),
            session: Vec::new(),
            stale: Vec::new(),
            late_failures: Vec::new(),
            dropped: Vec::new(),
            recorded: 0,
        };
        Self {
            outputs: OutputLoop::new(),
            reply: Some(Reply::Start),
            rt,
        }
    }

    /// Runs both loops until no message, stage output or session task is left.
    fn settle(&mut self, messages: impl IntoIterator<Item = Msg>) {
        self.rt.inbox.extend(messages);
        let mut reply = self.reply.take().expect("output loop is over");
        for _ in 0..10_000 {
            let effect = match self.outputs.resume(reply).expect("reply answers effect") {
                outputs::Step::Effect(effect) => effect,
                outputs::Step::Finished => return,
                outputs::Step::Raise(error) => panic!("output loop raised {error:?}"),
            };
            let idle = matches!(effect, outputs::Effect::NoteLoop { idle: true });
            reply = self.rt.perform(effect);
            if idle && self.rt.quiet() {
                self.reply = Some(reply);
                return;
            }
        }
        panic!("runtime did not settle");
    }

    fn shut_down(&mut self) {
        self.settle([Msg::Shutdown]);
        assert!(self.outputs.is_over());
        assert!(self.reply.is_none());
        assert!(self.rt.handler.is_finished());
        assert!(self.rt.front.clients_marked);
        assert_eq!(self.rt.front.logs, [LogRecord::ShutdownReceived]);
    }
}

fn turn_lifecycle(events: bool) {
    let mut driver = Driver::new(Mode::Turn, events);
    driver.rt.stages.silent.insert(("B".into(), 1));

    driver.settle([Msg::Add("A", 2), Msg::Add("B", 1)]);
    let rt = &driver.rt;
    assert_eq!(
        rt.client_of("A"),
        [(1, Some("A@1"), false), (2, Some("A@2"), true)]
    );
    assert_eq!(rt.client_of("B"), [(1, None, true)]);
    assert_eq!(rt.stages.stages_of("A"), [0, 1, 2]);
    assert_eq!(rt.stages.stages_of("B"), [0, 1]);
    assert!(rt.registry.is_empty());

    driver.settle([Msg::Add("C", 2), Msg::Abort("C"), Msg::Add("C", 1)]);
    let rt = &driver.rt;
    assert_eq!(rt.client_of("C"), [(1, Some("C@1"), true)]);
    assert_eq!(rt.stages.stages_of("C"), [0, 0, 1]);
    assert_eq!(rt.stale, [("C".to_owned(), 3)]);
    assert!(rt.registry.is_empty());

    driver.shut_down();
    let mode = if events {
        outputs::Mode::Events
    } else {
        outputs::Mode::Poll
    };
    assert_eq!(driver.outputs.mode(), mode);
    assert_eq!(driver.rt.recorded > 0, events);
    assert!(driver.rt.session.is_empty() && driver.rt.dropped.is_empty());
}

#[test]
fn turn_lifecycle_by_polling() {
    turn_lifecycle(false);
}

#[test]
fn turn_lifecycle_by_events() {
    turn_lifecycle(true);
}

#[test]
fn duplex_sessions_dispatch_cancel_and_fence_late_results() {
    let mut driver = Driver::new(Mode::Duplex, true);
    let first = data_plane(1);

    driver.settle([
        Msg::Session(Session::Open),
        Msg::Session(Session::Turn(1)),
        Msg::Session(Session::Cancel),
        Msg::Session(Session::Turn(1)),
        Msg::Add("plain", 1),
    ]);
    let rt = &driver.rt;
    assert_eq!(
        rt.session,
        [
            (SIDECAR.to_owned(), "controller"),
            (first.clone(), "segment")
        ]
    );
    assert_eq!(rt.stale, [(first.clone(), 2)]);
    assert_eq!(rt.client_of("plain"), [(1, Some("plain@1"), true)]);
    assert_eq!(rt.client.len(), 1);
    assert_eq!(rt.live_ids(), [SIDECAR, first.as_str()]);
    assert_eq!(rt.registry.generation(&first), Some(3));

    driver.settle([Msg::Session(Session::Turn(2)), Msg::Session(Session::Close)]);
    let rt = &driver.rt;
    let second = data_plane(2);
    assert_eq!(rt.dropped, [second.as_str()]);
    assert_eq!(rt.session.len(), 2);
    assert_eq!(rt.client.len(), 1);
    assert!(rt.registry.session_sidecars(SESSION).is_empty());
    assert_eq!(rt.live_ids(), [first.as_str(), second.as_str()]);

    driver.shut_down();
    let drained: Vec<u64> = driver
        .rt
        .registry
        .drain()
        .iter()
        .map(|entry| entry.generation)
        .collect();
    assert_eq!(drained, [3, 5]);
    assert!(driver.rt.registry.is_empty());
    assert_eq!(driver.rt.stages.stages_of(&second), [0]);
    assert!(driver.rt.stages.idle());
}

#[test]
fn duplex_turn_advance_fences_late_success_and_failure() {
    let mut driver = Driver::new(Mode::Duplex, true);
    let id = data_plane(3);

    driver.settle([
        Msg::Session(Session::Open),
        Msg::Session(Session::Turn(3)),
        Msg::Session(Session::Advance(3)),
    ]);
    let generation = driver.rt.registry.generation(&id).unwrap();
    assert_eq!(driver.rt.stale, [(id.clone(), generation)]);
    assert_eq!(driver.rt.session.last(), Some(&(id.clone(), "segment")));

    driver.rt.stages.failing.insert((id.clone(), 0));
    driver.settle([
        Msg::Session(Session::Advance(3)),
        Msg::Session(Session::Advance(3)),
    ]);
    let rt = &driver.rt;
    assert!(rt.stages.failing.is_empty(), "the failure was issued");
    assert_eq!(rt.stale, [(id.clone(), generation)]);
    assert_eq!(rt.late_failures, [(id.clone(), generation)]);
    assert!(rt.client_of(&id).is_empty());
    assert_eq!(
        rt.session,
        [
            (SIDECAR.to_owned(), "controller"),
            (id.clone(), "segment"),
            (id.clone(), "segment")
        ]
    );
    let entry = rt.registry.get(&id).expect("current turn stays live");
    assert_eq!(
        (entry.generation, entry.owner.turn_id),
        (generation, Some(3))
    );
    assert_eq!(rt.stages.stages_of(&id), [0, 0, 0, 0]);

    driver.shut_down();
}
