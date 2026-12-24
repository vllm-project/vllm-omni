// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::collections::BTreeMap;
use std::convert::Infallible;

use serde::{Deserialize, Serialize};

use crate::graph::{
    self, ForwardCheck, ForwardDecision, RequestProgress, StageGraph, StageId, StageOutputEvent,
};
use crate::lifecycle::ReplicaLoss;
use crate::routing::{ClusterView, Router, SlotAddresses};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub enum Stage {
    Zero,
    One,
}

impl Stage {
    pub const COUNT: usize = 2;
    pub const ALL: [Stage; Stage::COUNT] = [Stage::Zero, Stage::One];

    pub fn id(self) -> u32 {
        self as u32
    }

    pub(crate) fn index(self) -> usize {
        self as usize
    }

    fn graph_id(self) -> StageId {
        StageId::from(self.id())
    }

    fn from_graph(id: StageId) -> Option<Self> {
        u32::try_from(id)
            .ok()
            .and_then(|id| Self::try_from(id).ok())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("unknown stage {0}; only stages 0 and 1 are modelled")]
pub struct UnknownStage(pub u32);

impl TryFrom<u32> for Stage {
    type Error = UnknownStage;
    fn try_from(id: u32) -> Result<Self, UnknownStage> {
        match id {
            0 => Ok(Stage::Zero),
            1 => Ok(Stage::One),
            other => Err(UnknownStage(other)),
        }
    }
}

impl From<Stage> for u32 {
    fn from(stage: Stage) -> u32 {
        stage.id()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Event {
    Bind {
        id: String,
        stage: Stage,
        input_addr: String,
    },
    Start {
        id: String,
    },
    Complete {
        id: String,
        stage: Stage,
    },
    Fail {
        id: String,
        stage: Stage,
    },
    Cancel {
        id: String,
        #[serde(deserialize_with = "required_nullable")]
        rpc_id: Option<String>,
    },
    Aborted {
        id: String,
        #[serde(deserialize_with = "required_nullable")]
        partial: Option<String>,
        #[serde(deserialize_with = "required_nullable")]
        error: Option<String>,
    },
    Lost {
        id: String,
        stage: Stage,
        replica_id: u32,
    },
}

fn required_nullable<'de, D, T>(de: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(de)
}

impl Event {
    pub fn has_valid_identifiers(&self) -> bool {
        !self.id().trim().is_empty()
            && !matches!(self, Self::Bind { input_addr, .. } if input_addr.trim().is_empty())
    }

    pub fn id(&self) -> &str {
        match self {
            Event::Bind { id, .. }
            | Event::Start { id }
            | Event::Complete { id, .. }
            | Event::Fail { id, .. }
            | Event::Cancel { id, .. }
            | Event::Aborted { id, .. }
            | Event::Lost { id, .. } => id,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalStatus {
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    Route {
        id: String,
        stage: Stage,
        candidates: Vec<String>,
        selected: Option<String>,
    },
    Submit {
        id: String,
        stage: Stage,
        replica_id: u32,
    },
    Deferred {
        id: String,
        stage: Stage,
    },
    Abort {
        id: String,
        stage: Stage,
    },
    Release {
        id: String,
    },
    Terminal {
        id: String,
        status: TerminalStatus,
    },
    Ack {
        id: String,
        rpc_id: String,
        partial: Option<String>,
        error: Option<String>,
    },
    Partial {
        id: String,
        value: String,
    },
}

impl Action {
    pub fn id(&self) -> &str {
        match self {
            Action::Route { id, .. }
            | Action::Submit { id, .. }
            | Action::Deferred { id, .. }
            | Action::Abort { id, .. }
            | Action::Release { id }
            | Action::Terminal { id, .. }
            | Action::Ack { id, .. }
            | Action::Partial { id, .. } => id,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Deferred(Stage),
    Running { stage: Stage, replica_id: u32 },
    Aborting,
    Finished(TerminalStatus),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Waiter {
    Rpc(String),
    FireAndForget,
}

#[derive(Debug, Clone)]
enum State {
    Deferred(Stage),
    Running {
        stage: Stage,
        replica_id: u32,
    },
    Aborting {
        partial_stage: Option<Stage>,
        waiters: Vec<Waiter>,
    },
    Finished(TerminalStatus),
}

impl State {
    fn phase(&self) -> Phase {
        match *self {
            State::Deferred(stage) => Phase::Deferred(stage),
            State::Running { stage, replica_id } => Phase::Running { stage, replica_id },
            State::Aborting { .. } => Phase::Aborting,
            State::Finished(status) => Phase::Finished(status),
        }
    }
}

#[derive(Debug, Clone)]
struct Request {
    state: State,
    progress: RequestProgress,
    replicas: [Option<u32>; Stage::COUNT],
    abort_error: Option<String>,
}

impl Request {
    fn is_active(&self) -> bool {
        matches!(self.state, State::Deferred(_) | State::Running { .. })
    }

    fn partial_stage(&self) -> Option<Stage> {
        let progress = &self.progress;
        progress
            .submitted_stage_ids
            .iter()
            .copied()
            .filter(|&stage| {
                graph::pool_collects_abort_outputs(progress.targets_final_output(stage), false)
            })
            .find_map(Stage::from_graph)
    }
}

#[derive(Debug, Clone)]
pub struct Orchestrator {
    graph: StageGraph,
    router: Router,
    slots: SlotAddresses,
    requests: BTreeMap<String, Request>,
}

impl Default for Orchestrator {
    fn default() -> Self {
        Self::with_cursors([])
    }
}

impl Orchestrator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_cursors(cursors: impl IntoIterator<Item = (Stage, usize)>) -> Self {
        Self {
            graph: StageGraph::new(Vec::new(), vec![false; Stage::COUNT], Stage::COUNT)
                .expect("flags cover every modelled stage"),
            router: Router::with_cursors(cursors),
            slots: SlotAddresses::default(),
            requests: BTreeMap::new(),
        }
    }

    pub fn phase(&self, id: &str) -> Option<Phase> {
        self.requests.get(id).map(|r| r.state.phase())
    }

    pub fn requests(&self) -> impl Iterator<Item = (&str, Phase)> {
        self.requests
            .iter()
            .map(|(id, r)| (id.as_str(), r.state.phase()))
    }

    pub fn handle(&mut self, view: &ClusterView, event: Event) -> Vec<Action> {
        let mut out = Vec::new();
        self.slots.observe(view);
        let phase = self.phase(event.id());
        match event {
            Event::Bind {
                id,
                stage,
                input_addr,
            } => {
                if phase.is_none() {
                    self.router.bind(stage, &id, &input_addr);
                }
            }
            Event::Start { id } => {
                let unsubmitted = self
                    .requests
                    .get(&id)
                    .is_none_or(|r| r.is_active() && r.progress.submitted_stage_ids.is_empty());
                if unsubmitted {
                    self.dispatch(view, Stage::Zero, id, &mut out);
                }
            }
            Event::Complete { id, stage } => {
                if self.active_replica(&id, stage).is_some() {
                    self.complete(view, id, stage, &mut out);
                }
            }
            Event::Fail { id, stage } => {
                if self.active_replica(&id, stage).is_some() {
                    self.fail(id, &mut out);
                }
            }
            Event::Lost {
                id,
                stage,
                replica_id,
            } => {
                let loss = ReplicaLoss {
                    stage: stage.graph_id(),
                    replica: replica_id.into(),
                    stage_has_live: true,
                };
                let bound = self.active_replica(&id, stage);
                let stranded = loss
                    .strands(bound.is_some(), || Ok(bound.map(i64::from)))
                    .unwrap_or_else(|never: Infallible| match never {});
                if stranded {
                    self.fail(id, &mut out);
                }
            }
            Event::Cancel { id, rpc_id } => self.cancel(id, rpc_id, &mut out),
            Event::Aborted { id, partial, error } => {
                if phase == Some(Phase::Aborting) {
                    self.aborted(id, partial, error, &mut out);
                }
            }
        }
        out
    }

    fn active_replica(&self, id: &str, stage: Stage) -> Option<u32> {
        self.requests
            .get(id)
            .filter(|r| r.is_active())
            .and_then(|r| r.replicas[stage.index()])
    }

    fn complete(&mut self, view: &ClusterView, id: String, stage: Stage, out: &mut Vec<Action>) {
        let stage_id = stage.graph_id();
        let progress = &mut self
            .requests
            .get_mut(&id)
            .expect("completed request is active")
            .progress;
        let plan = graph::plan_stage_output(
            progress,
            &StageOutputEvent {
                stage_id,
                finished: true,
                stage_final_output: progress.targets_final_output(stage_id),
                ..StageOutputEvent::default()
            },
        );
        if plan.mark_stage_finished {
            progress.finished_stage_ids.insert(stage_id);
        }
        if plan.mark_final_output_finished {
            progress.finished_final_output_stage_ids.insert(stage_id);
        }
        let check = ForwardCheck {
            next_stage: self
                .graph
                .next_stage(stage_id, None)
                .expect("modelled stages are not negative"),
            num_stages: self.graph.num_stages(),
            finished: true,
            ..ForwardCheck::default()
        };
        let forward = graph::forward_decision(progress, &check, |_| Ok(false), || Ok(false))
            .unwrap_or_else(|never: Infallible| match never {});
        if forward == ForwardDecision::Forward {
            let next = Stage::from_graph(check.next_stage).expect("forwarded stage is modelled");
            self.dispatch(view, next, id.clone(), out);
        }
        let progress = &self.requests[&id].progress;
        if graph::plan_completion(progress, false, plan.request_finished).cleanup {
            self.finish(id, TerminalStatus::Completed, out);
        }
    }

    fn dispatch(&mut self, view: &ClusterView, stage: Stage, id: String, out: &mut Vec<Action>) {
        let route = self.router.route(view, stage, &id);
        let (state, outcome) = match route.selected {
            Some((_, replica_id)) => (
                State::Running { stage, replica_id },
                Action::Submit {
                    id: id.clone(),
                    stage,
                    replica_id,
                },
            ),
            None => (
                State::Deferred(stage),
                Action::Deferred {
                    id: id.clone(),
                    stage,
                },
            ),
        };
        out.push(Action::Route {
            id: id.clone(),
            stage,
            candidates: route.candidates,
            selected: route.selected.map(|(addr, _)| addr),
        });
        out.push(outcome);
        let final_stage_id = self.graph.num_stages() as StageId - 1;
        let request = self.requests.entry(id).or_insert_with(|| Request {
            state: State::Deferred(stage),
            progress: RequestProgress {
                final_stage_id,
                ..RequestProgress::default()
            },
            replicas: [None; Stage::COUNT],
            abort_error: None,
        });
        if let State::Running { replica_id, .. } = state {
            request.replicas[stage.index()] = Some(replica_id);
            request
                .progress
                .submitted_stage_ids
                .insert(stage.graph_id());
        }
        request.state = state;
    }

    fn fail(&mut self, id: String, out: &mut Vec<Action>) {
        push_aborts(&id, out);
        self.finish(id, TerminalStatus::Failed, out);
    }

    fn finish(&mut self, id: String, status: TerminalStatus, out: &mut Vec<Action>) {
        self.router.release(&id);
        out.push(Action::Release { id: id.clone() });
        self.terminate(id, status, out);
    }

    fn terminate(&mut self, id: String, status: TerminalStatus, out: &mut Vec<Action>) {
        out.push(Action::Terminal {
            id: id.clone(),
            status,
        });
        if let Some(request) = self.requests.get_mut(&id) {
            request.state = State::Finished(status);
        }
    }

    fn cancel(&mut self, id: String, rpc_id: Option<String>, out: &mut Vec<Action>) {
        let waiter = rpc_id.map_or(Waiter::FireAndForget, Waiter::Rpc);
        let Some(request) = self.requests.get_mut(&id) else {
            self.router.release(&id);
            if let Waiter::Rpc(rpc_id) = waiter {
                out.push(Action::Ack {
                    id,
                    rpc_id,
                    partial: None,
                    error: None,
                });
            }
            return;
        };
        if request.is_active() {
            request.state = State::Aborting {
                partial_stage: request.partial_stage(),
                waiters: vec![waiter],
            };
            push_aborts(&id, out);
        } else if let State::Aborting { waiters, .. } = &mut request.state {
            if matches!(waiter, Waiter::Rpc(_)) && !waiters.contains(&waiter) {
                waiters.push(waiter);
            }
        } else if let Waiter::Rpc(rpc_id) = waiter {
            out.push(Action::Ack {
                id,
                rpc_id,
                partial: None,
                error: request.abort_error.clone(),
            });
        }
    }

    fn aborted(
        &mut self,
        id: String,
        partial: Option<String>,
        error: Option<String>,
        out: &mut Vec<Action>,
    ) {
        let Some(State::Aborting {
            partial_stage,
            waiters,
        }) = self.requests.get_mut(&id).map(|r| {
            r.abort_error.clone_from(&error);
            std::mem::replace(&mut r.state, State::Finished(TerminalStatus::Failed))
        })
        else {
            unreachable!("aborted() is only called in the Aborting phase");
        };
        let mut partial = partial.filter(|_| {
            error.is_none()
                && partial_stage.is_some_and(|stage| {
                    self.router
                        .binding(stage, &id)
                        .is_some_and(|addr| self.slots.slot(stage, addr).is_some())
                })
        });
        match error {
            None => self.finish(id.clone(), TerminalStatus::Cancelled, out),
            Some(_) => self.terminate(id.clone(), TerminalStatus::Failed, out),
        }

        for waiter in waiters {
            let partial = partial.take();
            match waiter {
                Waiter::Rpc(rpc_id) => out.push(Action::Ack {
                    id: id.clone(),
                    rpc_id,
                    partial,
                    error: error.clone(),
                }),
                Waiter::FireAndForget => {
                    if let Some(value) = partial {
                        out.push(Action::Partial {
                            id: id.clone(),
                            value,
                        });
                    }
                }
            }
        }
    }
}

fn push_aborts(id: &str, out: &mut Vec<Action>) {
    out.extend(Stage::ALL.map(|stage| Action::Abort {
        id: id.to_string(),
        stage,
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn decode(v: serde_json::Value) -> Result<Event, serde_json::Error> {
        serde_json::from_value(v)
    }

    #[test]
    fn nullable_event_keys_are_required() {
        for (v, key) in [
            (json!({"kind": "cancel", "id": "r"}), "rpc_id"),
            (
                json!({"kind": "aborted", "id": "r", "error": null}),
                "partial",
            ),
            (
                json!({"kind": "aborted", "id": "r", "partial": null}),
                "error",
            ),
            (json!({"kind": "aborted", "id": "r"}), "partial"),
        ] {
            let err = decode(v.clone()).unwrap_err().to_string();
            assert!(
                err.contains(&format!("missing field `{key}`")),
                "{v}: {err}"
            );
        }
    }

    #[test]
    fn nullable_event_keys_accept_null_and_values() {
        let cases = [
            (
                json!({"kind": "cancel", "id": "r", "rpc_id": null}),
                Event::Cancel {
                    id: "r".into(),
                    rpc_id: None,
                },
            ),
            (
                json!({"kind": "cancel", "id": "r", "rpc_id": "c"}),
                Event::Cancel {
                    id: "r".into(),
                    rpc_id: Some("c".into()),
                },
            ),
            (
                json!({"kind": "aborted", "id": "r", "partial": null, "error": null}),
                Event::Aborted {
                    id: "r".into(),
                    partial: None,
                    error: None,
                },
            ),
            (
                json!({"kind": "aborted", "id": "r", "partial": "t", "error": "e"}),
                Event::Aborted {
                    id: "r".into(),
                    partial: Some("t".into()),
                    error: Some("e".into()),
                },
            ),
        ];
        for (v, want) in cases {
            let got = decode(v.clone()).unwrap();
            assert_eq!(got, want, "{v}");
            assert_eq!(serde_json::to_value(&got).unwrap(), v);
        }
        assert!(decode(json!({"kind": "cancel", "id": "r", "rpc_id": 1})).is_err());
        assert!(
            decode(json!({"kind": "aborted", "id": "r", "partial": [], "error": null})).is_err()
        );
    }
}
