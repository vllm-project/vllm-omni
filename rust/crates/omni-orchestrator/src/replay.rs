// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::collections::BTreeMap;
use std::fmt;

use omni_wire_schema::legacy_json;
use omni_wire_schema::replay::TraceV1;
use serde_json::Value;

pub use crate::core::{Action, Event, Orchestrator, Phase, Stage, TerminalStatus, UnknownStage};
pub use crate::routing::{AttachmentError, ClusterView, ReplicaView};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Report {
    pub steps: usize,
    pub actions: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Mismatch {
    pub step: usize,
    pub time_ms: u64,
    pub event: Value,
    pub index: usize,
    pub expected: Vec<Value>,
    pub actual: Vec<Value>,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let show = |v: Option<&Value>| v.map_or_else(|| "<none>".to_string(), Value::to_string);
        writeln!(
            f,
            "step {} (time_ms={}) event {}: action #{} differs",
            self.step, self.time_ms, self.event, self.index
        )?;
        writeln!(f, "  expected: {}", show(self.expected.get(self.index)))?;
        writeln!(f, "  actual:   {}", show(self.actual.get(self.index)))?;
        writeln!(f, "  all expected ({}):", self.expected.len())?;
        for v in &self.expected {
            writeln!(f, "    {v}")?;
        }
        writeln!(f, "  all actual ({}):", self.actual.len())?;
        for v in &self.actual {
            writeln!(f, "    {v}")?;
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ReplayError {
    #[error("invalid trace: {0}")]
    Trace(String),
    #[error("invalid trace: cursor for {0}")]
    Cursor(UnknownStage),
    #[error("invalid step {step}: {reason}")]
    Step { step: usize, reason: String },
    #[error("discrepancy at {0}")]
    Mismatch(Box<Mismatch>),
    #[error("invariant violated at step {step}: {reason}")]
    Invariant { step: usize, reason: String },
    #[error("incomplete trace: {0}")]
    Incomplete(String),
}

pub fn replay_bytes(bytes: &[u8]) -> Result<Report, ReplayError> {
    let trace = TraceV1::from_bytes(bytes).map_err(|e| ReplayError::Trace(e.to_string()))?;
    replay_validated(&trace)
}

fn replay_validated(trace: &TraceV1) -> Result<Report, ReplayError> {
    let cursors = trace
        .cursors
        .iter()
        .map(|(&stage, &cursor)| Ok((Stage::try_from(stage).map_err(ReplayError::Cursor)?, cursor)))
        .collect::<Result<Vec<_>, ReplayError>>()?;
    let snapshots = trace
        .snapshots
        .iter()
        .map(|(digest, json)| Ok((digest.as_str(), decode_snapshot(json)?)))
        .collect::<Result<BTreeMap<_, _>, ReplayError>>()?;

    let mut core = Orchestrator::with_cursors(cursors);
    let mut checker = Invariants::default();
    let mut total = 0;
    let mut admitted = false;

    for (index, step) in trace.steps.iter().enumerate() {
        let invalid = |reason: String| ReplayError::Step {
            step: index,
            reason,
        };
        let replicas = snapshots
            .get(step.snapshot.as_str())
            .ok_or_else(|| invalid(format!("unknown snapshot digest {}", step.snapshot)))?;
        let attached = step
            .attached
            .iter()
            .map(|a| (a.stage_id, a.input_addr.clone(), a.replica_id));
        let view = ClusterView::new(attached)
            .map_err(|e| invalid(e.to_string()))?
            .with_replicas(replicas.clone());
        let event: Event = serde_json::from_value(step.event.clone())
            .map_err(|e| invalid(format!("bad event {}: {e}", step.event)))?;
        if !event.has_valid_identifiers() {
            return Err(invalid("blank event identifier or binding address".into()));
        }

        let actions = core.handle(&view, event);
        let violated = |reason: String| ReplayError::Invariant {
            step: index,
            reason,
        };
        for action in &actions {
            checker.observe(action).map_err(violated)?;
        }
        checker.end_batch().map_err(violated)?;

        let actual: Vec<Value> = actions
            .iter()
            .map(|a| serde_json::to_value(a).expect("actions serialize to JSON"))
            .collect();
        if actual != step.expected {
            let index_diff = actual
                .iter()
                .zip(&step.expected)
                .position(|(a, e)| a != e)
                .unwrap_or_else(|| actual.len().min(step.expected.len()));
            return Err(ReplayError::Mismatch(Box::new(Mismatch {
                step: index,
                time_ms: step.time_ms,
                event: step.event.clone(),
                index: index_diff,
                expected: step.expected.clone(),
                actual,
            })));
        }
        total += actions.len();
        admitted |= actions.iter().any(|a| matches!(a, Action::Route { .. }));
    }

    checker.finish().map_err(ReplayError::Incomplete)?;
    if !admitted {
        return Err(ReplayError::Incomplete(
            "no request admitted (no route action produced)".into(),
        ));
    }
    Ok(Report {
        steps: trace.steps.len(),
        actions: total,
    })
}

fn decode_snapshot(json: &str) -> Result<Vec<ReplicaView>, ReplayError> {
    let list =
        legacy_json::decode(json.as_bytes()).map_err(|e| ReplayError::Trace(e.to_string()))?;
    Ok(list.replicas.iter().map(ReplicaView::from).collect())
}

#[derive(Debug, Default)]
pub struct Invariants {
    requests: BTreeMap<String, Track>,
    pending_route: Option<(String, Stage, bool)>,
    pending_release: Option<String>,
}

#[derive(Debug, Default)]
struct Track {
    admitted: bool,
    submitted: [bool; Stage::COUNT],
    aborted: [bool; Stage::COUNT],
    deferred: bool,
    released: bool,
    terminal: Option<TerminalStatus>,
    partial_delivered: bool,
}

impl Invariants {
    pub fn observe(&mut self, action: &Action) -> Result<(), String> {
        let id = action.id().to_string();
        if let Some((rid, stage, selected)) = self.pending_route.take() {
            let ok = match action {
                Action::Submit { id, stage: s, .. } => *id == rid && *s == stage && selected,
                Action::Deferred { id, stage: s } => *id == rid && *s == stage && !selected,
                _ => false,
            };
            if !ok {
                return Err(format!(
                    "route {rid}/{} not followed by its outcome: {action:?}",
                    stage.id()
                ));
            }
        } else if matches!(action, Action::Submit { .. } | Action::Deferred { .. }) {
            return Err(format!("{action:?} without a preceding route"));
        }
        if let Some(rid) = self.pending_release.take() {
            if !matches!(action, Action::Terminal { id, .. } if *id == rid) {
                return Err(format!(
                    "release of {rid} not followed by its terminal: {action:?}"
                ));
            }
        }

        let t = self.requests.entry(id.clone()).or_default();
        let live = t.admitted && t.terminal.is_none();
        match action {
            Action::Route {
                stage, selected, ..
            } => {
                if t.terminal.is_some() {
                    return Err(format!("route for finished request {id}"));
                }
                if t.submitted[stage.index()] {
                    return Err(format!("route for {id} stage {} after submit", stage.id()));
                }
                if *stage == Stage::One && !t.submitted[0] {
                    return Err(format!("stage 1 route for {id} before stage 0 submit"));
                }
                t.admitted = true;
                self.pending_route = Some((id, *stage, selected.is_some()));
            }
            Action::Submit { stage, .. } => {
                t.submitted[stage.index()] = true;
                t.deferred = false;
            }
            Action::Deferred { .. } => t.deferred = true,
            Action::Abort { stage, .. } => {
                if !live {
                    return Err(format!("abort for inactive request {id}"));
                }
                if std::mem::replace(&mut t.aborted[stage.index()], true) {
                    return Err(format!("duplicate abort of {id} stage {}", stage.id()));
                }
            }
            Action::Release { .. } => {
                if !live || std::mem::replace(&mut t.released, true) {
                    return Err(format!("release of inactive or released request {id}"));
                }
                self.pending_release = Some(id);
            }
            Action::Terminal { status, .. } => {
                if !live {
                    return Err(format!("terminal for inactive request {id}"));
                }
                if *status != TerminalStatus::Completed && !t.aborted.iter().all(|&a| a) {
                    return Err(format!("{id} {status:?} without aborting every stage"));
                }
                if *status != TerminalStatus::Failed && !t.released {
                    return Err(format!("{id} {status:?} without release"));
                }
                t.terminal = Some(*status);
            }
            Action::Ack { partial, .. } => {
                if partial.is_some() {
                    deliver_partial(t, &id)?;
                }
            }
            Action::Partial { .. } => deliver_partial(t, &id)?,
        }
        Ok(())
    }

    pub fn end_batch(&self) -> Result<(), String> {
        match (&self.pending_route, &self.pending_release) {
            (Some((id, ..)), _) => Err(format!("route for {id} has no outcome")),
            (_, Some(id)) => Err(format!("release of {id} has no terminal")),
            _ => Ok(()),
        }
    }

    pub fn finish(&self) -> Result<(), String> {
        self.end_batch()?;
        let open: Vec<&str> = self
            .requests
            .iter()
            .filter(|(_, t)| {
                t.admitted && t.terminal.is_none() && !(t.deferred && !t.aborted.iter().any(|&a| a))
            })
            .map(|(id, _)| id.as_str())
            .collect();
        if open.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "requests without terminal transition: {}",
                open.join(", ")
            ))
        }
    }
}

fn deliver_partial(t: &mut Track, id: &str) -> Result<(), String> {
    if t.terminal != Some(TerminalStatus::Cancelled) {
        return Err(format!("partial output for {id} before cancelled terminal"));
    }
    if std::mem::replace(&mut t.partial_delivered, true) {
        return Err(format!("partial output for {id} delivered twice"));
    }
    Ok(())
}
