// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::collections::HashSet;
use std::fmt;
use std::time::Instant;

use omni_coordinator::client::SnapshotCache;
use omni_orchestrator::replay::{Action, ClusterView, Event, Orchestrator, ReplicaView, Stage};
use omni_wire_schema::replay::Attachment;
use serde::Deserialize;

pub const MAX_LINE: usize = 1 << 20;
pub const MAX_STEPS: usize = 4096;
pub const MAX_REQUESTS: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reject {
    LineTooLong,
    UnterminatedLine,
    Malformed,
    ResetRequired,
    DuplicateReset,
    StepLimit,
    RequestLimit,
    Attachment,
    Event,
    Frame,
    Unavailable,
    Io,
}

impl Reject {
    pub fn label(self) -> &'static str {
        match self {
            Reject::LineTooLong => "line_too_long",
            Reject::UnterminatedLine => "unterminated_line",
            Reject::Malformed => "malformed_request",
            Reject::ResetRequired => "reset_required",
            Reject::DuplicateReset => "duplicate_reset",
            Reject::StepLimit => "step_limit",
            Reject::RequestLimit => "request_limit",
            Reject::Attachment => "invalid_attachment",
            Reject::Event => "invalid_event",
            Reject::Frame => "invalid_frame",
            Reject::Unavailable => "snapshot_unavailable",
            Reject::Io => "io",
        }
    }
}

impl fmt::Display for Reject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum Request {
    Reset {
        cursors: [usize; Stage::COUNT],
    },
    Step {
        frame: String,
        attached: Vec<Attachment>,
        event: Event,
    },
}

pub struct Session {
    core: Option<Orchestrator>,
    cache: SnapshotCache,
    steps: usize,
    requests: HashSet<String>,
    max_steps: usize,
    max_requests: usize,
}

impl Default for Session {
    fn default() -> Self {
        Self::with_limits(MAX_STEPS, MAX_REQUESTS)
    }
}

impl Session {
    pub fn with_limits(max_steps: usize, max_requests: usize) -> Self {
        Self {
            core: None,
            cache: SnapshotCache::default(),
            steps: 0,
            requests: HashSet::new(),
            max_steps,
            max_requests,
        }
    }

    pub fn handle(&mut self, line: &[u8]) -> Result<Vec<Action>, Reject> {
        match serde_json::from_slice::<Request>(line).map_err(|_| Reject::Malformed)? {
            Request::Reset { cursors } => self.reset(cursors),
            Request::Step {
                frame,
                attached,
                event,
            } => self.step(&frame, attached, event),
        }
    }

    fn reset(&mut self, cursors: [usize; Stage::COUNT]) -> Result<Vec<Action>, Reject> {
        if self.core.is_some() {
            return Err(Reject::DuplicateReset);
        }
        self.core = Some(Orchestrator::with_cursors(
            Stage::ALL.into_iter().zip(cursors),
        ));
        Ok(Vec::new())
    }

    fn step(
        &mut self,
        frame: &str,
        attached: Vec<Attachment>,
        event: Event,
    ) -> Result<Vec<Action>, Reject> {
        let core = self.core.as_mut().ok_or(Reject::ResetRequired)?;
        if self.steps >= self.max_steps {
            return Err(Reject::StepLimit);
        }
        let view = ClusterView::new(
            attached
                .into_iter()
                .map(|a| (a.stage_id, a.input_addr, a.replica_id)),
        )
        .map_err(|_| Reject::Attachment)?;
        validate_event(&event)?;
        if !self.requests.contains(event.id()) {
            if self.requests.len() >= self.max_requests {
                return Err(Reject::RequestLimit);
            }
            self.requests.insert(event.id().to_owned());
        }
        self.steps += 1;

        let now = Instant::now();
        self.cache
            .on_frame(frame.as_bytes(), now)
            .map_err(|_| Reject::Frame)?;
        let snapshot = self
            .cache
            .freshness(now)
            .routable()
            .ok_or(Reject::Unavailable)?;
        let members = snapshot
            .list
            .replicas
            .iter()
            .map(ReplicaView::from)
            .collect();
        Ok(core.handle(&view.with_replicas(members), event))
    }
}

fn validate_event(event: &Event) -> Result<(), Reject> {
    let blank_addr =
        matches!(event, Event::Bind { input_addr, .. } if input_addr.trim().is_empty());
    if event.id().trim().is_empty() || blank_addr {
        return Err(Reject::Event);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    const S0A: &str = "tcp://s0-a:7000";
    const S0B: &str = "tcp://s0-b:7000";
    const S1X: &str = "tcp://s1-x:7000";

    fn frame() -> String {
        let replica = |addr: &str, stage: u32, status: &str| {
            json!({
                "input_addr": addr,
                "output_addr": addr.replace(":7000", ":7001"),
                "stage_id": stage,
                "status": status,
                "queue_length": 0,
                "last_heartbeat": 1700000000.25,
                "registered_at": 1699999969.5,
            })
        };
        json!({
            "replicas": [
                replica(S0A, 0, "up"),
                replica(S0B, 0, "up"),
                replica(S1X, 1, "up"),
            ],
            "timestamp": 1700000000.0,
        })
        .to_string()
    }

    fn attached() -> Value {
        json!([
            { "stage_id": 0, "input_addr": S0A, "replica_id": 0 },
            { "stage_id": 0, "input_addr": S0B, "replica_id": 1 },
            { "stage_id": 1, "input_addr": S1X, "replica_id": 0 },
        ])
    }

    fn step(event: Value) -> Value {
        json!({ "kind": "Step", "frame": frame(), "attached": attached(), "event": event })
    }

    fn send(session: &mut Session, v: &Value) -> Result<Vec<Value>, Reject> {
        session.handle(v.to_string().as_bytes()).map(|actions| {
            actions
                .iter()
                .map(|a| serde_json::to_value(a).unwrap())
                .collect()
        })
    }

    fn reset(cursors: [usize; 2]) -> Session {
        let mut s = Session::default();
        assert_eq!(
            send(&mut s, &json!({ "kind": "Reset", "cursors": cursors })),
            Ok(vec![])
        );
        s
    }

    #[test]
    fn start_routes_and_submits_with_cursor() {
        let mut s = reset([1, 0]);
        let actions = send(&mut s, &step(json!({ "kind": "start", "id": "r0" }))).unwrap();
        assert_eq!(
            actions,
            vec![
                json!({ "kind": "route", "id": "r0", "stage": 0,
                        "candidates": [S0A, S0B], "selected": S0B }),
                json!({ "kind": "submit", "id": "r0", "stage": 0, "replica_id": 1 }),
            ]
        );
        let actions = send(
            &mut s,
            &step(json!({ "kind": "complete", "id": "r0", "stage": 0 })),
        )
        .unwrap();
        assert_eq!(actions[0]["selected"], json!(S1X));
        assert_eq!(actions[1]["kind"], json!("submit"));
    }

    #[test]
    fn step_requires_a_single_leading_reset() {
        let mut s = Session::default();
        let start = step(json!({ "kind": "start", "id": "r0" }));
        assert_eq!(send(&mut s, &start), Err(Reject::ResetRequired));
        let mut s = reset([0, 0]);
        assert_eq!(
            send(&mut s, &json!({ "kind": "Reset", "cursors": [0, 0] })),
            Err(Reject::DuplicateReset)
        );
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let mut cases = Vec::new();
        for extra in ["expected", "time_ms", "time", "observation"] {
            let mut v = step(json!({ "kind": "start", "id": "r0" }));
            v[extra] = json!([]);
            cases.push(v);
        }
        cases.push(step(json!({ "kind": "start", "id": "r0", "expected": [] })));
        let mut v = step(json!({ "kind": "start", "id": "r0" }));
        v["attached"][0]["status"] = json!("up");
        cases.push(v);
        cases.push(json!({ "kind": "Reset", "cursors": [0, 0], "expected": [] }));
        for case in cases {
            let mut s = reset([0, 0]);
            assert_eq!(send(&mut s, &case), Err(Reject::Malformed), "{case}");
        }
    }

    #[test]
    fn malformed_requests_are_rejected() {
        let mut s = reset([0, 0]);
        let mut cases: Vec<Value> = vec![
            json!({ "kind": "Step" }),
            json!({ "kind": "step", "frame": frame(), "attached": [], "event": {} }),
            json!({ "kind": "Unknown" }),
            json!([{ "kind": "Reset", "cursors": [0, 0] }]),
            json!({ "frame": frame(), "attached": [], "event": { "kind": "start", "id": "r" } }),
        ];
        let edits: [fn(&mut Value); 9] = [
            |v: &mut Value| v["frame"] = json!({ "replicas": [] }),
            |v: &mut Value| v["attached"] = json!(null),
            |v: &mut Value| v["attached"][0] = json!([0, S0A, 0]),
            |v: &mut Value| v["attached"][0]["replica_id"] = json!(-1),
            |v: &mut Value| v["event"] = json!("start"),
            |v: &mut Value| v["event"] = json!({ "kind": "Start", "id": "r0" }),
            |v: &mut Value| v["event"] = json!({ "kind": "complete", "id": "r0", "stage": 2 }),
            |v: &mut Value| v["event"] = json!({ "kind": "cancel", "id": "r0" }),
            |v: &mut Value| v["event"] = json!({ "kind": "start", "id": "r0", "stage": 0 }),
        ];
        for edit in edits {
            let mut v = step(json!({ "kind": "start", "id": "r0" }));
            edit(&mut v);
            cases.push(v);
        }
        for case in cases {
            assert_eq!(send(&mut s, &case), Err(Reject::Malformed), "{case}");
        }
        for raw in [
            "",
            "{",
            "null",
            "{\"kind\":\"Reset\",\"cursors\":[0]}",
            "\u{0}",
        ] {
            assert_eq!(
                Session::default().handle(raw.as_bytes()),
                Err(Reject::Malformed)
            );
        }
        for cursors in ["[0,0,0]", "[-1,0]", "[0.5,0]", "{\"0\":0,\"1\":0}"] {
            let line = format!("{{\"kind\":\"Reset\",\"cursors\":{cursors}}}");
            assert_eq!(
                Session::default().handle(line.as_bytes()),
                Err(Reject::Malformed)
            );
        }
        assert_eq!(Session::default().handle(b"\xff"), Err(Reject::Malformed));
    }

    #[test]
    fn duplicate_keys_are_rejected_at_any_depth() {
        let start = step(json!({ "kind": "start", "id": "r0" })).to_string();
        let cases = [
            start.replacen("{\"attached\"", "{\"kind\":\"Step\",\"attached\"", 1),
            start.replacen("\"id\":\"r0\"", "\"id\":\"r0\",\"id\":\"r1\"", 1),
            start.replacen("\"replica_id\":0", "\"replica_id\":0,\"replica_id\":1", 1),
            "{\"kind\":\"Reset\",\"cursors\":[0,0],\"cursors\":[1,1]}".to_owned(),
        ];
        for case in cases {
            assert_ne!(case, start);
            let mut s = reset([0, 0]);
            assert_eq!(s.handle(case.as_bytes()), Err(Reject::Malformed), "{case}");
        }
    }

    #[test]
    fn ambiguous_attachments_are_rejected() {
        let cases = [
            json!([{ "stage_id": 0, "input_addr": S0A, "replica_id": 0 },
                   { "stage_id": 0, "input_addr": S0A, "replica_id": 0 }]),
            json!([{ "stage_id": 0, "input_addr": S0A, "replica_id": 0 },
                   { "stage_id": 0, "input_addr": S0A, "replica_id": 1 }]),
            json!([{ "stage_id": 0, "input_addr": S0A, "replica_id": 0 },
                   { "stage_id": 0, "input_addr": S0B, "replica_id": 0 }]),
            json!([{ "stage_id": 2, "input_addr": S0A, "replica_id": 0 }]),
            json!([{ "stage_id": 0, "input_addr": " ", "replica_id": 0 }]),
        ];
        for case in cases {
            let mut s = reset([0, 0]);
            let mut v = step(json!({ "kind": "start", "id": "r0" }));
            v["attached"] = case.clone();
            assert_eq!(send(&mut s, &v), Err(Reject::Attachment), "{case}");
        }
        let mut s = reset([0, 0]);
        let mut v = step(json!({ "kind": "start", "id": "r0" }));
        v["attached"] = json!([{ "stage_id": 0, "input_addr": S0A, "replica_id": 0 },
                               { "stage_id": 1, "input_addr": S1X, "replica_id": 0 }]);
        assert!(send(&mut s, &v).is_ok());
    }

    #[test]
    fn attachment_rejects_before_any_state_change() {
        let mut s = Session::with_limits(1, 1);
        assert_eq!(
            send(&mut s, &json!({ "kind": "Reset", "cursors": [0, 0] })),
            Ok(vec![])
        );
        for bad in [
            json!({ "stage_id": 9, "input_addr": "tcp://unused:7000", "replica_id": 7 }),
            json!({ "stage_id": 0, "input_addr": "", "replica_id": 7 }),
        ] {
            let mut v = step(json!({ "kind": "bind", "id": "x", "stage": 0, "input_addr": "" }));
            v["frame"] = json!("[]");
            v["attached"].as_array_mut().unwrap().push(bad.clone());
            assert_eq!(send(&mut s, &v), Err(Reject::Attachment), "{bad}");
        }
        let actions = send(&mut s, &step(json!({ "kind": "start", "id": "r0" }))).unwrap();
        assert_eq!(actions[1]["kind"], json!("submit"));
    }

    #[test]
    fn blank_identifiers_are_rejected() {
        for event in [
            json!({ "kind": "start", "id": "" }),
            json!({ "kind": "start", "id": " \t" }),
            json!({ "kind": "bind", "id": "r0", "stage": 0, "input_addr": "" }),
        ] {
            let mut s = reset([0, 0]);
            assert_eq!(
                send(&mut s, &step(event.clone())),
                Err(Reject::Event),
                "{event}"
            );
        }
    }

    #[test]
    fn invalid_frames_are_rejected() {
        for frame in [
            "".to_owned(),
            "[]".to_owned(),
            "{\"replicas\": [], \"timestamp\": 1.0, \"extra\": 1}".to_owned(),
            frame().replacen("\"up\"", "\"maybe\"", 1),
        ] {
            let mut s = reset([0, 0]);
            let mut v = step(json!({ "kind": "start", "id": "r0" }));
            v["frame"] = json!(frame);
            assert_eq!(send(&mut s, &v), Err(Reject::Frame), "{frame}");
        }
    }

    #[test]
    fn empty_snapshot_defers() {
        let mut s = reset([0, 0]);
        let mut v = step(json!({ "kind": "start", "id": "r0" }));
        v["frame"] = json!("{\"replicas\": [], \"timestamp\": 1.0}");
        let actions = send(&mut s, &v).unwrap();
        assert_eq!(
            actions.last().unwrap(),
            &json!({ "kind": "deferred", "id": "r0", "stage": 0 })
        );
    }

    #[test]
    fn steps_and_requests_are_bounded() {
        let mut s = Session::with_limits(2, 8);
        assert_eq!(
            send(&mut s, &json!({ "kind": "Reset", "cursors": [0, 0] })),
            Ok(vec![])
        );
        for id in ["a", "b"] {
            assert!(send(&mut s, &step(json!({ "kind": "start", "id": id }))).is_ok());
        }
        let next = step(json!({ "kind": "complete", "id": "a", "stage": 0 }));
        assert_eq!(send(&mut s, &next), Err(Reject::StepLimit));

        let mut s = Session::with_limits(8, 1);
        assert_eq!(
            send(&mut s, &json!({ "kind": "Reset", "cursors": [0, 0] })),
            Ok(vec![])
        );
        assert!(send(&mut s, &step(json!({ "kind": "start", "id": "a" }))).is_ok());
        assert!(send(
            &mut s,
            &step(json!({ "kind": "complete", "id": "a", "stage": 0 }))
        )
        .is_ok());
        assert_eq!(
            send(&mut s, &step(json!({ "kind": "start", "id": "b" }))),
            Err(Reject::RequestLimit)
        );
    }

    #[test]
    fn labels_are_static() {
        let all = [
            Reject::LineTooLong,
            Reject::UnterminatedLine,
            Reject::Malformed,
            Reject::ResetRequired,
            Reject::DuplicateReset,
            Reject::StepLimit,
            Reject::RequestLimit,
            Reject::Attachment,
            Reject::Event,
            Reject::Frame,
            Reject::Unavailable,
            Reject::Io,
        ];
        let labels: HashSet<_> = all.iter().map(|r| r.label()).collect();
        assert_eq!(labels.len(), all.len());
        assert!(labels
            .iter()
            .all(|l| l.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')));
    }
}
