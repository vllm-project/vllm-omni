// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#![cfg(feature = "replay")]

use std::collections::BTreeMap;
use std::process::Command;

use omni_orchestrator::replay::{replay_bytes, ReplayError};
use omni_wire_schema::legacy_json::{encode, ReplicaInfo, ReplicaList, ReplicaStatus};
use omni_wire_schema::replay::{Attachment, Step, TraceV1};
use omni_wire_schema::snapshot_digest;
use serde_json::{json, Value};

fn info(stage: u32, addr: &str, status: ReplicaStatus) -> ReplicaInfo {
    ReplicaInfo {
        input_addr: addr.into(),
        output_addr: format!("{addr}-out"),
        stage_id: stage,
        status,
        queue_length: 0,
        last_heartbeat: 1.5,
        registered_at: 1.0,
    }
}

struct Builder {
    trace: TraceV1,
    attached: Vec<Attachment>,
}

impl Builder {
    fn new() -> Self {
        let attached = [(0, "tcp://a0", 0), (0, "tcp://a1", 1), (1, "tcp://b0", 5)]
            .into_iter()
            .map(|(stage_id, addr, replica_id)| Attachment {
                stage_id,
                input_addr: addr.into(),
                replica_id,
            })
            .collect();
        let trace = TraceV1 {
            version: 1,
            snapshots: BTreeMap::new(),
            cursors: BTreeMap::new(),
            steps: vec![],
        };
        Self { trace, attached }
    }

    fn snapshot(&mut self, replicas: Vec<ReplicaInfo>) -> String {
        let bytes = encode(&ReplicaList {
            replicas,
            timestamp: 2.0,
        })
        .unwrap();
        let digest = snapshot_digest(&bytes);
        self.trace
            .snapshots
            .insert(digest.clone(), String::from_utf8(bytes).unwrap());
        digest
    }

    fn healthy(&mut self) -> String {
        self.snapshot(vec![
            info(0, "tcp://a0", ReplicaStatus::Up),
            info(0, "tcp://a1", ReplicaStatus::Up),
            info(1, "tcp://b0", ReplicaStatus::Up),
        ])
    }

    fn step(&mut self, snapshot: &str, event: Value, expected: Vec<Value>) -> &mut Self {
        let time_ms = 10 * self.trace.steps.len() as u64;
        self.trace.steps.push(Step {
            time_ms,
            snapshot: snapshot.into(),
            attached: self.attached.clone(),
            event,
            expected,
        });
        self
    }

    fn bytes(&self) -> Vec<u8> {
        serde_json::to_vec(&self.trace).unwrap()
    }
}

fn golden() -> Builder {
    let mut b = Builder::new();
    b.trace.cursors.insert(0, 1);
    let ok = b.healthy();
    let s1_down = b.snapshot(vec![
        info(0, "tcp://a0", ReplicaStatus::Up),
        info(0, "tcp://a1", ReplicaStatus::Up),
        info(1, "tcp://b0", ReplicaStatus::Error),
    ]);
    b.step(&ok, json!({"kind":"start","id":"r"}), vec![
        json!({"kind":"route","id":"r","stage":0,"candidates":["tcp://a0","tcp://a1"],"selected":"tcp://a1"}),
        json!({"kind":"submit","id":"r","stage":0,"replica_id":1}),
    ])
    .step(&ok, json!({"kind":"start","id":"s"}), vec![
        json!({"kind":"route","id":"s","stage":0,"candidates":["tcp://a0","tcp://a1"],"selected":"tcp://a0"}),
        json!({"kind":"submit","id":"s","stage":0,"replica_id":0}),
    ])
    .step(&s1_down, json!({"kind":"complete","id":"r","stage":0}), vec![
        json!({"kind":"route","id":"r","stage":1,"candidates":[],"selected":null}),
        json!({"kind":"deferred","id":"r","stage":1}),
    ])
    .step(&ok, json!({"kind":"complete","id":"r","stage":0}), vec![
        json!({"kind":"route","id":"r","stage":1,"candidates":["tcp://b0"],"selected":"tcp://b0"}),
        json!({"kind":"submit","id":"r","stage":1,"replica_id":5}),
    ])
    .step(&ok, json!({"kind":"complete","id":"s","stage":0}), vec![
        json!({"kind":"route","id":"s","stage":1,"candidates":["tcp://b0"],"selected":"tcp://b0"}),
        json!({"kind":"submit","id":"s","stage":1,"replica_id":5}),
    ])
    .step(&ok, json!({"kind":"cancel","id":"s","rpc_id":"c"}), vec![
        json!({"kind":"abort","id":"s","stage":0}),
        json!({"kind":"abort","id":"s","stage":1}),
    ])
    .step(&ok, json!({"kind":"cancel","id":"s","rpc_id":null}), vec![])
    .step(&ok, json!({"kind":"complete","id":"s","stage":1}), vec![])
    .step(&ok, json!({"kind":"aborted","id":"s","partial":"tokens","error":null}), vec![
        json!({"kind":"release","id":"s"}),
        json!({"kind":"terminal","id":"s","status":"cancelled"}),
        json!({"kind":"ack","id":"s","rpc_id":"c","partial":"tokens","error":null}),
    ])
    .step(&ok, json!({"kind":"complete","id":"r","stage":1}), vec![
        json!({"kind":"release","id":"r"}),
        json!({"kind":"terminal","id":"r","status":"completed"}),
    ]);
    b
}

#[test]
fn golden_trace_matches_and_is_deterministic() {
    let bytes = golden().bytes();
    let first = replay_bytes(&bytes).unwrap();
    assert_eq!((first.steps, first.actions), (10, 17));
    assert_eq!(replay_bytes(&bytes).unwrap(), first);
}

#[test]
fn mismatch_reports_step_and_first_differing_action() {
    let mut b = golden();
    b.trace.steps[1].expected[1]["replica_id"] = json!(1);
    let err = replay_bytes(&b.bytes()).unwrap_err();
    let ReplayError::Mismatch(m) = &err else {
        panic!("{err}")
    };
    assert_eq!((m.step, m.index, m.time_ms), (1, 1, 10));
    let text = err.to_string();
    assert!(
        text.contains("step 1") && text.contains("action #1"),
        "{text}"
    );
    assert!(
        text.contains(r#""replica_id":0"#) && text.contains(r#""replica_id":1"#),
        "{text}"
    );
}

#[test]
fn missing_and_extra_expected_actions_are_mismatches() {
    let mut b = golden();
    b.trace.steps[9].expected.pop();
    let Err(ReplayError::Mismatch(m)) = replay_bytes(&b.bytes()) else {
        panic!()
    };
    assert_eq!((m.step, m.index), (9, 1));

    let mut b = golden();
    b.trace.steps[6]
        .expected
        .push(json!({"kind":"abort","id":"s","stage":0}));
    let Err(ReplayError::Mismatch(m)) = replay_bytes(&b.bytes()) else {
        panic!()
    };
    assert_eq!((m.step, m.index), (6, 0));
}

#[test]
fn expected_actions_never_drive_the_core() {
    let mut b = golden();
    let wrong = b.trace.steps[3].expected.clone();
    b.trace.steps[2].expected = wrong;
    assert!(matches!(replay_bytes(&b.bytes()), Err(ReplayError::Mismatch(m)) if m.step == 2));
}

#[test]
fn trace_may_end_at_deferred() {
    let mut b = Builder::new();
    let none = b.snapshot(vec![info(0, "tcp://a0", ReplicaStatus::Down)]);
    b.step(
        &none,
        json!({"kind":"start","id":"r"}),
        vec![
            json!({"kind":"route","id":"r","stage":0,"candidates":[],"selected":null}),
            json!({"kind":"deferred","id":"r","stage":0}),
        ],
    );
    assert_eq!(replay_bytes(&b.bytes()).unwrap().actions, 2);
}

#[test]
fn incomplete_trace_rejected() {
    let mut b = golden();
    b.trace.steps.pop();
    let err = replay_bytes(&b.bytes()).unwrap_err();
    assert!(
        matches!(&err, ReplayError::Incomplete(msg) if msg.contains('r')),
        "{err}"
    );
}

#[test]
fn invalid_inputs_rejected() {
    let mut b = golden();
    b.trace.steps[0].event = json!({"kind":"start","id":"r","bogus":true});
    assert!(matches!(
        replay_bytes(&b.bytes()),
        Err(ReplayError::Step { step: 0, .. })
    ));

    let mut b = golden();
    b.trace.steps[2].event = json!({"kind":"complete","id":"r","stage":7});
    assert!(matches!(
        replay_bytes(&b.bytes()),
        Err(ReplayError::Step { step: 2, .. })
    ));

    let mut b = golden();
    b.trace.cursors.insert(3, 0);
    assert!(matches!(
        replay_bytes(&b.bytes()),
        Err(ReplayError::Cursor(_))
    ));

    let mut b = golden();
    b.trace.cursors.insert(2, usize::MAX);
    assert!(matches!(
        replay_bytes(&b.bytes()),
        Err(ReplayError::Cursor(_))
    ));

    let mut b = golden();
    b.trace.steps[0].event = json!({"kind":"bind","id":"r","stage":2,"input_addr":"tcp://a0"});
    assert!(matches!(
        replay_bytes(&b.bytes()),
        Err(ReplayError::Step { step: 0, .. })
    ));

    let mut b = golden();
    b.trace.version = 2;
    assert!(matches!(
        replay_bytes(&b.bytes()),
        Err(ReplayError::Trace(_))
    ));

    let mut b = golden();
    let dup = b.trace.steps[0].attached[0].clone();
    b.trace.steps[0].attached.push(dup);
    assert!(matches!(
        replay_bytes(&b.bytes()),
        Err(ReplayError::Trace(_))
    ));

    for (stage_id, input_addr) in [(9, "tcp://unused"), (0, ""), (0, " \t")] {
        let mut b = golden();
        b.trace.steps[0].attached.push(Attachment {
            stage_id,
            input_addr: input_addr.into(),
            replica_id: 7,
        });
        assert!(
            matches!(
                replay_bytes(&b.bytes()),
                Err(ReplayError::Step { step: 0, .. })
            ),
            "{stage_id} {input_addr:?}"
        );
    }

    let mut b = golden();
    b.trace.steps[3].time_ms = 0;
    assert!(matches!(
        replay_bytes(&b.bytes()),
        Err(ReplayError::Trace(_))
    ));

    let mut b = golden();
    let key = b.trace.steps[0].snapshot.clone();
    let tampered = b.trace.snapshots[&key].replace("tcp://a1", "tcp://zz");
    b.trace.snapshots.insert(key, tampered);
    assert!(matches!(
        replay_bytes(&b.bytes()),
        Err(ReplayError::Trace(_))
    ));

    assert!(matches!(
        replay_bytes(b"{not json"),
        Err(ReplayError::Trace(_))
    ));
}

#[test]
fn missing_nullable_event_keys_rejected() {
    for (step, key) in [(5, "rpc_id"), (6, "rpc_id"), (8, "partial"), (8, "error")] {
        let mut b = golden();
        let removed = b.trace.steps[step]
            .event
            .as_object_mut()
            .unwrap()
            .remove(key);
        assert!(removed.is_some(), "golden step {step} lacks {key}");
        let err = replay_bytes(&b.bytes()).unwrap_err();
        assert!(
            matches!(&err, ReplayError::Step { step: s, reason }
                if *s == step && reason.contains(&format!("missing field `{key}`"))),
            "{step}/{key}: {err}"
        );
    }
    let mut b = golden();
    b.trace.steps[5].event["rpc_id"] = Value::Null;
    b.trace.steps[8].event["partial"] = Value::Null;
    b.trace.steps[8].expected = vec![
        json!({"kind":"release","id":"s"}),
        json!({"kind":"terminal","id":"s","status":"cancelled"}),
    ];
    replay_bytes(&b.bytes()).unwrap();
}

#[test]
fn unattached_replica_is_not_a_candidate() {
    let mut b = Builder::new();
    b.attached.retain(|a| a.input_addr != "tcp://a0");
    let ok = b.healthy();
    b.step(&ok, json!({"kind":"start","id":"r"}), vec![
        json!({"kind":"route","id":"r","stage":0,"candidates":["tcp://a1"],"selected":"tcp://a1"}),
        json!({"kind":"submit","id":"r","stage":0,"replica_id":1}),
    ])
    .step(&ok, json!({"kind":"fail","id":"r","stage":0}), failed("r"));
    replay_bytes(&b.bytes()).unwrap();
}

fn failed(id: &str) -> Vec<Value> {
    vec![
        json!({"kind":"abort","id":id,"stage":0}),
        json!({"kind":"abort","id":id,"stage":1}),
        json!({"kind":"release","id":id}),
        json!({"kind":"terminal","id":id,"status":"failed"}),
    ]
}

#[test]
fn wrong_expected_contents_fail_replay() {
    let cases: [(usize, usize, &str, Value); 4] = [
        (8, 1, "status", json!("failed")),
        (8, 2, "partial", Value::Null),
        (0, 0, "candidates", json!(["tcp://a1", "tcp://a0"])),
        (0, 0, "kind", json!("submit")),
    ];
    for (step, index, field, value) in cases {
        let mut b = golden();
        b.trace.steps[step].expected[index][field] = value;
        let err = replay_bytes(&b.bytes()).unwrap_err();
        assert!(
            matches!(&err, ReplayError::Mismatch(m) if (m.step, m.index) == (step, index)),
            "{field}: {err}"
        );
    }
}

#[test]
fn blank_binding_is_rejected_even_when_it_causes_no_actions() {
    let mut b = Builder::new();
    let ok = b.healthy();
    b.step(
        &ok,
        json!({"kind":"bind","id":"r","stage":0,"input_addr":" \t"}),
        vec![],
    );
    assert!(matches!(
        replay_bytes(&b.bytes()),
        Err(ReplayError::Step { step: 0, .. })
    ));
}

#[test]
fn interleaved_bind_failure_and_cancellation_trace() {
    let mut b = Builder::new();
    let ok = b.healthy();
    let s1_down = b.snapshot(vec![
        info(0, "tcp://a0", ReplicaStatus::Up),
        info(0, "tcp://a1", ReplicaStatus::Up),
        info(1, "tcp://b0", ReplicaStatus::Down),
    ]);
    b.step(&ok, json!({"kind":"bind","id":"p","stage":0,"input_addr":"tcp://a1"}), vec![])
    .step(&ok, json!({"kind":"start","id":"p"}), vec![
        json!({"kind":"route","id":"p","stage":0,"candidates":["tcp://a0","tcp://a1"],"selected":"tcp://a1"}),
        json!({"kind":"submit","id":"p","stage":0,"replica_id":1}),
    ])
    .step(&ok, json!({"kind":"start","id":"q"}), vec![
        json!({"kind":"route","id":"q","stage":0,"candidates":["tcp://a0","tcp://a1"],"selected":"tcp://a0"}),
        json!({"kind":"submit","id":"q","stage":0,"replica_id":0}),
    ])
    .step(&ok, json!({"kind":"bind","id":"p","stage":1,"input_addr":"tcp://b0"}), vec![])
    .step(&s1_down, json!({"kind":"complete","id":"q","stage":0}), vec![
        json!({"kind":"route","id":"q","stage":1,"candidates":[],"selected":null}),
        json!({"kind":"deferred","id":"q","stage":1}),
    ])
    .step(&ok, json!({"kind":"complete","id":"p","stage":0}), vec![
        json!({"kind":"route","id":"p","stage":1,"candidates":["tcp://b0"],"selected":"tcp://b0"}),
        json!({"kind":"submit","id":"p","stage":1,"replica_id":5}),
    ])
    .step(&ok, json!({"kind":"cancel","id":"q","rpc_id":"cq"}), vec![
        json!({"kind":"abort","id":"q","stage":0}),
        json!({"kind":"abort","id":"q","stage":1}),
    ])
    .step(&ok, json!({"kind":"complete","id":"q","stage":0}), vec![])
    .step(&ok, json!({"kind":"lost","id":"p","stage":0,"replica_id":1}), failed("p"))
    .step(&ok, json!({"kind":"start","id":"r"}), vec![
        json!({"kind":"route","id":"r","stage":0,"candidates":["tcp://a0","tcp://a1"],"selected":"tcp://a1"}),
        json!({"kind":"submit","id":"r","stage":0,"replica_id":1}),
    ])
    .step(&ok, json!({"kind":"aborted","id":"q","partial":"t","error":null}), vec![
        json!({"kind":"release","id":"q"}),
        json!({"kind":"terminal","id":"q","status":"cancelled"}),
        json!({"kind":"ack","id":"q","rpc_id":"cq","partial":null,"error":null}),
    ])
    .step(&ok, json!({"kind":"complete","id":"r","stage":0}), vec![
        json!({"kind":"route","id":"r","stage":1,"candidates":["tcp://b0"],"selected":"tcp://b0"}),
        json!({"kind":"submit","id":"r","stage":1,"replica_id":5}),
    ])
    .step(&ok, json!({"kind":"cancel","id":"r","rpc_id":"cr"}), vec![
        json!({"kind":"abort","id":"r","stage":0}),
        json!({"kind":"abort","id":"r","stage":1}),
    ])
    .step(&ok, json!({"kind":"aborted","id":"r","partial":"t","error":"pool 1 abort failed"}), vec![
        json!({"kind":"terminal","id":"r","status":"failed"}),
        json!({"kind":"ack","id":"r","rpc_id":"cr","partial":null,"error":"pool 1 abort failed"}),
    ]);
    let report = replay_bytes(&b.bytes()).unwrap();
    assert_eq!((report.steps, report.actions), (14, 25));
}

fn cli(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_omni-replay"))
        .args(args)
        .output()
        .unwrap();
    let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
    (
        out.status.code().unwrap(),
        text(out.stdout),
        text(out.stderr),
    )
}

fn write_trace(name: &str, bytes: &[u8]) -> String {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, bytes).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn cli_exit_codes() {
    let good = write_trace("golden.json", &golden().bytes());
    let (code, out, _) = cli(&[&good]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("10 steps"), "{out}");

    let mut b = golden();
    b.trace.steps[4].expected.clear();
    let bad = write_trace("mismatch.json", &b.bytes());
    let (code, _, err) = cli(&[&bad]);
    assert_eq!(code, 1);
    assert!(err.contains("step 4") && err.contains("<none>"), "{err}");

    let invalid = write_trace("invalid.json", b"[]");
    assert_eq!(cli(&[&invalid]).0, 1);
    assert_eq!(cli(&[]).0, 2);
    assert_eq!(cli(&[&good, &good]).0, 2);
    assert_eq!(cli(&["/nonexistent/omni-trace.json"]).0, 2);
    assert_eq!(cli(&["--help"]).0, 0);
}

#[test]
fn trace_without_admission_rejected() {
    let empty = Builder::new();
    let mut orphan = Builder::new();
    let ok = orphan.healthy();
    orphan
        .step(&ok, json!({"kind":"cancel","id":"z","rpc_id":null}), vec![])
        .step(&ok, json!({"kind":"complete","id":"z","stage":0}), vec![])
        .step(
            &ok,
            json!({"kind":"bind","id":"z","stage":0,"input_addr":"tcp://a0"}),
            vec![],
        )
        .step(
            &ok,
            json!({"kind":"aborted","id":"z","partial":null,"error":null}),
            vec![],
        );
    for (name, b) in [("empty.json", empty), ("orphan.json", orphan)] {
        let err = replay_bytes(&b.bytes()).unwrap_err();
        assert!(
            matches!(&err, ReplayError::Incomplete(m) if m.contains("no request admitted")),
            "{name}: {err}"
        );
        let (code, out, err) = cli(&[&write_trace(name, &b.bytes())]);
        assert_eq!(code, 1, "{name}: {out}");
        assert!(err.contains("no request admitted"), "{name}: {err}");
    }
    let mut b = golden();
    let ok = b.trace.steps[0].snapshot.clone();
    b.step(&ok, json!({"kind":"cancel","id":"z","rpc_id":null}), vec![]);
    replay_bytes(&b.bytes()).unwrap();
}

#[test]
fn duplicate_step_keys_and_blank_ids_rejected() {
    let b = golden();
    let base = String::from_utf8(b.bytes()).unwrap();
    replay_bytes(base.as_bytes()).unwrap();
    let ev = b.trace.steps[1].event.to_string();
    let ex = b.trace.steps[1].expected[1].to_string();
    let prepend = |obj: &str, field: &str| format!("{{{field},{}", &obj[1..]);
    for (i, (from, field)) in [
        (&ev, r#""id":"q""#),
        (&ev, r#""kind":"cancel""#),
        (&ex, r#""replica_id":1"#),
        (&ex, r#""stage":1"#),
    ]
    .into_iter()
    .enumerate()
    {
        let dup = base.replacen(from.as_str(), &prepend(from, field), 1);
        assert_ne!(dup, base);
        let err = replay_bytes(dup.as_bytes()).unwrap_err();
        assert!(
            matches!(&err, ReplayError::Trace(m) if m.contains("duplicate key")),
            "{field}: {err}"
        );
        let (code, _, err) = cli(&[&write_trace(&format!("dup{i}.json"), dup.as_bytes())]);
        assert_eq!(code, 1, "{field}: {err}");
    }
    for id in ["", "  ", "\t"] {
        let mut b = golden();
        b.trace.steps[6].event["id"] = id.into();
        assert!(
            matches!(replay_bytes(&b.bytes()), Err(ReplayError::Trace(_))),
            "{id:?}"
        );
    }
}
