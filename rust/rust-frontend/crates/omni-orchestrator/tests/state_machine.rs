// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#![cfg(feature = "replay")]

use omni_orchestrator::replay::{
    Action, AttachmentError, ClusterView, Event, Invariants, Orchestrator, Phase, ReplicaView,
    Stage, TerminalStatus,
};
use serde_json::{json, Value};

fn rep(stage: u32, addr: &str, up: bool) -> ReplicaView {
    ReplicaView {
        stage_id: stage,
        input_addr: addr.into(),
        up,
    }
}

fn view(
    replicas: Vec<ReplicaView>,
    attached: impl IntoIterator<Item = (u32, String, u32)>,
) -> ClusterView {
    ClusterView::new(attached)
        .expect("valid attachments")
        .with_replicas(replicas)
}

fn cluster() -> ClusterView {
    view(
        vec![rep(0, "a0", true), rep(0, "a1", true), rep(1, "b0", true)],
        [
            (0, "a0".into(), 0),
            (0, "a1".into(), 1),
            (1, "b0".into(), 5),
        ],
    )
}

fn empty() -> ClusterView {
    ClusterView::default()
}

fn ev(v: Value) -> Event {
    serde_json::from_value(v).expect("valid event")
}

fn start(id: &str) -> Event {
    ev(json!({"kind": "start", "id": id}))
}
fn complete(id: &str, stage: u32) -> Event {
    ev(json!({"kind": "complete", "id": id, "stage": stage}))
}
fn fail(id: &str, stage: u32) -> Event {
    ev(json!({"kind": "fail", "id": id, "stage": stage}))
}
fn cancel(id: &str, rpc: Option<&str>) -> Event {
    ev(json!({"kind": "cancel", "id": id, "rpc_id": rpc}))
}
fn aborted(id: &str, partial: Option<&str>, error: Option<&str>) -> Event {
    ev(json!({"kind": "aborted", "id": id, "partial": partial, "error": error}))
}
fn lost(id: &str, stage: u32, replica: u32) -> Event {
    ev(json!({"kind": "lost", "id": id, "stage": stage, "replica_id": replica}))
}
fn bind(id: &str, stage: u32, addr: &str) -> Event {
    ev(json!({"kind": "bind", "id": id, "stage": stage, "input_addr": addr}))
}

fn to_json(actions: &[Action]) -> Vec<Value> {
    actions
        .iter()
        .map(|a| serde_json::to_value(a).unwrap())
        .collect()
}

struct Harness {
    core: Orchestrator,
    inv: Invariants,
}

impl Harness {
    fn new() -> Self {
        Self {
            core: Orchestrator::new(),
            inv: Invariants::default(),
        }
    }

    fn step(&mut self, view: &ClusterView, event: Event) -> Vec<Value> {
        let actions = self.core.handle(view, event);
        for a in &actions {
            self.inv
                .observe(a)
                .unwrap_or_else(|e| panic!("invariant: {e}"));
        }
        self.inv.end_batch().unwrap();
        to_json(&actions)
    }

    fn on(&mut self, event: Event) -> Vec<Value> {
        self.step(&cluster(), event)
    }
}

fn route(id: &str, stage: u32, candidates: &[&str], selected: Option<&str>) -> Value {
    json!({"kind": "route", "id": id, "stage": stage, "candidates": candidates, "selected": selected})
}
fn submit(id: &str, stage: u32, replica: u32) -> Value {
    json!({"kind": "submit", "id": id, "stage": stage, "replica_id": replica})
}
fn deferred(id: &str, stage: u32) -> Value {
    json!({"kind": "deferred", "id": id, "stage": stage})
}
fn abort(id: &str, stage: u32) -> Value {
    json!({"kind": "abort", "id": id, "stage": stage})
}
fn release(id: &str) -> Value {
    json!({"kind": "release", "id": id})
}
fn terminal(id: &str, status: &str) -> Value {
    json!({"kind": "terminal", "id": id, "status": status})
}
fn ack(id: &str, rpc: &str, partial: Option<&str>, error: Option<&str>) -> Value {
    json!({"kind": "ack", "id": id, "rpc_id": rpc, "partial": partial, "error": error})
}
fn partial(id: &str, value: &str) -> Value {
    json!({"kind": "partial", "id": id, "value": value})
}

fn failed(id: &str) -> Vec<Value> {
    vec![
        abort(id, 0),
        abort(id, 1),
        release(id),
        terminal(id, "failed"),
    ]
}

const S0: &[&str] = &["a0", "a1"];
const S1: &[&str] = &["b0"];

fn run_to_stage1(h: &mut Harness, id: &str) {
    h.on(start(id));
    h.on(complete(id, 0));
    assert_eq!(
        h.core.phase(id),
        Some(Phase::Running {
            stage: Stage::One,
            replica_id: 5
        })
    );
}

#[test]
fn success_path_and_late_events_ignored() {
    let mut h = Harness::new();
    assert_eq!(
        h.on(start("r")),
        vec![route("r", 0, S0, Some("a0")), submit("r", 0, 0)]
    );
    assert_eq!(h.on(start("r")), Vec::<Value>::new(), "no duplicate submit");
    assert_eq!(
        h.on(complete("r", 1)),
        Vec::<Value>::new(),
        "stage 1 not running yet"
    );
    assert_eq!(
        h.on(complete("r", 0)),
        vec![route("r", 1, S1, Some("b0")), submit("r", 1, 5)]
    );
    assert_eq!(
        h.on(complete("r", 0)),
        Vec::<Value>::new(),
        "no duplicate stage 1 submit"
    );
    assert_eq!(
        h.on(complete("r", 1)),
        vec![release("r"), terminal("r", "completed")]
    );
    for late in [
        complete("r", 1),
        fail("r", 1),
        lost("r", 1, 5),
        aborted("r", Some("x"), None),
        start("r"),
    ] {
        assert_eq!(h.on(late), Vec::<Value>::new());
    }
    assert_eq!(
        h.core.phase("r"),
        Some(Phase::Finished(TerminalStatus::Completed))
    );
    h.inv.finish().unwrap();
}

#[test]
fn stage_failures_abort_every_pool_then_release() {
    let mut h = Harness::new();
    h.on(start("a"));
    assert_eq!(
        h.on(fail("a", 1)),
        Vec::<Value>::new(),
        "stage 1 never submitted"
    );
    assert_eq!(h.on(fail("a", 0)), failed("a"));
    assert_eq!(h.on(fail("a", 0)), Vec::<Value>::new());

    run_to_stage1(&mut h, "b");
    assert_eq!(h.on(fail("b", 1)), failed("b"));
    assert_eq!(h.on(complete("b", 1)), Vec::<Value>::new());

    run_to_stage1(&mut h, "c");
    assert_eq!(h.on(fail("c", 0)), failed("c"));
    h.inv.finish().unwrap();
}

#[test]
fn stale_fail_for_unsubmitted_stage_ignored() {
    let mut h = Harness::new();
    h.step(&empty(), start("r"));
    assert_eq!(h.on(fail("r", 0)), Vec::<Value>::new());
    assert_eq!(h.on(lost("r", 0, 0)), Vec::<Value>::new());
    assert_eq!(h.core.phase("r"), Some(Phase::Deferred(Stage::Zero)));
    h.on(start("r"));
    h.step(&empty(), complete("r", 0));
    assert_eq!(h.on(fail("r", 1)), Vec::<Value>::new());
    assert_eq!(h.on(lost("r", 1, 5)), Vec::<Value>::new());
    assert_eq!(h.core.phase("r"), Some(Phase::Deferred(Stage::One)));
    assert_eq!(h.on(fail("r", 0)), failed("r"));
    h.inv.finish().unwrap();
}

#[test]
fn replica_loss_matches_any_submitted_stage() {
    let mut h = Harness::new();
    run_to_stage1(&mut h, "r");
    assert_eq!(h.on(lost("r", 1, 4)), Vec::<Value>::new(), "other replica");
    assert_eq!(
        h.on(lost("r", 0, 1)),
        Vec::<Value>::new(),
        "not the stage 0 replica"
    );
    assert_eq!(
        h.on(lost("r", 0, 0)),
        failed("r"),
        "stage 0 binding lost while stage 1 runs"
    );
    assert_eq!(
        h.on(lost("r", 1, 5)),
        Vec::<Value>::new(),
        "no duplicate cleanup"
    );
    assert_eq!(h.on(lost("unknown", 0, 0)), Vec::<Value>::new());

    run_to_stage1(&mut h, "s");
    assert_eq!(h.on(lost("s", 1, 5)), failed("s"));
    h.inv.finish().unwrap();
}

#[test]
fn stage0_loss_while_stage1_deferred_fails() {
    let mut h = Harness::new();
    h.on(start("r"));
    h.step(&empty(), complete("r", 0));
    assert_eq!(h.on(lost("r", 0, 0)), failed("r"));
    assert_eq!(
        h.on(complete("r", 0)),
        Vec::<Value>::new(),
        "late retry ignored"
    );
    h.inv.finish().unwrap();
}

#[test]
fn deferred_routes_are_retryable() {
    let mut h = Harness::new();
    assert_eq!(
        h.step(&empty(), start("r")),
        vec![route("r", 0, &[], None), deferred("r", 0)]
    );
    assert_eq!(h.core.phase("r"), Some(Phase::Deferred(Stage::Zero)));
    h.inv.finish().expect("trace may end at Deferred");

    assert_eq!(
        h.step(&cluster(), start("r")),
        vec![route("r", 0, S0, Some("a0")), submit("r", 0, 0)]
    );

    let s1_down = view(
        vec![rep(0, "a0", true), rep(1, "b0", false)],
        [(0, "a0".into(), 0), (1, "b0".into(), 5)],
    );
    assert_eq!(
        h.step(&s1_down, complete("r", 0)),
        vec![route("r", 1, &[], None), deferred("r", 1)]
    );
    assert_eq!(
        h.step(&s1_down, start("r")),
        Vec::<Value>::new(),
        "start does not retry stage 1"
    );
    assert_eq!(h.step(&s1_down, complete("r", 1)), Vec::<Value>::new());
    h.inv.finish().unwrap();
    assert_eq!(
        h.on(complete("r", 0)),
        vec![route("r", 1, S1, Some("b0")), submit("r", 1, 5)]
    );
    assert_eq!(
        h.on(complete("r", 1)),
        vec![release("r"), terminal("r", "completed")]
    );
}

#[test]
fn cluster_view_rejects_ambiguous_attachments() {
    let attach = |items: &[(u32, &str, u32)]| {
        ClusterView::new(items.iter().map(|&(s, a, id)| (s, a.to_string(), id)))
    };
    let dup_slot = AttachmentError::DuplicateSlot {
        stage: 0,
        replica_id: 0,
    };
    let dup_addr = AttachmentError::DuplicateAddress {
        stage: 0,
        input_addr: "a0".into(),
    };
    for (items, err) in [
        (&[(0, "a0", 0), (0, "a1", 0)][..], dup_slot),
        (&[(0, "a0", 0), (0, "a0", 1)][..], dup_addr.clone()),
        (&[(0, "a0", 0), (0, "a0", 0)][..], dup_addr),
        (&[(9, "a0", 0)][..], AttachmentError::UnknownStage(9)),
        (
            &[(0, "a0", 0), (1, " \t", 1)][..],
            AttachmentError::BlankAddress(1),
        ),
    ] {
        assert_eq!(attach(items), Err(err), "{items:?}");
    }

    // The same slot, or the same address, may be attached once in each stage.
    let shared = attach(&[(0, "a0", 0), (1, "b0", 0), (1, "a0", 1)])
        .unwrap()
        .with_replicas(vec![rep(0, "a0", true), rep(1, "b0", true)]);
    let mut h = Harness::new();
    assert_eq!(
        h.step(&shared, start("r")),
        vec![route("r", 0, &["a0"], Some("a0")), submit("r", 0, 0)]
    );
    assert_eq!(
        h.step(&shared, complete("r", 0)),
        vec![route("r", 1, &["b0"], Some("b0")), submit("r", 1, 0)]
    );
}

#[test]
fn finished_id_is_not_readmitted() {
    let mut h = Harness::new();
    h.on(start("r"));
    assert_eq!(h.on(fail("r", 0)), failed("r"));
    assert_eq!(h.on(start("r")), Vec::<Value>::new());
    assert_eq!(h.on(bind("r", 0, "a1")), Vec::<Value>::new());
}

#[test]
fn unattached_and_down_replicas_never_selected() {
    let view = view(
        vec![
            rep(0, "down", false),
            rep(0, "unattached", true),
            rep(0, "ok", true),
        ],
        [
            (0, "down".into(), 1),
            (0, "ok".into(), 2),
            (1, "unattached".into(), 3),
        ],
    );
    let mut h = Harness::new();
    for id in ["x", "y"] {
        assert_eq!(
            h.step(&view, start(id)),
            vec![route(id, 0, &["ok"], Some("ok")), submit(id, 0, 2)]
        );
    }
}

#[test]
fn round_robin_across_requests_with_per_stage_cursor() {
    let mut core = Orchestrator::with_cursors([(Stage::Zero, 3), (Stage::One, 7)]);
    let view = view(
        vec![
            rep(0, "a0", true),
            rep(0, "a1", true),
            rep(1, "b0", true),
            rep(1, "b1", true),
        ],
        [
            (0, "a0".into(), 0),
            (0, "a1".into(), 1),
            (1, "b0".into(), 5),
            (1, "b1".into(), 6),
        ],
    );
    let picks: Vec<Value> = ["p", "q", "r"]
        .into_iter()
        .flat_map(|id| core.handle(&view, start(id)))
        .filter_map(|a| match a {
            Action::Submit { replica_id, .. } => Some(json!(replica_id)),
            _ => None,
        })
        .collect();
    assert_eq!(picks, vec![json!(1), json!(0), json!(1)]);

    let s1: Vec<Value> = ["q", "p"]
        .into_iter()
        .flat_map(|id| to_json(&core.handle(&view, complete(id, 0))))
        .filter(|a| a["kind"] == "submit")
        .map(|a| a["replica_id"].clone())
        .collect();
    assert_eq!(s1, vec![json!(6), json!(5)]);
}

#[test]
fn cursor_at_usize_max_wraps_without_overflow() {
    let mut core = Orchestrator::with_cursors([(Stage::Zero, usize::MAX)]);
    let picks: Vec<Value> = ["p", "q", "r"]
        .into_iter()
        .flat_map(|id| to_json(&core.handle(&cluster(), start(id))))
        .filter(|a| a["kind"] == "submit")
        .map(|a| a["replica_id"].clone())
        .collect();
    assert_eq!(picks, vec![json!(1), json!(0), json!(1)]);
}

#[test]
fn seeded_binding_wins_over_cursor_without_advancing_it() {
    let mut h = Harness::new();
    assert_eq!(h.on(bind("r", 0, "a1")), Vec::<Value>::new());
    assert_eq!(h.core.phase("r"), None, "bind does not admit");
    assert_eq!(
        h.on(start("r")),
        vec![route("r", 0, S0, Some("a1")), submit("r", 0, 1)]
    );
    assert_eq!(
        h.on(start("s")),
        vec![route("s", 0, S0, Some("a0")), submit("s", 0, 0)]
    );
    assert_eq!(
        h.on(start("t")),
        vec![route("t", 0, S0, Some("a1")), submit("t", 0, 1)]
    );
}

#[test]
fn cancel_before_admission_drops_seeded_binding() {
    for rpc in [Some("c"), None] {
        let mut h = Harness::new();
        h.on(bind("x", 0, "a1"));
        let expected = rpc.map_or_else(Vec::new, |r| vec![ack("x", r, None, None)]);
        assert_eq!(h.on(cancel("x", rpc)), expected, "rpc {rpc:?}");
        assert_eq!(h.core.phase("x"), None, "cancel does not admit");
        assert_eq!(
            h.on(start("x")),
            vec![route("x", 0, S0, Some("a0")), submit("x", 0, 0)],
            "rpc {rpc:?}: seeded a1 was released"
        );
        assert_eq!(
            h.on(complete("x", 0)),
            vec![route("x", 1, S1, Some("b0")), submit("x", 1, 5)]
        );
        assert_eq!(
            h.on(complete("x", 1)),
            vec![release("x"), terminal("x", "completed")]
        );
        h.inv.finish().unwrap();
    }
}

#[test]
fn stale_seeded_binding_is_evicted_and_reselected() {
    let mut h = Harness::new();
    h.on(bind("r", 0, "gone"));
    h.on(bind("r", 1, "b0"));
    assert_eq!(
        h.on(start("r")),
        vec![route("r", 0, S0, Some("a0")), submit("r", 0, 0)]
    );
    assert_eq!(
        h.on(complete("r", 0)),
        vec![route("r", 1, S1, Some("b0")), submit("r", 1, 5)]
    );
    assert_eq!(
        h.on(start("s")),
        vec![route("s", 0, S0, Some("a1")), submit("s", 0, 1)],
        "evicted seed advanced the cursor once"
    );
}

#[test]
fn bind_ignored_once_active() {
    let mut h = Harness::new();
    h.step(&empty(), start("r"));
    assert_eq!(h.on(bind("r", 0, "a1")), Vec::<Value>::new());
    assert_eq!(
        h.on(start("r")),
        vec![route("r", 0, S0, Some("a0")), submit("r", 0, 0)]
    );
    assert_eq!(h.on(bind("r", 0, "a1")), Vec::<Value>::new());
    assert_eq!(h.on(bind("r", 1, "nowhere")), Vec::<Value>::new());
    assert_eq!(
        h.on(complete("r", 0)),
        vec![route("r", 1, S1, Some("b0")), submit("r", 1, 5)]
    );
    assert!(serde_json::from_value::<Event>(
        json!({"kind": "bind", "id": "r", "stage": 2, "input_addr": "a0"})
    )
    .is_err());
}

#[test]
fn deferred_route_does_not_advance_cursor() {
    let mut h = Harness::new();
    h.step(&empty(), start("x"));
    assert_eq!(
        h.on(start("y")),
        vec![route("y", 0, S0, Some("a0")), submit("y", 0, 0)]
    );
    assert_eq!(
        h.on(start("x")),
        vec![route("x", 0, S0, Some("a1")), submit("x", 0, 1)]
    );
}

#[test]
fn cancel_during_final_stage_rpc_gets_partial() {
    let mut h = Harness::new();
    run_to_stage1(&mut h, "r");
    assert_eq!(
        h.on(cancel("r", Some("c"))),
        vec![abort("r", 0), abort("r", 1)]
    );
    assert_eq!(h.core.phase("r"), Some(Phase::Aborting));
    assert_eq!(
        h.on(complete("r", 1)),
        Vec::<Value>::new(),
        "late output suppressed"
    );
    assert_eq!(
        h.on(lost("r", 1, 5)),
        Vec::<Value>::new(),
        "no cleanup while aborting"
    );
    assert_eq!(
        h.on(aborted("r", Some("tokens"), None)),
        vec![
            release("r"),
            terminal("r", "cancelled"),
            ack("r", "c", Some("tokens"), None)
        ]
    );
    assert_eq!(
        h.on(aborted("r", Some("tokens"), None)),
        Vec::<Value>::new()
    );
    h.inv.finish().unwrap();
}

#[test]
fn fire_and_forget_cancel_emits_partial_output() {
    let mut h = Harness::new();
    run_to_stage1(&mut h, "r");
    assert_eq!(h.on(cancel("r", None)), vec![abort("r", 0), abort("r", 1)]);
    assert_eq!(
        h.on(aborted("r", Some("tokens"), None)),
        vec![
            release("r"),
            terminal("r", "cancelled"),
            partial("r", "tokens")
        ]
    );
}

#[test]
fn partial_dropped_unless_final_stage_was_running() {
    let mut h = Harness::new();
    h.on(start("r"));
    h.on(cancel("r", Some("c")));
    assert_eq!(
        h.on(aborted("r", Some("tokens"), None)),
        vec![
            release("r"),
            terminal("r", "cancelled"),
            ack("r", "c", None, None)
        ]
    );
    let mut h = Harness::new();
    h.on(start("d"));
    h.step(&empty(), complete("d", 0));
    assert_eq!(h.on(cancel("d", None)), vec![abort("d", 0), abort("d", 1)]);
    assert_eq!(
        h.on(complete("d", 0)),
        Vec::<Value>::new(),
        "no stage 1 retry after cancel"
    );
    assert_eq!(
        h.on(aborted("d", Some("tokens"), None)),
        vec![release("d"), terminal("d", "cancelled")]
    );
    h.inv.finish().unwrap();
}

#[test]
fn repeated_cancel_single_abort_every_rpc_unblocked() {
    let mut h = Harness::new();
    run_to_stage1(&mut h, "r");
    assert_eq!(
        h.on(cancel("r", Some("c1"))),
        vec![abort("r", 0), abort("r", 1)]
    );
    assert_eq!(h.on(cancel("r", Some("c2"))), Vec::<Value>::new());
    assert_eq!(h.on(cancel("r", None)), Vec::<Value>::new());
    assert_eq!(
        h.on(cancel("r", Some("c1"))),
        Vec::<Value>::new(),
        "same RPC acked once"
    );
    assert_eq!(
        h.on(cancel("r", Some("c2"))),
        Vec::<Value>::new(),
        "repeated later caller acked once"
    );
    assert_eq!(
        h.on(aborted("r", Some("tokens"), None)),
        vec![
            release("r"),
            terminal("r", "cancelled"),
            ack("r", "c1", Some("tokens"), None),
            ack("r", "c2", None, None),
        ]
    );
    assert_eq!(
        h.on(cancel("r", Some("c3"))),
        vec![ack("r", "c3", None, None)]
    );
    assert_eq!(h.on(cancel("r", None)), Vec::<Value>::new());
    h.inv.finish().unwrap();
}

#[test]
fn fire_and_forget_first_then_rpc() {
    let mut h = Harness::new();
    run_to_stage1(&mut h, "r");
    h.on(cancel("r", None));
    h.on(cancel("r", Some("c")));
    assert_eq!(h.on(cancel("r", Some("c"))), Vec::<Value>::new());
    assert_eq!(
        h.on(aborted("r", Some("tokens"), None)),
        vec![
            release("r"),
            terminal("r", "cancelled"),
            partial("r", "tokens"),
            ack("r", "c", None, None)
        ]
    );
}

#[test]
fn abort_error_fails_request_and_unblocks_rpcs() {
    let mut h = Harness::new();
    run_to_stage1(&mut h, "r");
    h.on(cancel("r", Some("c1")));
    h.on(cancel("r", None));
    h.on(cancel("r", Some("c2")));
    assert_eq!(
        h.on(aborted("r", Some("tokens"), Some("boom"))),
        vec![
            terminal("r", "failed"),
            ack("r", "c1", None, Some("boom")),
            ack("r", "c2", None, Some("boom")),
        ]
    );
    assert_eq!(
        h.on(aborted("r", None, None)),
        Vec::<Value>::new(),
        "single terminal"
    );
    assert_eq!(
        h.on(cancel("r", Some("c1"))),
        vec![ack("r", "c1", None, Some("boom"))],
        "same RPC id"
    );
    assert_eq!(
        h.on(cancel("r", Some("c3"))),
        vec![ack("r", "c3", None, Some("boom"))],
        "new RPC id"
    );
    assert_eq!(
        h.on(cancel("r", Some("c3"))),
        vec![ack("r", "c3", None, Some("boom"))],
        "consistent on repeat"
    );
    assert_eq!(h.on(cancel("r", None)), Vec::<Value>::new());
    assert_eq!(
        h.on(aborted("r", Some("tokens"), None)),
        Vec::<Value>::new()
    );
    assert_eq!(
        h.core.phase("r"),
        Some(Phase::Finished(TerminalStatus::Failed))
    );
    let mut h = Harness::new();
    run_to_stage1(&mut h, "f");
    h.on(cancel("f", None));
    assert_eq!(
        h.on(aborted("f", Some("tokens"), Some("boom"))),
        vec![terminal("f", "failed")]
    );
    assert_eq!(
        h.on(cancel("f", Some("c"))),
        vec![ack("f", "c", None, Some("boom"))]
    );
    h.inv.finish().unwrap();
}

#[test]
fn successful_cleanup_tombstones_ack_without_error() {
    let mut h = Harness::new();
    run_to_stage1(&mut h, "s");
    assert_eq!(h.on(fail("s", 1)), failed("s"));
    assert_eq!(
        h.on(cancel("s", Some("c"))),
        vec![ack("s", "c", None, None)]
    );
    assert_eq!(
        h.on(cancel("s", Some("c"))),
        vec![ack("s", "c", None, None)]
    );
    run_to_stage1(&mut h, "k");
    h.on(cancel("k", Some("c1")));
    h.on(aborted("k", None, None));
    assert_eq!(
        h.on(cancel("k", Some("c1"))),
        vec![ack("k", "c1", None, None)]
    );
    h.inv.finish().unwrap();
}

#[test]
fn cancel_unknown_or_aborted_without_cancel() {
    let mut h = Harness::new();
    assert_eq!(
        h.on(cancel("ghost", Some("c"))),
        vec![ack("ghost", "c", None, None)]
    );
    assert_eq!(h.on(cancel("ghost", None)), Vec::<Value>::new());
    assert_eq!(h.on(aborted("ghost", None, None)), Vec::<Value>::new());
    h.on(start("r"));
    assert_eq!(
        h.on(aborted("r", None, None)),
        Vec::<Value>::new(),
        "no abort in flight"
    );
    assert_eq!(
        h.core.phase("r"),
        Some(Phase::Running {
            stage: Stage::Zero,
            replica_id: 0
        })
    );
}

#[test]
fn cancel_racing_stage0_completion() {
    let mut h = Harness::new();
    h.on(start("r"));
    h.on(cancel("r", Some("c")));
    assert_eq!(h.on(complete("r", 0)), Vec::<Value>::new());
    assert_eq!(
        h.on(aborted("r", Some("t"), None)),
        vec![
            release("r"),
            terminal("r", "cancelled"),
            ack("r", "c", None, None)
        ]
    );
    let mut h = Harness::new();
    h.on(start("r"));
    h.on(complete("r", 0));
    h.on(cancel("r", Some("c")));
    assert_eq!(
        h.on(aborted("r", Some("t"), None)),
        vec![
            release("r"),
            terminal("r", "cancelled"),
            ack("r", "c", Some("t"), None)
        ]
    );
}

#[test]
fn bindings_released_so_next_request_routes_fresh() {
    let mut h = Harness::new();
    h.on(start("r"));
    h.on(fail("r", 0));
    assert_eq!(
        h.on(start("s")),
        vec![route("s", 0, S0, Some("a1")), submit("s", 0, 1)]
    );
}

fn permutations(events: &[Event]) -> Vec<Vec<Event>> {
    fn heap(k: usize, v: &mut Vec<Event>, out: &mut Vec<Vec<Event>>) {
        if k <= 1 {
            out.push(v.clone());
            return;
        }
        for i in 0..k {
            heap(k - 1, v, out);
            let j = if k.is_multiple_of(2) { i } else { 0 };
            v.swap(j, k - 1);
        }
    }
    let mut v = events.to_vec();
    let mut out = Vec::new();
    heap(v.len(), &mut v, &mut out);
    out
}

fn run_all(view: &ClusterView, events: &[Event]) -> (Vec<Action>, Result<(), String>) {
    let mut core = Orchestrator::new();
    let mut inv = Invariants::default();
    let mut all = Vec::new();
    for e in events {
        let actions = core.handle(view, e.clone());
        for a in &actions {
            if let Err(err) = inv.observe(a) {
                return (all, Err(format!("{err} in {events:?}")));
            }
        }
        if let Err(err) = inv.end_batch() {
            return (all, Err(err));
        }
        all.extend(actions);
    }
    (all, Ok(()))
}

fn count(actions: &[Action], pred: impl Fn(&Action) -> bool) -> usize {
    actions.iter().filter(|a| pred(a)).count()
}

#[test]
fn every_interleaving_of_one_request_is_safe() {
    let events = [
        start("r"),
        complete("r", 0),
        complete("r", 1),
        cancel("r", Some("c1")),
        cancel("r", Some("c2")),
        aborted("r", Some("tok"), None),
        lost("r", 1, 5),
    ];
    let perms = permutations(&events);
    assert_eq!(perms.len(), 5040);
    for order in &perms {
        let (actions, ok) = run_all(&cluster(), order);
        ok.unwrap();
        let terminals = count(&actions, |a| matches!(a, Action::Terminal { .. }));
        let started = count(&actions, |a| {
            matches!(
                a,
                Action::Submit {
                    stage: Stage::Zero,
                    ..
                }
            )
        });
        assert!(terminals <= 1 && terminals <= started, "{order:?}");

        let mut probe = Orchestrator::new();
        let mut initiator = None;
        for (i, e) in order.iter().enumerate() {
            let before = probe.phase("r");
            probe.handle(&cluster(), e.clone());
            if initiator.is_none() && probe.phase("r") == Some(Phase::Aborting) {
                initiator = Some((
                    i,
                    matches!(
                        before,
                        Some(Phase::Running {
                            stage: Stage::One,
                            ..
                        })
                    ),
                ));
            }
        }
        let in_flight = probe.phase("r") == Some(Phase::Aborting);
        for rpc in ["c1", "c2"] {
            let acks = count(
                &actions,
                |a| matches!(a, Action::Ack { rpc_id, .. } if rpc_id == rpc),
            );
            assert!(acks <= 1, "{rpc} in {order:?}");
            assert!(in_flight || acks == 1, "{rpc} blocked in {order:?}");
        }
        let aborted_at = order
            .iter()
            .position(|e| matches!(e, Event::Aborted { .. }))
            .unwrap();
        let expect_partial = matches!(initiator, Some((i, true)) if aborted_at > i);
        let got_partial = actions.iter().any(|a| {
            matches!(
                a,
                Action::Ack {
                    partial: Some(_),
                    ..
                } | Action::Partial { .. }
            )
        });
        assert_eq!(got_partial, expect_partial, "{order:?}");
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[test]
fn random_multi_request_interleavings_hold_invariants_and_replay_identically() {
    let views = [cluster(), empty()];
    let ids = ["a", "b", "c"];
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for _ in 0..2000 {
        let mut steps = Vec::new();
        for _ in 0..24 {
            let id = ids[rng.below(ids.len())];
            let rpc = ["x", "y"][rng.below(2)];
            let event = match rng.below(10) {
                9 => bind(id, rng.below(2) as u32, ["a0", "a1", "b0"][rng.below(3)]),
                0 | 1 => start(id),
                2 => complete(id, 0),
                3 => complete(id, 1),
                4 => fail(id, rng.below(2) as u32),
                5 => cancel(id, (rng.below(2) == 0).then_some(rpc)),
                6 => aborted(id, Some("tok"), (rng.below(4) == 0).then_some("err")),
                7 => lost(id, rng.below(2) as u32, [0, 1, 5][rng.below(3)]),
                _ => cancel(id, Some(rpc)),
            };
            steps.push((rng.below(4) == 0, event));
        }
        let run = || {
            let mut core = Orchestrator::new();
            let mut inv = Invariants::default();
            let mut out = Vec::new();
            for (down, e) in &steps {
                let actions = core.handle(&views[*down as usize], e.clone());
                for a in &actions {
                    inv.observe(a)
                        .unwrap_or_else(|err| panic!("{err}: {steps:?}"));
                }
                inv.end_batch().unwrap();
                out.push(actions);
            }
            out
        };
        assert_eq!(run(), run(), "replay must be deterministic");
    }
}

#[test]
fn events_parse_per_contract() {
    assert_eq!(
        cancel("r", None),
        Event::Cancel {
            id: "r".into(),
            rpc_id: None
        }
    );
    let bad = [
        json!({"kind": "complete", "id": "r", "stage": 2}),
        json!({"kind": "start", "id": "r", "extra": 1}),
        json!({"kind": "Start", "id": "r"}),
        json!({"kind": "lost", "id": "r", "stage": 0}),
        json!({"kind": "complete", "id": "r", "stage": -1}),
    ];
    for v in bad {
        assert!(serde_json::from_value::<Event>(v.clone()).is_err(), "{v}");
    }
}

#[test]
fn actions_round_trip() {
    let actions = vec![
        route("r", 0, &[], None),
        submit("r", 1, 3),
        deferred("r", 0),
        abort("r", 1),
        release("r"),
        terminal("r", "cancelled"),
        ack("r", "c", Some("t"), None),
        partial("r", "t"),
    ];
    for v in actions {
        let a: Action = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(serde_json::to_value(&a).unwrap(), v);
    }
}
