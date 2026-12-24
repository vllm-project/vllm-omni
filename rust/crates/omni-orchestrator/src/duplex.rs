// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Stateless control decisions of the full-duplex orchestrator.
//!
//! Every function mirrors one decision in `vllm_omni/engine/duplex_orchestrator.py`.
//! The session manager, runners, stage pools and request states remain the
//! owners of live state; callers pass the facts a decision needs and execute
//! the returned plan themselves.

use std::collections::{BTreeSet, HashMap, HashSet};

const RESOURCE_PREFIX: &str = "duplex-s";
const WORKER_SEPARATOR: &str = ".g.";
const TURN_CONTROLLER_ROLE: &str = "turn_controller";
const AUXILIARY_ROLE_PREFIX: &str = "auxiliary-";
const DEFAULT_SESSION_ERROR: &str = "duplex session request failed";

/// Fields of a `duplex-s.<b64url session>.e.<epoch>.r.<role>` request id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceRequestId<'a> {
    pub encoded_session_id: &'a str,
    pub epoch: &'a str,
    pub role: &'a str,
}

/// Splits a duplex resource request id without decoding its session id.
pub fn parse_resource_request_id(request_id: &str) -> Option<ResourceRequestId<'_>> {
    let mut parts = request_id.split('.');
    let fields = [
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
        parts.next()?,
    ];
    if parts.next().is_some()
        || fields[0] != RESOURCE_PREFIX
        || fields[2] != "e"
        || fields[4] != "r"
    {
        return None;
    }
    Some(ResourceRequestId {
        encoded_session_id: fields[1],
        epoch: fields[3],
        role: fields[5],
    })
}

/// Whether the id names a session's epoch-independent control-plane sidecar.
pub fn is_turn_controller_request(request_id: &str) -> bool {
    parse_resource_request_id(request_id).is_some_and(|id| id.role == TURN_CONTROLLER_ROLE)
}

/// Whether the id names an ephemeral auxiliary (turn-commit) request.
pub fn is_auxiliary_request(request_id: &str) -> bool {
    parse_resource_request_id(request_id)
        .is_some_and(|id| id.role.starts_with(AUXILIARY_ROLE_PREFIX))
}

/// Logical request id behind a per-turn downstream worker id, if it is one.
pub fn draining_logical_id(worker_id: &str) -> Option<&str> {
    let index = worker_id.rfind(WORKER_SEPARATOR)?;
    let logical = &worker_id[..index];
    logical.starts_with("duplex-s.").then_some(logical)
}

/// Request ids a data-plane cleanup or abort may touch, excluding sidecars.
pub fn data_plane_request_ids<'a, I>(request_ids: I, dedup: bool) -> Vec<&'a str>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut seen = HashSet::new();
    request_ids
        .into_iter()
        .filter(|id| !dedup || seen.insert(*id))
        .filter(|id| !is_turn_controller_request(id))
        .collect()
}

/// First-seen order of the requested ids followed by those of closed sessions.
pub fn cleanup_request_ids<'a, I, J>(requested: I, closed_session_ids: J) -> Vec<&'a str>
where
    I: IntoIterator<Item = &'a str>,
    J: IntoIterator<Item = &'a str>,
{
    let mut seen = HashSet::new();
    requested
        .into_iter()
        .chain(closed_session_ids)
        .filter(|id| seen.insert(*id))
        .collect()
}

/// Sessions whose Stage-0 window lease lives on a retiring replica.
pub fn window_sessions_on_retire<'a, I>(stage_id: i64, replica_id: i64, owners: I) -> Vec<&'a str>
where
    I: IntoIterator<Item = (&'a str, i64)>,
{
    if stage_id != 0 {
        return Vec::new();
    }
    owners
        .into_iter()
        .filter(|(_, index)| *index == replica_id)
        .map(|(session_id, _)| session_id)
        .collect()
}

/// Control-plane sidecars to close when a session's admission window ends.
pub fn session_sidecars<'a, I>(session_id: &str, states: I) -> Vec<&'a str>
where
    I: IntoIterator<Item = (&'a str, bool, &'a str)>,
{
    states
        .into_iter()
        .filter(|(_, control_plane, owner)| *control_plane && *owner == session_id)
        .map(|(request_id, _, _)| request_id)
        .collect()
}

/// Who handles a stage event of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunnerRoute {
    /// Not a fenced session request: the turn-based path handles it.
    NotSessionOwned,
    /// The owning session is gone: the event must not forward or reach a client.
    Orphaned,
    /// The live session runner handles it.
    Runner,
}

pub fn runner_route(fenced: bool, runner_present: bool) -> RunnerRoute {
    match (fenced, runner_present) {
        (false, _) => RunnerRoute::NotSessionOwned,
        (true, false) => RunnerRoute::Orphaned,
        (true, true) => RunnerRoute::Runner,
    }
}

/// Facts about one processed stage output of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageOutputFacts<'a> {
    pub request_id: &'a str,
    pub stage_id: i64,
    pub fenced: bool,
    pub runner_present: bool,
    pub control_plane: bool,
    pub streaming_enabled: bool,
    /// The poll's `is_segment_finished` stamp, when present on the output.
    pub poll_segment_finished: Option<bool>,
    /// The stage's recorded streaming segment boundary.
    pub segment_finished: bool,
    pub output_finished: bool,
}

/// How a session data-plane output completes its segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentCompletion {
    /// Clear `RequestOutput.finished`: this poll parks a segment, not the request.
    pub clear_output_finished: bool,
    pub segment_finished: bool,
    /// Report the engine-owned model turn id (Stage 0 only).
    pub attach_model_turn_id: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterceptDecision {
    NotSessionOwned,
    Drop,
    TurnController,
    StageOutput(SegmentCompletion),
}

/// Session routing of a processed stage output.
pub fn intercept_stage_output(facts: &StageOutputFacts<'_>) -> InterceptDecision {
    match runner_route(facts.fenced, facts.runner_present) {
        RunnerRoute::NotSessionOwned => return InterceptDecision::NotSessionOwned,
        RunnerRoute::Orphaned => return InterceptDecision::Drop,
        RunnerRoute::Runner => {}
    }
    if facts.control_plane || is_turn_controller_request(facts.request_id) {
        return InterceptDecision::TurnController;
    }
    let poll_segment_finished = facts
        .poll_segment_finished
        .unwrap_or(facts.streaming_enabled && facts.segment_finished);
    let clear_output_finished =
        facts.streaming_enabled && poll_segment_finished && facts.output_finished;
    let output_finished = facts.output_finished && !clear_output_finished;
    InterceptDecision::StageOutput(SegmentCompletion {
        clear_output_finished,
        segment_finished: output_finished || (facts.streaming_enabled && poll_segment_finished),
        attach_model_turn_id: facts.stage_id == 0,
    })
}

/// One raw engine-core output of a poll.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollRecord<'a> {
    pub request_id: &'a str,
    pub segment_finished: bool,
    pub has_segment_generation: bool,
    pub has_finish_reason: bool,
}

/// Segment stamp a processed output of the poll carries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PollStamp {
    pub segment_finished: bool,
    /// Index of the record whose `segment_generation` the output copies.
    pub generation_index: Option<usize>,
    /// A real request end: clear any leftover streaming segment boundary.
    pub request_end: bool,
}

/// Per-request stamps of one poll, keyed by request id.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PollStamps {
    stamps: HashMap<String, PollStamp>,
}

impl PollStamps {
    pub fn get(&self, request_id: &str) -> PollStamp {
        self.stamps.get(request_id).copied().unwrap_or_default()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &PollStamp)> {
        self.stamps.iter().map(|(id, stamp)| (id.as_str(), stamp))
    }
}

/// The latest record of a request decides its segment flag and generation;
/// any request-end record wins over a later segment park of the same poll.
pub fn stamp_poll<'a, I>(records: I) -> PollStamps
where
    I: IntoIterator<Item = PollRecord<'a>>,
{
    let mut last_segment: HashMap<&str, bool> = HashMap::new();
    let mut generation: HashMap<&str, usize> = HashMap::new();
    let mut request_end: HashSet<&str> = HashSet::new();
    for (index, record) in records.into_iter().enumerate() {
        last_segment.insert(record.request_id, record.segment_finished);
        if record.has_segment_generation {
            generation.insert(record.request_id, index);
        }
        if record.has_finish_reason && !record.segment_finished {
            request_end.insert(record.request_id);
        }
    }
    let stamps = last_segment
        .into_iter()
        .map(|(id, segment_finished)| {
            let ended = request_end.contains(id);
            let stamp = PollStamp {
                segment_finished: segment_finished && !ended,
                generation_index: generation.get(id).copied(),
                request_end: ended,
            };
            (id.to_owned(), stamp)
        })
        .collect();
    PollStamps { stamps }
}

/// Error that closes a session after a terminal ERROR of a session-owned request.
pub fn session_request_error(
    session_owned: bool,
    error_finish: bool,
    segment_finished: bool,
    stop_reason: Option<&str>,
) -> Option<String> {
    if !session_owned || !error_finish || segment_finished {
        return None;
    }
    Some(
        stop_reason
            .filter(|reason| !reason.is_empty())
            .unwrap_or(DEFAULT_SESSION_ERROR)
            .to_owned(),
    )
}

fn is_final_output_stage(
    stage_id: i64,
    final_output_stage_ids: &BTreeSet<i64>,
    final_stage_id: i64,
) -> bool {
    if final_output_stage_ids.is_empty() {
        stage_id == final_stage_id
    } else {
        final_output_stage_ids.contains(&stage_id)
    }
}

/// Whether a routed output already delivered the session request's terminal.
pub fn routes_final_finished(
    session_owned: bool,
    stage_id: i64,
    final_output_stage_ids: &BTreeSet<i64>,
    final_stage_id: i64,
    output_finished: bool,
) -> bool {
    session_owned
        && output_finished
        && is_final_output_stage(stage_id, final_output_stage_ids, final_stage_id)
}

/// Whether a swallowed raw request-end must reach the session as an empty terminal.
pub fn routes_raw_terminal(
    routed_final_finished: bool,
    pool_final_output: bool,
    final_output_stage_ids: &BTreeSet<i64>,
    final_stage_id: i64,
    finished_final_output_stage_ids: &BTreeSet<i64>,
) -> bool {
    if routed_final_finished || !pool_final_output {
        return false;
    }
    if final_output_stage_ids.is_empty() {
        finished_final_output_stage_ids.contains(&final_stage_id)
    } else {
        final_output_stage_ids.is_subset(finished_final_output_stage_ids)
    }
}

/// Whether a stage failure of this request may close its session.
///
/// The model capability `supports_core_resumable_request` must also hold.
pub fn failure_may_close_session(request_id: &str) -> bool {
    !is_auxiliary_request(request_id)
}

/// Whether a fenced append moves the engine-owned model turn id up to the fence.
pub fn model_turn_catch_up(
    current_model_turn_id: Option<i64>,
    epoch_matches: bool,
    fence_turn_id: i64,
) -> bool {
    match current_model_turn_id {
        None => true,
        Some(current) => !epoch_matches || current < fence_turn_id,
    }
}

/// Whether a fresh entry-stage submission may prewarm downstream async-chunk stages.
///
/// The plugin's `prewarms_downstream_stages` must also hold.
pub fn may_prewarm_downstream(
    already_submitted: bool,
    async_chunk: bool,
    stage_id: i64,
    entry_stage_id: i64,
    final_stage_id: i64,
) -> bool {
    !already_submitted && async_chunk && stage_id == entry_stage_id && final_stage_id > stage_id
}
/// Routing of one plugin partial forward produced by `stage_id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartialForwardPlan {
    /// Stage the update is forwarded from: the plan's source or the producing stage.
    pub source_stage_id: i64,
    /// Route the producing stage's poll first, then forward from another source.
    /// Otherwise the update is the stage output itself and replaces its legacy forward.
    pub deferred: bool,
    /// Whether the forwarded update is final; a queued close follow-up carries the end.
    pub is_final_update: bool,
}

pub fn plan_partial_forward(
    stage_id: i64,
    source_stage_id: Option<i64>,
    is_final_update: bool,
    queue_close_after: bool,
) -> PartialForwardPlan {
    let source_stage_id = source_stage_id.unwrap_or(stage_id);
    PartialForwardPlan {
        source_stage_id,
        deferred: source_stage_id != stage_id,
        is_final_update: is_final_update && !queue_close_after,
    }
}

/// Whether turn-scoped downstream stages restart before a partial forward to `target_stage_id`.
///
/// `downstream_stage_ids` are the non-auxiliary stages after the target through the
/// request's final stage. `receives_async_chunks` is consulted only for those not yet
/// submitted, in order, while async-chunk transport could feed them.
pub fn partial_forward_restart<E>(
    target_stage_id: i64,
    finished_stage_ids: &BTreeSet<i64>,
    submitted_stage_ids: &BTreeSet<i64>,
    async_chunk: bool,
    downstream_stage_ids: &[i64],
    mut receives_async_chunks: impl FnMut(i64) -> Result<bool, E>,
) -> Result<bool, E> {
    if finished_stage_ids.contains(&target_stage_id) {
        return Ok(true);
    }
    if !async_chunk || submitted_stage_ids.contains(&target_stage_id) {
        return Ok(false);
    }
    for &stage in downstream_stage_ids {
        if !submitted_stage_ids.contains(&stage) && receives_async_chunks(stage)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Non-auxiliary stages from `first_stage_id` through `final_stage_id`, in order.
///
/// A downstream abort resets these stages; a fresh per-turn worker chain binds them.
pub fn turn_scoped_stages(
    first_stage_id: i64,
    final_stage_id: i64,
    auxiliary_stage_ids: &BTreeSet<i64>,
) -> Vec<i64> {
    (first_stage_id..=final_stage_id)
        .filter(|stage| !auxiliary_stage_ids.contains(stage))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DATA: &str = "duplex-s.c2Vzcw.e.3.r.stage0";
    const SIDECAR: &str = "duplex-s.c2Vzcw.e.0.r.turn_controller";
    const AUXILIARY: &str = "duplex-s.c2Vzcw.e.3.r.auxiliary-commit";

    fn set(ids: &[i64]) -> BTreeSet<i64> {
        ids.iter().copied().collect()
    }

    fn facts(request_id: &str) -> StageOutputFacts<'_> {
        StageOutputFacts {
            request_id,
            stage_id: 0,
            fenced: true,
            runner_present: true,
            control_plane: false,
            streaming_enabled: true,
            poll_segment_finished: None,
            segment_finished: false,
            output_finished: false,
        }
    }

    #[test]
    fn duplex_request_ids_follow_the_python_resource_layout() {
        let id = parse_resource_request_id(DATA).unwrap();
        assert_eq!(
            (id.encoded_session_id, id.epoch, id.role),
            ("c2Vzcw", "3", "stage0")
        );
        assert!(parse_resource_request_id("duplex-s.a.e.1.r").is_none());
        assert!(parse_resource_request_id("duplex-s.a.e.1.r.x.y").is_none());
        assert!(parse_resource_request_id("duplex-x.a.e.1.r.x").is_none());
        assert!(parse_resource_request_id("duplex-s.a.E.1.r.x").is_none());
        assert!(is_turn_controller_request(SIDECAR));
        assert!(!is_turn_controller_request(
            "duplex-s.a.e.0.r.turn_controller2"
        ));
        assert!(!is_turn_controller_request("plain-request"));
        assert!(is_auxiliary_request(AUXILIARY));
        assert!(!is_auxiliary_request(DATA));
        assert!(failure_may_close_session(DATA));
        assert!(!failure_may_close_session(AUXILIARY));
    }

    #[test]
    fn duplex_draining_worker_ids_resolve_only_session_requests() {
        assert_eq!(
            draining_logical_id("duplex-s.a.e.1.r.stage0.g.ab"),
            Some("duplex-s.a.e.1.r.stage0")
        );
        assert_eq!(
            draining_logical_id("duplex-s.a.g.b.g.c"),
            Some("duplex-s.a.g.b")
        );
        assert_eq!(draining_logical_id("other.g.ab"), None);
        assert_eq!(draining_logical_id("duplex-s.a.e.1.r.stage0"), None);
    }

    #[test]
    fn duplex_data_plane_filters_keep_sidecars_alive() {
        let ids = [DATA, SIDECAR, DATA, "plain"];
        assert_eq!(
            data_plane_request_ids(ids, false),
            vec![DATA, DATA, "plain"]
        );
        assert_eq!(data_plane_request_ids(ids, true), vec![DATA, "plain"]);
        assert_eq!(
            cleanup_request_ids(["a", "b", "a"], ["c", "b", "d"]),
            vec!["a", "b", "c", "d"]
        );
    }

    #[test]
    fn duplex_retire_and_window_release_select_owned_sessions() {
        let owners = [("s1", 1), ("s2", 0), ("s3", 1)];
        assert_eq!(window_sessions_on_retire(0, 1, owners), vec!["s1", "s3"]);
        assert!(window_sessions_on_retire(1, 1, owners).is_empty());
        let states = [("r1", true, "s1"), ("r2", false, "s1"), ("r3", true, "s2")];
        assert_eq!(session_sidecars("s1", states), vec!["r1"]);
    }

    #[test]
    fn duplex_intercept_routes_by_fence_runner_and_plane() {
        let mut observed = facts(DATA);
        observed.fenced = false;
        assert_eq!(
            intercept_stage_output(&observed),
            InterceptDecision::NotSessionOwned
        );
        observed.fenced = true;
        observed.runner_present = false;
        assert_eq!(intercept_stage_output(&observed), InterceptDecision::Drop);
        observed.runner_present = true;
        observed.control_plane = true;
        assert_eq!(
            intercept_stage_output(&observed),
            InterceptDecision::TurnController
        );
        assert_eq!(
            intercept_stage_output(&facts(SIDECAR)),
            InterceptDecision::TurnController
        );
    }

    #[test]
    fn duplex_segment_park_clears_only_this_polls_finish() {
        let mut observed = facts(DATA);
        observed.poll_segment_finished = Some(true);
        observed.output_finished = true;
        let InterceptDecision::StageOutput(park) = intercept_stage_output(&observed) else {
            panic!("expected stage output");
        };
        assert!(park.clear_output_finished && park.segment_finished && park.attach_model_turn_id);

        observed.poll_segment_finished = Some(false);
        observed.segment_finished = true;
        let InterceptDecision::StageOutput(end) = intercept_stage_output(&observed) else {
            panic!("expected stage output");
        };
        assert!(!end.clear_output_finished && end.segment_finished);

        observed.poll_segment_finished = None;
        observed.output_finished = false;
        observed.stage_id = 1;
        let InterceptDecision::StageOutput(leftover) = intercept_stage_output(&observed) else {
            panic!("expected stage output");
        };
        assert!(leftover.segment_finished && !leftover.attach_model_turn_id);

        observed.streaming_enabled = false;
        observed.poll_segment_finished = Some(true);
        let InterceptDecision::StageOutput(plain) = intercept_stage_output(&observed) else {
            panic!("expected stage output");
        };
        assert!(!plain.clear_output_finished && !plain.segment_finished);
    }

    #[test]
    fn duplex_poll_request_end_wins_over_later_segment_park() {
        let record =
            |request_id, segment_finished, has_segment_generation, has_finish_reason| PollRecord {
                request_id,
                segment_finished,
                has_segment_generation,
                has_finish_reason,
            };
        let stamps = stamp_poll([
            record("a", false, false, true),
            record("a", true, true, false),
            record("b", true, true, false),
            record("b", true, false, true),
            record("c", false, true, false),
        ]);
        assert_eq!(
            stamps.get("a"),
            PollStamp {
                segment_finished: false,
                generation_index: Some(1),
                request_end: true
            }
        );
        assert_eq!(
            stamps.get("b"),
            PollStamp {
                segment_finished: true,
                generation_index: Some(2),
                request_end: false
            }
        );
        assert_eq!(stamps.get("c").generation_index, Some(4));
        assert_eq!(stamps.get("missing"), PollStamp::default());
        assert_eq!(stamps.iter().count(), 3);
    }

    #[test]
    fn duplex_session_errors_skip_segment_boundaries() {
        assert_eq!(session_request_error(false, true, false, Some("x")), None);
        assert_eq!(session_request_error(true, false, false, Some("x")), None);
        assert_eq!(session_request_error(true, true, true, Some("x")), None);
        assert_eq!(
            session_request_error(true, true, false, Some("overflow")).as_deref(),
            Some("overflow")
        );
        assert_eq!(
            session_request_error(true, true, false, Some("")).as_deref(),
            Some(DEFAULT_SESSION_ERROR)
        );
        assert_eq!(
            session_request_error(true, true, false, None).as_deref(),
            Some(DEFAULT_SESSION_ERROR)
        );
    }

    #[test]
    fn duplex_raw_terminal_routes_once_all_final_stages_finish() {
        assert!(routes_final_finished(true, 2, &set(&[]), 2, true));
        assert!(!routes_final_finished(true, 1, &set(&[]), 2, true));
        assert!(routes_final_finished(true, 1, &set(&[1, 2]), 2, true));
        assert!(!routes_final_finished(false, 2, &set(&[]), 2, true));
        assert!(!routes_final_finished(true, 2, &set(&[]), 2, false));

        assert!(routes_raw_terminal(false, true, &set(&[]), 2, &set(&[2])));
        assert!(!routes_raw_terminal(true, true, &set(&[]), 2, &set(&[2])));
        assert!(!routes_raw_terminal(false, false, &set(&[]), 2, &set(&[2])));
        assert!(!routes_raw_terminal(
            false,
            true,
            &set(&[1, 2]),
            2,
            &set(&[2])
        ));
        assert!(routes_raw_terminal(
            false,
            true,
            &set(&[1, 2]),
            2,
            &set(&[1, 2, 3])
        ));
    }

    #[test]
    fn duplex_model_turn_catches_up_on_new_epoch_or_turn() {
        assert!(model_turn_catch_up(None, true, 0));
        assert!(model_turn_catch_up(Some(5), false, 0));
        assert!(model_turn_catch_up(Some(1), true, 2));
        assert!(!model_turn_catch_up(Some(2), true, 2));
    }

    #[test]
    fn duplex_prewarm_only_for_fresh_entry_submissions() {
        assert!(may_prewarm_downstream(false, true, 0, 0, 2));
        assert!(!may_prewarm_downstream(true, true, 0, 0, 2));
        assert!(!may_prewarm_downstream(false, false, 0, 0, 2));
        assert!(!may_prewarm_downstream(false, true, 1, 0, 2));
        assert!(!may_prewarm_downstream(false, true, 2, 2, 2));
    }

    #[test]
    fn duplex_partial_forward_plan_defers_cross_stage_sources() {
        assert_eq!(
            plan_partial_forward(1, None, true, false),
            PartialForwardPlan {
                source_stage_id: 1,
                deferred: false,
                is_final_update: true
            }
        );
        assert_eq!(
            plan_partial_forward(1, Some(1), true, true),
            PartialForwardPlan {
                source_stage_id: 1,
                deferred: false,
                is_final_update: false
            }
        );
        assert_eq!(
            plan_partial_forward(2, Some(0), false, false),
            PartialForwardPlan {
                source_stage_id: 0,
                deferred: true,
                is_final_update: false
            }
        );
    }

    #[test]
    fn duplex_partial_forward_restarts_finished_or_unprewarmed_downstream() {
        fn restart(
            finished: &[i64],
            submitted: &[i64],
            async_chunk: bool,
            receivers: &[i64],
        ) -> bool {
            partial_forward_restart(
                1,
                &set(finished),
                &set(submitted),
                async_chunk,
                &[2, 3],
                |stage| Ok::<_, ()>(receivers.contains(&stage)),
            )
            .unwrap()
        }
        assert!(restart(&[1], &[], false, &[]));
        assert!(!restart(&[], &[0, 3], true, &[3]));
        assert!(restart(&[], &[0], true, &[3]));
        assert!(!restart(&[], &[1], true, &[2, 3]));
        assert!(!restart(&[], &[], false, &[2, 3]));
        assert_eq!(
            partial_forward_restart(1, &set(&[]), &set(&[]), true, &[], |_| Err("probe")),
            Ok(false)
        );
        assert_eq!(
            partial_forward_restart(1, &set(&[]), &set(&[]), true, &[2], |_| Err("probe")),
            Err("probe")
        );

        let mut calls = Vec::new();
        let decided =
            partial_forward_restart(1, &set(&[]), &set(&[2]), true, &[2, 3, 4], |stage| {
                calls.push(stage);
                Ok::<_, ()>(stage == 3)
            });
        assert_eq!((decided, calls), (Ok(true), vec![3]));
    }

    #[test]
    fn duplex_turn_scoped_stages_skip_auxiliary_stages() {
        assert_eq!(turn_scoped_stages(0, 3, &set(&[2])), vec![0, 1, 3]);
        assert_eq!(turn_scoped_stages(4, 3, &set(&[])), Vec::<i64>::new());
        assert_eq!(turn_scoped_stages(1, 3, &set(&[2])), vec![1, 3]);
    }
}
