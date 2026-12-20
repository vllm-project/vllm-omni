// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Generic stage-graph control policy for the turn-based orchestrator.
//!
//! Every decision is a pure function of a snapshot supplied by the caller.
//! The caller owns request state and executes the returned plan exactly once.

use std::collections::{BTreeSet, HashSet};

pub type StageId = i64;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GraphError {
    #[error("auxiliary flags cover {got} stages; expected {expected}")]
    AuxiliaryLength { expected: usize, got: usize },
    #[error("stage id {0} must not be negative")]
    NegativeStage(StageId),
}

/// Static stage topology: declared input sources and auxiliary (out-of-band) stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageGraph {
    sources: Vec<Vec<StageId>>,
    auxiliary: Vec<bool>,
    num_stages: usize,
}

/// Snapshot of the per-request fields that routing decisions read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestProgress {
    pub final_stage_id: StageId,
    pub final_output_stage_ids: BTreeSet<StageId>,
    pub finished_final_output_stage_ids: BTreeSet<StageId>,
    pub finished_stage_ids: BTreeSet<StageId>,
    pub submitted_stage_ids: BTreeSet<StageId>,
    pub session_owned: bool,
    pub streaming: bool,
    pub skip_legacy_stage_forward: bool,
}

/// One processed stage output as seen by the router.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageOutputEvent {
    pub stage_id: StageId,
    pub finished: bool,
    pub segment_finished: bool,
    pub cfg_companion: bool,
    pub stage_final_output: bool,
    pub yield_stage: bool,
    pub has_stage_metrics: bool,
    pub async_chunk: bool,
    pub pd_prefill_stage: Option<StageId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    None,
    Yield,
    Emit,
    DeferFinal,
    Metrics,
}

impl Delivery {
    pub fn as_str(self) -> &'static str {
        match self {
            Delivery::None => "none",
            Delivery::Yield => "yield",
            Delivery::Emit => "emit",
            Delivery::DeferFinal => "defer_final",
            Delivery::Metrics => "metrics",
        }
    }
}

/// Bookkeeping and client delivery for one processed stage output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputPlan {
    pub cfg_companion_ready: bool,
    pub mark_stage_finished: bool,
    pub mark_final_output_finished: bool,
    pub delivery: Delivery,
    pub message_finished: bool,
    pub request_finished: bool,
    pub capture_pd_prefill: bool,
}

/// Inputs of the downstream forwarding gate for one processed stage output.
/// `num_stages` is the live stage-pool count at decision time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ForwardCheck {
    pub next_stage: StageId,
    pub num_stages: usize,
    pub finished: bool,
    pub segment_finished: bool,
    pub async_chunk: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardDecision {
    Skip,
    DeferCfg,
    Forward,
}

impl ForwardDecision {
    pub fn as_str(self) -> &'static str {
        match self {
            ForwardDecision::Skip => "skip",
            ForwardDecision::DeferCfg => "defer_cfg",
            ForwardDecision::Forward => "forward",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompletionPlan {
    pub flush_pending: bool,
    pub cleanup: bool,
}

/// State marks for a raw EngineCore terminal that may have no processed output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawTerminalMark {
    pub terminal: bool,
    pub mark_stage_finished: bool,
    pub mark_final_output_finished: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawTerminalAction {
    SessionOwned,
    FlushPending,
    AwaitPending,
    Ignore,
    EmitEmptyTerminal,
}

impl RawTerminalAction {
    pub fn as_str(self) -> &'static str {
        match self {
            RawTerminalAction::SessionOwned => "session",
            RawTerminalAction::FlushPending => "flush_pending",
            RawTerminalAction::AwaitPending => "await_pending",
            RawTerminalAction::Ignore => "ignore",
            RawTerminalAction::EmitEmptyTerminal => "emit_empty",
        }
    }
}

/// CFG relationship of one request id in a cleanup batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanupMember {
    pub request_id: String,
    pub cfg_parent: Option<String>,
    pub companion_done: bool,
}

/// Deduplicated cleanup batch plus parents that lose a companion before its output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CleanupPlan {
    pub request_ids: Vec<String>,
    pub orphaned_parents: Vec<(String, String)>,
}

impl RequestProgress {
    pub fn final_output_complete(&self) -> bool {
        if self.final_output_stage_ids.is_empty() {
            self.finished_final_output_stage_ids
                .contains(&self.final_stage_id)
        } else {
            self.final_output_stage_ids
                .is_subset(&self.finished_final_output_stage_ids)
        }
    }

    pub fn targets_final_output(&self, stage_id: StageId) -> bool {
        if self.final_output_stage_ids.is_empty() {
            stage_id == self.final_stage_id
        } else {
            self.final_output_stage_ids.contains(&stage_id)
        }
    }

    pub fn submitted_stages_finished(&self) -> bool {
        self.submitted_stage_ids.is_subset(&self.finished_stage_ids)
    }
}

impl StageGraph {
    /// `sources[i]` lists the stages feeding stage `i`; an empty list means none declared.
    /// `auxiliary` covers `max(sources.len(), num_stages)` stages.
    pub fn new(
        sources: Vec<Vec<StageId>>,
        auxiliary: Vec<bool>,
        num_stages: usize,
    ) -> Result<Self, GraphError> {
        let expected = sources.len().max(num_stages);
        if auxiliary.len() != expected {
            return Err(GraphError::AuxiliaryLength {
                expected,
                got: auxiliary.len(),
            });
        }
        Ok(Self {
            sources,
            auxiliary,
            num_stages,
        })
    }

    pub fn num_stages(&self) -> usize {
        self.num_stages
    }

    pub fn is_auxiliary(&self, stage_id: StageId) -> bool {
        usize::try_from(stage_id)
            .ok()
            .and_then(|index| self.auxiliary.get(index).copied())
            .unwrap_or(false)
    }

    /// Lowest non-auxiliary stage declaring `src` as an input, else the next
    /// non-auxiliary stage index. An explicit `target` always wins.
    pub fn next_stage(&self, src: StageId, target: Option<StageId>) -> Result<StageId, GraphError> {
        if let Some(target) = target {
            return Ok(target);
        }
        let start = usize::try_from(src).map_err(|_| GraphError::NegativeStage(src))? + 1;
        for candidate in start..self.sources.len() {
            if !self.auxiliary[candidate] && self.sources[candidate].contains(&src) {
                return Ok(candidate as StageId);
            }
        }
        let mut candidate = start;
        while candidate < self.num_stages && self.auxiliary[candidate] {
            candidate += 1;
        }
        Ok(candidate as StageId)
    }

    /// All non-auxiliary stages declaring `src` as an input, in stage order.
    pub fn successors(&self, src: StageId) -> Vec<StageId> {
        let Ok(start) = usize::try_from(src) else {
            return Vec::new();
        };
        (start + 1..self.sources.len())
            .filter(|&candidate| {
                !self.auxiliary[candidate] && self.sources[candidate].contains(&src)
            })
            .map(|candidate| candidate as StageId)
            .collect()
    }

    /// Non-auxiliary stages after `entry` through `final_stage`, in prewarm order.
    pub fn prewarm_stages(
        &self,
        entry: StageId,
        final_stage: StageId,
    ) -> Result<Vec<StageId>, GraphError> {
        if entry < 0 {
            return Err(GraphError::NegativeStage(entry));
        }
        Ok((entry + 1..=final_stage)
            .filter(|&stage| !self.is_auxiliary(stage))
            .collect())
    }

    /// First declared input of `stage`, else the preceding stage index.
    pub fn upstream_source(&self, stage: StageId) -> StageId {
        usize::try_from(stage)
            .ok()
            .and_then(|index| self.sources.get(index))
            .and_then(|sources| sources.first().copied())
            .unwrap_or(stage - 1)
    }
}

/// Whether a processed output advances the request to `check.next_stage`.
/// `receives_async_chunks` is consulted only when async-chunk transport could feed
/// that stage, and `cfg_companions_pending` only for a finished output that would
/// otherwise be forwarded.
pub fn forward_decision<E>(
    progress: &RequestProgress,
    check: &ForwardCheck,
    receives_async_chunks: impl FnOnce(StageId) -> Result<bool, E>,
    cfg_companions_pending: impl FnOnce() -> Result<bool, E>,
) -> Result<ForwardDecision, E> {
    let next = check.next_stage;
    let eligible = (check.finished || check.segment_finished)
        && next <= progress.final_stage_id
        && usize::try_from(next).map_or(true, |index| index < check.num_stages)
        && !progress.skip_legacy_stage_forward;
    if !eligible {
        return Ok(ForwardDecision::Skip);
    }
    if check.async_chunk && receives_async_chunks(next)? {
        return Ok(ForwardDecision::Skip);
    }
    if progress.submitted_stage_ids.contains(&next) && !progress.streaming {
        return Ok(ForwardDecision::Skip);
    }
    if check.finished && cfg_companions_pending()? {
        return Ok(ForwardDecision::DeferCfg);
    }
    Ok(ForwardDecision::Forward)
}

pub fn plan_stage_output(progress: &RequestProgress, event: &StageOutputEvent) -> OutputPlan {
    let stage = event.stage_id;
    let terminal = event.finished && !event.segment_finished;
    let pd_capture = event.finished && event.pd_prefill_stage == Some(stage);
    if event.finished && event.cfg_companion {
        return OutputPlan {
            cfg_companion_ready: true,
            mark_stage_finished: false,
            mark_final_output_finished: false,
            delivery: Delivery::None,
            message_finished: false,
            request_finished: false,
            capture_pd_prefill: false,
        };
    }

    let mark_final_output_finished = terminal && event.stage_final_output;
    let mut request_finished = false;
    if mark_final_output_finished {
        let mut finished_finals = progress.finished_final_output_stage_ids.clone();
        finished_finals.insert(stage);
        request_finished = if progress.final_output_stage_ids.is_empty() {
            finished_finals.contains(&progress.final_stage_id)
        } else {
            progress.final_output_stage_ids.is_subset(&finished_finals)
        };
    }

    let mut message_finished = false;
    let delivery = if progress.session_owned {
        Delivery::None
    } else if event.stage_final_output && event.yield_stage {
        Delivery::Yield
    } else if event.stage_final_output {
        message_finished = request_finished;
        let upstream_pending = || {
            let mut finished = progress.finished_stage_ids.clone();
            if terminal {
                finished.insert(stage);
            }
            !progress.submitted_stage_ids.is_subset(&finished)
        };
        if request_finished && event.async_chunk && !progress.streaming && upstream_pending() {
            request_finished = false;
            Delivery::DeferFinal
        } else {
            Delivery::Emit
        }
    } else if event.has_stage_metrics {
        Delivery::Metrics
    } else {
        Delivery::None
    };

    OutputPlan {
        cfg_companion_ready: false,
        mark_stage_finished: terminal,
        mark_final_output_finished,
        delivery,
        message_finished,
        request_finished,
        capture_pd_prefill: pd_capture,
    }
}

/// `is_final_update` of the first forward for a finished or segment-finished output.
pub fn first_forward_is_final(
    progress: &RequestProgress,
    finished: bool,
    final_only: bool,
) -> bool {
    progress.streaming && finished && final_only
}

/// Whether a streaming session needs the separate terminal (non-resumable) forward.
pub fn needs_terminal_forward(
    progress: &RequestProgress,
    state_live: bool,
    finished: bool,
    first_update_final: bool,
) -> bool {
    progress.streaming && state_live && finished && !first_update_final && !progress.session_owned
}

pub fn plan_completion(
    progress: &RequestProgress,
    has_pending: bool,
    request_finished: bool,
) -> CompletionPlan {
    let flush_pending = has_pending && progress.submitted_stages_finished();
    CompletionPlan {
        flush_pending,
        cleanup: (request_finished || flush_pending) && !progress.session_owned,
    }
}

pub fn plan_raw_terminal_mark(
    progress: &RequestProgress,
    stage_id: StageId,
    has_finish_reason: bool,
    segment_finished: bool,
) -> RawTerminalMark {
    if !has_finish_reason || segment_finished {
        return RawTerminalMark {
            terminal: false,
            mark_stage_finished: false,
            mark_final_output_finished: false,
        };
    }
    RawTerminalMark {
        terminal: true,
        mark_stage_finished: true,
        mark_final_output_finished: progress.targets_final_output(stage_id),
    }
}

pub fn plan_raw_terminal_finish(
    progress: &RequestProgress,
    has_pending: bool,
    stage_final_output: bool,
) -> RawTerminalAction {
    if progress.session_owned {
        RawTerminalAction::SessionOwned
    } else if has_pending {
        if progress.submitted_stages_finished() {
            RawTerminalAction::FlushPending
        } else {
            RawTerminalAction::AwaitPending
        }
    } else if !stage_final_output || !progress.final_output_complete() {
        RawTerminalAction::Ignore
    } else {
        RawTerminalAction::EmitEmptyTerminal
    }
}

/// Whether a stage pool's abort replies become client-visible partial outputs.
pub fn pool_collects_abort_outputs(stage_final_output: bool, diffusion: bool) -> bool {
    stage_final_output && !diffusion
}

/// Only the last abort output of each request is request-terminal.
pub fn terminal_abort_flags<S: AsRef<str>>(request_ids: &[S]) -> Vec<bool> {
    let mut seen: HashSet<&str> = HashSet::with_capacity(request_ids.len());
    let mut flags = vec![false; request_ids.len()];
    for (index, request_id) in request_ids.iter().enumerate().rev() {
        flags[index] = seen.insert(request_id.as_ref());
    }
    flags
}

/// Deduplicate a cleanup batch and find CFG parents whose companion leaves before
/// its output was stashed. Orphaned parents are reported in first-seen order and
/// are not appended to `request_ids`.
pub fn plan_cleanup(members: &[CleanupMember]) -> CleanupPlan {
    let mut seen: HashSet<&str> = HashSet::with_capacity(members.len());
    let mut unique: Vec<&CleanupMember> = Vec::with_capacity(members.len());
    for member in members {
        if seen.insert(member.request_id.as_str()) {
            unique.push(member);
        }
    }
    let mut orphaned_parents: Vec<(String, String)> = Vec::new();
    let mut orphan_seen: HashSet<&str> = HashSet::new();
    for member in &unique {
        let Some(parent) = member.cfg_parent.as_deref() else {
            continue;
        };
        if seen.contains(parent) || member.companion_done {
            continue;
        }
        if orphan_seen.insert(parent) {
            orphaned_parents.push((parent.to_owned(), member.request_id.clone()));
        }
    }
    CleanupPlan {
        request_ids: unique.iter().map(|m| m.request_id.clone()).collect(),
        orphaned_parents,
    }
}

/// Append each released companion group to the batch, skipping ids already present.
pub fn extend_cleanup_ids(
    request_ids: Vec<String>,
    companion_groups: Vec<Vec<String>>,
) -> Vec<String> {
    let mut batch: HashSet<String> = request_ids.iter().cloned().collect();
    let mut extended = request_ids;
    for companion in companion_groups.into_iter().flatten() {
        if batch.insert(companion.clone()) {
            extended.push(companion);
        }
    }
    extended
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(ids: &[StageId]) -> BTreeSet<StageId> {
        ids.iter().copied().collect()
    }

    fn linear(n: usize) -> StageGraph {
        StageGraph::new(vec![Vec::new(); n], vec![false; n], n).unwrap()
    }

    fn progress(final_stage: StageId) -> RequestProgress {
        RequestProgress {
            final_stage_id: final_stage,
            ..RequestProgress::default()
        }
    }

    fn output(stage: StageId, finished: bool, final_output: bool) -> StageOutputEvent {
        StageOutputEvent {
            stage_id: stage,
            finished,
            stage_final_output: final_output,
            ..StageOutputEvent::default()
        }
    }

    #[test]
    fn graph_rejects_mismatched_auxiliary_flags() {
        assert_eq!(
            StageGraph::new(vec![Vec::new(); 3], vec![false; 2], 2),
            Err(GraphError::AuxiliaryLength {
                expected: 3,
                got: 2
            })
        );
    }

    #[test]
    fn graph_next_stage_is_linear_without_declared_sources() {
        let graph = linear(3);
        assert_eq!(graph.next_stage(0, None), Ok(1));
        assert_eq!(graph.next_stage(2, None), Ok(3));
        assert_eq!(graph.next_stage(0, Some(7)), Ok(7));
        assert_eq!(
            graph.next_stage(-1, None),
            Err(GraphError::NegativeStage(-1))
        );
    }

    #[test]
    fn graph_next_stage_follows_declared_sources_and_joins() {
        let graph = StageGraph::new(
            vec![vec![], vec![0], vec![0], vec![1, 2]],
            vec![false; 4],
            4,
        )
        .unwrap();
        assert_eq!(graph.next_stage(0, None), Ok(1));
        assert_eq!(graph.successors(0), vec![1, 2]);
        assert_eq!(graph.next_stage(1, None), Ok(3));
        assert_eq!(graph.next_stage(2, None), Ok(3));
        assert_eq!(graph.upstream_source(3), 1);
        assert_eq!(graph.upstream_source(0), -1);
    }

    #[test]
    fn graph_next_stage_skips_auxiliary_stages() {
        let graph =
            StageGraph::new(vec![vec![], vec![0], vec![0]], vec![false, true, false], 3).unwrap();
        assert_eq!(graph.next_stage(0, None), Ok(2));
        assert_eq!(graph.successors(0), vec![2]);
        let bare = StageGraph::new(Vec::new(), vec![false, true, true, false], 4).unwrap();
        assert_eq!(bare.next_stage(0, None), Ok(3));
        assert_eq!(bare.prewarm_stages(0, 3), Ok(vec![3]));
    }

    #[test]
    fn graph_metadata_longer_than_pools_matches_python_scan() {
        let graph =
            StageGraph::new(vec![vec![], vec![], vec![0]], vec![false, false, false], 2).unwrap();
        assert_eq!(graph.next_stage(0, None), Ok(2));
        assert_eq!(graph.next_stage(1, None), Ok(2));
    }

    #[test]
    fn graph_final_stage_output_finishes_request() {
        let mut state = progress(1);
        state.submitted_stage_ids = set(&[0, 1]);
        state.finished_stage_ids = set(&[0]);
        let plan = plan_stage_output(&state, &output(1, true, true));
        assert!(plan.mark_stage_finished && plan.mark_final_output_finished);
        assert_eq!(plan.delivery, Delivery::Emit);
        assert!(plan.request_finished && plan.message_finished);
        let done = plan_completion(&state, false, plan.request_finished);
        assert_eq!(
            done,
            CompletionPlan {
                flush_pending: false,
                cleanup: true
            }
        );
    }

    #[test]
    fn graph_async_chunk_defers_final_until_upstream_finishes() {
        let mut state = progress(1);
        state.submitted_stage_ids = set(&[0, 1]);
        let event = StageOutputEvent {
            async_chunk: true,
            ..output(1, true, true)
        };
        let plan = plan_stage_output(&state, &event);
        assert_eq!(plan.delivery, Delivery::DeferFinal);
        assert!(plan.message_finished && !plan.request_finished);
        state.finished_stage_ids = set(&[1]);
        assert_eq!(
            plan_raw_terminal_finish(&state, true, false),
            RawTerminalAction::AwaitPending
        );
        state.finished_stage_ids = set(&[0, 1]);
        assert_eq!(
            plan_completion(&state, true, false),
            CompletionPlan {
                flush_pending: true,
                cleanup: true
            }
        );
    }

    #[test]
    fn graph_multiple_final_stages_finish_on_last() {
        let mut state = progress(2);
        state.final_output_stage_ids = set(&[0, 2]);
        let first = plan_stage_output(&state, &output(0, true, true));
        assert!(!first.request_finished && !first.message_finished);
        state.finished_final_output_stage_ids = set(&[0]);
        let last = plan_stage_output(&state, &output(2, true, true));
        assert!(last.request_finished);
    }

    #[test]
    fn graph_session_yield_and_metrics_delivery() {
        let mut state = progress(1);
        state.session_owned = true;
        let plan = plan_stage_output(&state, &output(1, true, true));
        assert_eq!(plan.delivery, Delivery::None);
        assert!(!plan_completion(&state, false, plan.request_finished).cleanup);
        state.session_owned = false;
        let yielded = StageOutputEvent {
            yield_stage: true,
            ..output(0, true, true)
        };
        assert_eq!(
            plan_stage_output(&state, &yielded).delivery,
            Delivery::Yield
        );
        let metrics = StageOutputEvent {
            has_stage_metrics: true,
            ..output(0, true, false)
        };
        assert_eq!(
            plan_stage_output(&state, &metrics).delivery,
            Delivery::Metrics
        );
    }

    #[test]
    fn graph_companion_and_pd_capture() {
        let state = progress(1);
        let companion = StageOutputEvent {
            cfg_companion: true,
            ..output(0, true, false)
        };
        let plan = plan_stage_output(&state, &companion);
        assert!(plan.cfg_companion_ready && !plan.mark_stage_finished);
        let prefill = StageOutputEvent {
            pd_prefill_stage: Some(0),
            ..output(0, true, false)
        };
        assert!(plan_stage_output(&state, &prefill).capture_pd_prefill);
    }

    #[test]
    fn graph_segment_finish_does_not_mark_terminal() {
        let mut state = progress(1);
        state.streaming = true;
        let event = StageOutputEvent {
            segment_finished: true,
            ..output(1, true, true)
        };
        let plan = plan_stage_output(&state, &event);
        assert!(!plan.mark_stage_finished && !plan.request_finished);
    }

    #[test]
    fn graph_forward_gate() {
        let mut state = progress(2);
        state.submitted_stage_ids = set(&[0]);
        let check = ForwardCheck {
            next_stage: 1,
            num_stages: 3,
            finished: true,
            ..ForwardCheck::default()
        };
        let never = |_| -> Result<bool, ()> { panic!("probe not expected") };
        let no_cfg = || Ok::<_, ()>(false);
        assert_eq!(
            forward_decision(&state, &check, never, no_cfg),
            Ok(ForwardDecision::Forward)
        );
        let chunked = ForwardCheck {
            async_chunk: true,
            ..check
        };
        assert_eq!(
            forward_decision(&state, &chunked, |_| Ok(true), no_cfg),
            Ok(ForwardDecision::Skip)
        );
        assert_eq!(
            forward_decision(&state, &check, never, || Ok(true)),
            Ok(ForwardDecision::DeferCfg)
        );
        state.submitted_stage_ids = set(&[0, 1]);
        assert_eq!(
            forward_decision(&state, &check, never, no_cfg),
            Ok(ForwardDecision::Skip)
        );
        state.streaming = true;
        assert_eq!(
            forward_decision(&state, &check, never, no_cfg),
            Ok(ForwardDecision::Forward)
        );
        state.skip_legacy_stage_forward = true;
        assert_eq!(
            forward_decision(&state, &check, never, no_cfg),
            Ok(ForwardDecision::Skip)
        );
        let beyond = ForwardCheck {
            next_stage: 3,
            ..check
        };
        assert_eq!(
            forward_decision(&progress(5), &beyond, never, no_cfg),
            Ok(ForwardDecision::Skip)
        );
    }

    #[test]
    fn graph_forward_cfg_probe_is_lazy() {
        let never = || -> Result<bool, ()> { panic!("cfg probe not expected") };
        let segment = ForwardCheck {
            next_stage: 1,
            num_stages: 2,
            segment_finished: true,
            ..ForwardCheck::default()
        };
        assert_eq!(
            forward_decision(&progress(1), &segment, |_| Ok(false), never),
            Ok(ForwardDecision::Forward)
        );
        let finished = ForwardCheck {
            finished: true,
            ..segment
        };
        assert_eq!(
            forward_decision(&progress(0), &finished, |_| Ok(false), never),
            Ok(ForwardDecision::Skip)
        );
    }

    #[test]
    fn graph_forward_probe_errors_propagate() {
        let check = ForwardCheck {
            next_stage: 1,
            num_stages: 2,
            finished: true,
            async_chunk: true,
            ..ForwardCheck::default()
        };
        assert_eq!(
            forward_decision(&progress(1), &check, |_| Err("boom"), || Ok(false)),
            Err("boom")
        );
        assert_eq!(
            forward_decision(&progress(1), &check, |_| Ok(false), || Err("cfg")),
            Err("cfg")
        );
    }

    #[test]
    fn graph_streaming_forward_updates() {
        let mut state = progress(1);
        state.streaming = true;
        assert!(first_forward_is_final(&state, true, true));
        assert!(!needs_terminal_forward(&state, true, true, true));
        assert!(needs_terminal_forward(&state, true, true, false));
        assert!(!needs_terminal_forward(&state, false, true, false));
        state.session_owned = true;
        assert!(!needs_terminal_forward(&state, true, true, false));
    }

    #[test]
    fn graph_raw_terminal_marks_and_actions() {
        let mut state = progress(1);
        assert!(!plan_raw_terminal_mark(&state, 1, false, false).terminal);
        assert!(!plan_raw_terminal_mark(&state, 1, true, true).terminal);
        let mark = plan_raw_terminal_mark(&state, 0, true, false);
        assert!(mark.terminal && mark.mark_stage_finished && !mark.mark_final_output_finished);
        assert!(plan_raw_terminal_mark(&state, 1, true, false).mark_final_output_finished);
        assert_eq!(
            plan_raw_terminal_finish(&state, false, true),
            RawTerminalAction::Ignore
        );
        state.finished_final_output_stage_ids = set(&[1]);
        assert_eq!(
            plan_raw_terminal_finish(&state, false, true),
            RawTerminalAction::EmitEmptyTerminal
        );
        assert_eq!(
            plan_raw_terminal_finish(&state, false, false),
            RawTerminalAction::Ignore
        );
        state.session_owned = true;
        assert_eq!(
            plan_raw_terminal_finish(&state, true, true),
            RawTerminalAction::SessionOwned
        );
    }

    #[test]
    fn graph_abort_flags_mark_last_output_per_request() {
        assert_eq!(
            terminal_abort_flags(&["a", "b", "a", "c"]),
            vec![false, true, true, true]
        );
        assert!(terminal_abort_flags::<&str>(&[]).is_empty());
        assert!(pool_collects_abort_outputs(true, false));
        assert!(!pool_collects_abort_outputs(true, true));
        let mut state = progress(2);
        assert!(state.targets_final_output(2) && !state.targets_final_output(1));
        state.final_output_stage_ids = set(&[1]);
        assert!(state.targets_final_output(1) && !state.targets_final_output(2));
    }

    #[test]
    fn graph_cleanup_plans_orphans_and_companions() {
        let member = |id: &str, parent: Option<&str>, done: bool| CleanupMember {
            request_id: id.to_owned(),
            cfg_parent: parent.map(str::to_owned),
            companion_done: done,
        };
        let plan = plan_cleanup(&[
            member("c1", Some("p"), false),
            member("c1", Some("p"), false),
            member("c2", Some("p"), false),
            member("c3", Some("q"), true),
            member("c4", Some("r"), false),
            member("r", None, false),
        ]);
        assert_eq!(plan.request_ids, vec!["c1", "c2", "c3", "c4", "r"]);
        assert_eq!(
            plan.orphaned_parents,
            vec![("p".to_owned(), "c1".to_owned())]
        );
        let ids = extend_cleanup_ids(
            vec!["p".into(), "x".into()],
            vec![
                vec!["c1".into(), "x".into()],
                vec!["c1".into(), "c2".into()],
            ],
        );
        assert_eq!(ids, vec!["p", "x", "c1", "c2"]);
    }
}
