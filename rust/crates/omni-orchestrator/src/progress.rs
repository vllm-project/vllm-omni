// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Per-request stage progress owned by the control plane.
//!
//! Holds the stage sets and submit times a registered request accumulates:
//! its final-output targets, the stages that finished and finished with final
//! output, and the stages it was submitted to with their wall-clock submit
//! time. Submit times keep submission order, as the Python dict did, and a
//! resubmitted stage keeps its position. Routing reads a [`RequestProgress`]
//! built from this state without copying it through Python.

use std::collections::BTreeSet;

use indexmap::IndexMap;

use crate::graph::{RequestProgress, StageId};

/// One of the stage sets held in [`StageProgress`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageSet {
    FinalOutput,
    FinishedFinalOutput,
    Finished,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StageProgress {
    final_output: BTreeSet<StageId>,
    finished_final_output: BTreeSet<StageId>,
    finished: BTreeSet<StageId>,
    submitted: IndexMap<StageId, f64>,
}

impl StageProgress {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&self, which: StageSet) -> &BTreeSet<StageId> {
        match which {
            StageSet::FinalOutput => &self.final_output,
            StageSet::FinishedFinalOutput => &self.finished_final_output,
            StageSet::Finished => &self.finished,
        }
    }

    pub fn set_mut(&mut self, which: StageSet) -> &mut BTreeSet<StageId> {
        match which {
            StageSet::FinalOutput => &mut self.final_output,
            StageSet::FinishedFinalOutput => &mut self.finished_final_output,
            StageSet::Finished => &mut self.finished,
        }
    }

    /// Submit times in submission order.
    pub fn submitted(&self) -> &IndexMap<StageId, f64> {
        &self.submitted
    }

    /// Records a submit time; a resubmitted stage keeps its position.
    pub fn submit(&mut self, stage: StageId, submit_ts: f64) -> Option<f64> {
        self.submitted.insert(stage, submit_ts)
    }

    /// Forgets a submission, keeping the remaining stages in order.
    pub fn withdraw(&mut self, stage: StageId) -> Option<f64> {
        self.submitted.shift_remove(&stage)
    }

    pub fn replace_submitted(&mut self, submitted: IndexMap<StageId, f64>) {
        self.submitted = submitted;
    }

    pub fn clear_submitted(&mut self) {
        self.submitted.clear();
    }

    /// `base` with its stage sets taken from this progress; scalar fields are kept.
    pub fn request_progress(&self, base: RequestProgress) -> RequestProgress {
        RequestProgress {
            final_output_stage_ids: self.final_output.clone(),
            finished_final_output_stage_ids: self.finished_final_output.clone(),
            finished_stage_ids: self.finished.clone(),
            submitted_stage_ids: self.submitted.keys().copied().collect(),
            ..base
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submissions_keep_order_and_position_on_resubmit() {
        let mut progress = StageProgress::new();
        assert_eq!(progress.submit(2, 1.0), None);
        progress.submit(0, 2.0);
        assert_eq!(progress.submit(2, 3.0), Some(1.0));
        assert_eq!(
            progress.submitted().iter().collect::<Vec<_>>(),
            [(&2, &3.0), (&0, &2.0)]
        );
        progress.submit(1, 4.0);
        assert_eq!(progress.withdraw(2), Some(3.0));
        assert_eq!(progress.withdraw(2), None);
        assert_eq!(progress.submitted().keys().collect::<Vec<_>>(), [&0, &1]);
    }

    #[test]
    fn sets_are_independent() {
        let mut progress = StageProgress::new();
        progress.set_mut(StageSet::Finished).insert(1);
        progress.set_mut(StageSet::FinalOutput).extend([1, 2]);
        assert!(progress.set(StageSet::FinishedFinalOutput).is_empty());
        assert_eq!(progress.set(StageSet::Finished), &BTreeSet::from([1]));
        assert_eq!(progress.set(StageSet::FinalOutput), &BTreeSet::from([1, 2]));
    }

    #[test]
    fn request_progress_feeds_completion_checks() {
        let mut progress = StageProgress::new();
        progress.set_mut(StageSet::FinalOutput).extend([1, 2]);
        progress.submit(0, 0.0);
        progress.submit(1, 0.0);
        let base = RequestProgress {
            final_stage_id: 2,
            streaming: true,
            ..RequestProgress::default()
        };

        let view = progress.request_progress(base.clone());
        assert!(view.streaming);
        assert_eq!(view.final_stage_id, 2);
        assert_eq!(view.submitted_stage_ids, BTreeSet::from([0, 1]));
        assert!(!view.submitted_stages_finished());
        assert!(!view.final_output_complete());

        progress.set_mut(StageSet::Finished).extend([0, 1]);
        progress
            .set_mut(StageSet::FinishedFinalOutput)
            .extend([1, 2]);
        let view = progress.request_progress(base);
        assert!(view.submitted_stages_finished());
        assert!(view.final_output_complete());
    }
}
