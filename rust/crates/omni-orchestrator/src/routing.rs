// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use omni_wire_schema::legacy_json::{ReplicaInfo, ReplicaStatus};

use crate::core::Stage;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaView {
    pub stage_id: u32,
    pub input_addr: String,
    pub up: bool,
}

impl From<&ReplicaInfo> for ReplicaView {
    fn from(info: &ReplicaInfo) -> Self {
        Self {
            stage_id: info.stage_id,
            input_addr: info.input_addr.clone(),
            up: info.status == ReplicaStatus::Up,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClusterView {
    replicas: Vec<ReplicaView>,
    attached: BTreeMap<u32, BTreeMap<String, u32>>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AttachmentError {
    #[error("attachment for unknown stage {0}")]
    UnknownStage(u32),
    #[error("attachment for stage {0} has a blank input address")]
    BlankAddress(u32),
    #[error("stage {stage} input `{input_addr}` is attached more than once")]
    DuplicateAddress { stage: u32, input_addr: String },
    #[error("stage {stage} slot {replica_id} is attached more than once")]
    DuplicateSlot { stage: u32, replica_id: u32 },
}

impl ClusterView {
    /// Builds a view with no replicas from validated attachments; attach the
    /// snapshot with [`ClusterView::with_replicas`]. Within one stage every
    /// input address and every slot must be attached at most once.
    pub fn new(
        attached: impl IntoIterator<Item = (u32, String, u32)>,
    ) -> Result<Self, AttachmentError> {
        let mut by_stage: BTreeMap<u32, BTreeMap<String, u32>> = BTreeMap::new();
        let mut slots = BTreeSet::new();
        for (stage, addr, id) in attached {
            Stage::try_from(stage).map_err(|e| AttachmentError::UnknownStage(e.0))?;
            if addr.trim().is_empty() {
                return Err(AttachmentError::BlankAddress(stage));
            }
            match by_stage.entry(stage).or_default().entry(addr) {
                Entry::Occupied(e) => {
                    return Err(AttachmentError::DuplicateAddress {
                        stage,
                        input_addr: e.key().clone(),
                    })
                }
                Entry::Vacant(e) => {
                    e.insert(id);
                }
            }
            if !slots.insert((stage, id)) {
                return Err(AttachmentError::DuplicateSlot {
                    stage,
                    replica_id: id,
                });
            }
        }
        Ok(Self {
            replicas: Vec::new(),
            attached: by_stage,
        })
    }

    pub fn with_replicas(mut self, replicas: Vec<ReplicaView>) -> Self {
        self.replicas = replicas;
        self
    }

    fn serviceable(&self, stage: Stage) -> Vec<(&str, u32)> {
        let Some(attached) = self.attached.get(&stage.id()) else {
            return Vec::new();
        };
        self.replicas
            .iter()
            .filter(|r| r.stage_id == stage.id() && r.up)
            .filter_map(|r| {
                let addr = r.input_addr.as_str();
                attached.get(addr).map(|&id| (addr, id))
            })
            .collect()
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SlotAddresses {
    by_addr: [BTreeMap<String, u32>; Stage::COUNT],
    by_slot: [BTreeMap<u32, String>; Stage::COUNT],
}

impl SlotAddresses {
    pub fn observe(&mut self, view: &ClusterView) {
        for stage in Stage::ALL {
            let Some(attached) = view.attached.get(&stage.id()) else {
                continue;
            };
            for (addr, &slot) in attached {
                self.assign(stage, slot, addr);
            }
        }
    }

    fn assign(&mut self, stage: Stage, slot: u32, addr: &str) {
        let by_addr = &mut self.by_addr[stage.index()];
        if by_addr.get(addr) == Some(&slot) {
            return;
        }
        let by_slot = &mut self.by_slot[stage.index()];
        if let Some(previous) = by_addr.insert(addr.to_string(), slot) {
            by_slot.remove(&previous);
        }
        if let Some(previous) = by_slot.insert(slot, addr.to_string()) {
            by_addr.remove(&previous);
        }
    }

    pub fn slot(&self, stage: Stage, addr: &str) -> Option<u32> {
        self.by_addr[stage.index()].get(addr).copied()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Route {
    pub candidates: Vec<String>,
    pub selected: Option<(String, u32)>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Router {
    cursors: [usize; Stage::COUNT],
    bindings: [BTreeMap<String, String>; Stage::COUNT],
}

impl Router {
    pub fn with_cursors(cursors: impl IntoIterator<Item = (Stage, usize)>) -> Self {
        let mut router = Self::default();
        for (stage, cursor) in cursors {
            router.cursors[stage.index()] = cursor;
        }
        router
    }

    pub fn route(&mut self, view: &ClusterView, stage: Stage, request: &str) -> Route {
        let serviceable = view.serviceable(stage);
        let candidates = serviceable.iter().map(|(a, _)| a.to_string()).collect();
        let bindings = &mut self.bindings[stage.index()];

        if let Some(bound) = bindings.get(request) {
            if let Some(&(addr, id)) = serviceable.iter().find(|(a, _)| a == bound) {
                let selected = Some((addr.to_string(), id));
                return Route {
                    candidates,
                    selected,
                };
            }
            bindings.remove(request);
        }

        if serviceable.is_empty() {
            return Route {
                candidates,
                selected: None,
            };
        }
        let n = serviceable.len();
        let cursor = &mut self.cursors[stage.index()];
        let idx = *cursor % n;
        *cursor = (idx + 1) % n;

        let (addr, id) = serviceable[idx];
        bindings.insert(request.to_string(), addr.to_string());
        Route {
            candidates,
            selected: Some((addr.to_string(), id)),
        }
    }

    pub fn bind(&mut self, stage: Stage, request: &str, input_addr: &str) {
        self.bindings[stage.index()].insert(request.to_string(), input_addr.to_string());
    }

    pub fn release(&mut self, request: &str) {
        for bindings in &mut self.bindings {
            bindings.remove(request);
        }
    }

    pub fn binding(&self, stage: Stage, request: &str) -> Option<&str> {
        self.bindings[stage.index()]
            .get(request)
            .map(String::as_str)
    }

    #[cfg(test)]
    pub fn cursor(&self, stage: Stage) -> usize {
        self.cursors[stage.index()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rep(stage: u32, addr: &str, up: bool) -> ReplicaView {
        ReplicaView {
            stage_id: stage,
            input_addr: addr.into(),
            up,
        }
    }

    fn view() -> ClusterView {
        ClusterView::new([
            (0, "a".into(), 10),
            (0, "b".into(), 11),
            (0, "c".into(), 12),
            (1, "x".into(), 20),
            (1, "d".into(), 21),
        ])
        .unwrap()
        .with_replicas(vec![
            rep(0, "a", true),
            rep(0, "b", false),
            rep(0, "c", true),
            rep(0, "d", true),
            rep(1, "x", true),
        ])
    }

    #[test]
    fn slot_addresses_survive_detach_and_yield_to_reuse() {
        let attach = |members: &[(&str, u32)]| {
            ClusterView::new(members.iter().map(|&(a, id)| (1, a.to_string(), id))).unwrap()
        };
        let mut slots = SlotAddresses::default();
        slots.observe(&attach(&[("x", 0)]));
        slots.observe(&attach(&[]));
        assert_eq!(slots.slot(Stage::One, "x"), Some(0));
        assert_eq!(slots.slot(Stage::Zero, "x"), None);
        slots.observe(&attach(&[("y", 0)]));
        assert_eq!(slots.slot(Stage::One, "x"), None);
        assert_eq!(slots.slot(Stage::One, "y"), Some(0));
        slots.observe(&attach(&[("x", 0)]));
        assert_eq!(slots.slot(Stage::One, "x"), Some(0));
        assert_eq!(slots.slot(Stage::One, "y"), None);
        slots.observe(&attach(&[("y", 1)]));
        assert_eq!(slots.slot(Stage::One, "y"), Some(1));
        assert_eq!(slots.slot(Stage::One, "x"), Some(0));
        assert_eq!(slots.by_slot[Stage::One.index()].len(), 2);
    }

    #[test]
    fn filters_down_and_unattached_and_preserves_order() {
        let v = view();
        assert_eq!(v.serviceable(Stage::Zero), vec![("a", 10), ("c", 12)]);
        assert_eq!(v.serviceable(Stage::One), vec![("x", 20)]);
    }

    #[test]
    fn round_robin_wraps_per_stage() {
        let v = view();
        let mut r = Router::with_cursors([(Stage::Zero, 5)]);
        let picks: Vec<_> = ["r1", "r2", "r3"]
            .iter()
            .map(|id| r.route(&v, Stage::Zero, id).selected.unwrap().1)
            .collect();
        assert_eq!(picks, vec![12, 10, 12]);
        assert_eq!(r.cursor(Stage::One), 0);
        r.route(&v, Stage::One, "r1");
        assert_eq!(r.cursor(Stage::One), 0);
    }

    #[test]
    fn cursor_at_usize_max_does_not_overflow() {
        let v = view();
        let mut r = Router::with_cursors([(Stage::Zero, usize::MAX), (Stage::One, usize::MAX)]);
        assert_eq!(r.route(&v, Stage::Zero, "r").selected.unwrap().1, 12);
        assert_eq!(r.cursor(Stage::Zero), 0);
        assert_eq!(r.route(&v, Stage::One, "r").selected.unwrap().1, 20);
        assert_eq!(r.cursor(Stage::One), 0);
    }

    #[test]
    fn seeded_binding_wins_and_stale_seed_is_evicted() {
        let v = view();
        let mut r = Router::default();
        r.bind(Stage::Zero, "r", "c");
        assert_eq!(
            r.route(&v, Stage::Zero, "r").selected,
            Some(("c".into(), 12))
        );
        assert_eq!(r.cursor(Stage::Zero), 0, "binding does not advance cursor");
        r.bind(Stage::Zero, "s", "b");
        assert_eq!(
            r.route(&v, Stage::Zero, "s").selected,
            Some(("a".into(), 10))
        );
        assert_eq!(r.binding(Stage::Zero, "s"), Some("a"));
        assert_eq!(r.cursor(Stage::Zero), 1);
        r.bind(Stage::Zero, "t", "zz");
        let none = r.route(&ClusterView::default(), Stage::Zero, "t");
        assert_eq!(none.selected, None);
        assert_eq!(r.binding(Stage::Zero, "t"), None);
    }

    #[test]
    fn binding_reused_without_advancing_cursor() {
        let v = view();
        let mut r = Router::default();
        assert_eq!(r.route(&v, Stage::Zero, "r").selected.unwrap().0, "a");
        assert_eq!(r.cursor(Stage::Zero), 1);
        assert_eq!(r.route(&v, Stage::Zero, "r").selected.unwrap().0, "a");
        assert_eq!(r.cursor(Stage::Zero), 1);
    }

    #[test]
    fn stale_binding_dropped_and_reselected() {
        let mut r = Router::default();
        r.route(&view(), Stage::Zero, "r");
        let v2 = ClusterView::new([(0, "a".into(), 10), (0, "c".into(), 12)])
            .unwrap()
            .with_replicas(vec![rep(0, "a", false), rep(0, "c", true)]);
        let route = r.route(&v2, Stage::Zero, "r");
        assert_eq!(route.selected, Some(("c".into(), 12)));
        assert_eq!(r.binding(Stage::Zero, "r"), Some("c"));
    }

    #[test]
    fn empty_defers_without_binding_or_cursor_change() {
        let mut r = Router::with_cursors([(Stage::Zero, 3)]);
        let route = r.route(&ClusterView::default(), Stage::Zero, "r");
        assert_eq!(
            route,
            Route {
                candidates: vec![],
                selected: None
            }
        );
        assert_eq!(r.binding(Stage::Zero, "r"), None);
        assert_eq!(r.cursor(Stage::Zero), 3);
    }

    #[test]
    fn release_clears_all_stages() {
        let v = view();
        let mut r = Router::default();
        r.route(&v, Stage::Zero, "r");
        r.route(&v, Stage::One, "r");
        r.release("r");
        assert_eq!(r.binding(Stage::Zero, "r"), None);
        assert_eq!(r.binding(Stage::One, "r"), None);
    }
}
