// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Authoritative registry of live orchestrator requests.
//!
//! Entries keep insertion order, as the Python `request_states` dict did. Each
//! registration gets a generation that is never reused, so a callback holding
//! `(request_id, generation)` can tell its request from a later one under the
//! same id. Duplex ownership (session, fence epoch and turn, control plane) is
//! held per entry and may be rebound while the generation stays fixed, so an
//! operation spanning an await captures a [`Submission`] that also binds the
//! fence it was issued under.

use indexmap::IndexMap;

/// Duplex ownership of a request; all fields empty for turn-based requests.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Owner {
    pub session_id: Option<String>,
    pub epoch: Option<i64>,
    pub turn_id: Option<i64>,
    pub control_plane: bool,
}

/// Registration and duplex fence observed when an operation was issued.
///
/// Admitted only while the id still has that generation and fence, or is
/// still unregistered if it was then. Control-plane status is not part of the
/// fence and may change under rebind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Submission {
    request_id: String,
    generation: Option<u64>,
    session_id: Option<String>,
    epoch: Option<i64>,
    turn_id: Option<i64>,
}

impl Submission {
    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    pub fn generation(&self) -> Option<u64> {
        self.generation
    }

    fn admits<P>(&self, entry: Option<&Entry<P>>) -> bool {
        match (self.generation, entry) {
            (None, None) => true,
            (Some(generation), Some(entry)) => {
                let owner = &entry.owner;
                entry.generation == generation
                    && owner.session_id == self.session_id
                    && owner.epoch == self.epoch
                    && owner.turn_id == self.turn_id
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry<P> {
    pub generation: u64,
    pub owner: Owner,
    pub payload: P,
}

#[derive(Debug, Clone)]
pub struct Registry<P> {
    entries: IndexMap<String, Entry<P>>,
    last_generation: u64,
}

impl<P> Default for Registry<P> {
    fn default() -> Self {
        Self {
            entries: IndexMap::new(),
            last_generation: 0,
        }
    }
}

impl<P> Registry<P> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, request_id: &str) -> Option<&Entry<P>> {
        self.entries.get(request_id)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Entry<P>)> {
        self.entries.iter().map(|(id, entry)| (id.as_str(), entry))
    }

    /// Registers `payload` under a fresh generation and returns it with the
    /// replaced entry. A replaced id keeps its position, as dict assignment does.
    pub fn insert(
        &mut self,
        request_id: &str,
        payload: P,
        owner: Owner,
    ) -> (u64, Option<Entry<P>>) {
        self.last_generation += 1;
        let generation = self.last_generation;
        let entry = Entry {
            generation,
            owner,
            payload,
        };
        let previous = match self.entries.get_mut(request_id) {
            Some(slot) => Some(std::mem::replace(slot, entry)),
            None => {
                self.entries.insert(request_id.to_owned(), entry);
                None
            }
        };
        (generation, previous)
    }

    /// Replaces the ownership of a live request without starting a new lifetime.
    pub fn rebind(&mut self, request_id: &str, owner: Owner) -> Option<u64> {
        let entry = self.entries.get_mut(request_id)?;
        entry.owner = owner;
        Some(entry.generation)
    }

    /// Highest registration visible when a replica read completed.
    pub fn sequence(&self) -> u64 {
        self.last_generation
    }

    /// Internal stage IDs can be absent from this registry. Drop only
    /// deliveries positively attributed to a later registration.
    pub fn superseded(&self, request_id: &str, read_at: u64) -> bool {
        self.generation(request_id).is_some_and(|g| g > read_at)
    }

    pub fn generation(&self, request_id: &str) -> Option<u64> {
        self.entries.get(request_id).map(|entry| entry.generation)
    }

    pub fn is_current(&self, request_id: &str, generation: u64) -> bool {
        self.generation(request_id) == Some(generation)
    }

    /// Captures the live registration and fence of `request_id`, or its absence.
    pub fn submission(&self, request_id: &str) -> Submission {
        let entry = self.entries.get(request_id);
        let owner = entry.map(|entry| entry.owner.clone()).unwrap_or_default();
        Submission {
            request_id: request_id.to_owned(),
            generation: entry.map(|entry| entry.generation),
            session_id: owner.session_id,
            epoch: owner.epoch,
            turn_id: owner.turn_id,
        }
    }

    /// Whether `submission` still names the live registration and fence.
    pub fn admits(&self, submission: &Submission) -> bool {
        submission.admits(self.entries.get(&submission.request_id))
    }

    /// Borrow a current payload without exposing mutable registration metadata.
    /// The host supplies whether abort cleanup still owns the submission.
    pub fn current_mut(
        &mut self,
        submission: &Submission,
        aborting: bool,
    ) -> Option<(&Owner, &mut P)> {
        if aborting {
            return None;
        }
        let entry = self.entries.get_mut(&submission.request_id)?;
        submission
            .admits(Some(entry))
            .then_some((&entry.owner, &mut entry.payload))
    }

    /// Removes a request whatever its generation, keeping the others in order.
    pub fn remove(&mut self, request_id: &str) -> Option<Entry<P>> {
        self.entries.shift_remove(request_id)
    }

    /// Removes a request only if `generation` is still its live registration.
    pub fn retire(&mut self, request_id: &str, generation: u64) -> Option<Entry<P>> {
        if self.is_current(request_id, generation) {
            self.remove(request_id)
        } else {
            None
        }
    }

    /// Empties the registry; generations keep counting so none is reissued.
    pub fn drain(&mut self) -> Vec<Entry<P>> {
        self.entries.drain(..).map(|(_, entry)| entry).collect()
    }

    /// Control-plane requests owned by `session_id`, in registration order.
    pub fn session_sidecars(&self, session_id: &str) -> Vec<&str> {
        crate::duplex::session_sidecars(
            session_id,
            self.iter().filter_map(|(id, entry)| {
                let owner = entry.owner.session_id.as_deref()?;
                Some((id, entry.owner.control_plane, owner))
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn duplex(session: &str, epoch: i64, control_plane: bool) -> Owner {
        Owner {
            session_id: Some(session.to_owned()),
            epoch: Some(epoch),
            turn_id: Some(0),
            control_plane,
        }
    }

    fn ids<P>(registry: &Registry<P>) -> Vec<&str> {
        registry.iter().map(|(id, _)| id).collect()
    }

    #[test]
    fn queued_delivery_precedes_reuse_of_external_id() {
        let mut entries = Registry::new();
        entries.insert("first", (), Owner::default());
        let read = entries.sequence();
        entries.insert("second", (), Owner::default());
        assert!(!entries.superseded("first", read));
        assert!(!entries.superseded("internal-id", read));
        entries.remove("first");
        entries.insert("first", (), Owner::default());
        assert!(entries.superseded("first", read));
        assert!(!entries.superseded("first", entries.sequence()));
    }

    #[test]
    fn registration_lifecycle_keeps_insertion_order() {
        let mut registry = Registry::new();
        let (a, _) = registry.insert("a", 1, Owner::default());
        let (b, _) = registry.insert("b", 2, Owner::default());
        registry.insert("c", 3, Owner::default());
        assert!(a < b);
        assert_eq!(ids(&registry), ["a", "b", "c"]);

        let removed = registry.remove("b").unwrap();
        assert_eq!((removed.generation, removed.payload), (b, 2));
        assert_eq!(ids(&registry), ["a", "c"]);
        assert!(registry.remove("b").is_none());

        assert_eq!(registry.drain().len(), 2);
        assert!(registry.is_empty());
    }

    #[test]
    fn replacement_keeps_position_and_starts_new_lifetime() {
        let mut registry = Registry::new();
        let (first, _) = registry.insert("a", "old", Owner::default());
        registry.insert("b", "other", Owner::default());
        let (second, previous) = registry.insert("a", "new", Owner::default());
        assert_ne!(first, second);
        assert_eq!(previous.unwrap().payload, "old");
        assert_eq!(ids(&registry), ["a", "b"]);
        assert!(!registry.is_current("a", first));
        assert!(registry.is_current("a", second));
    }

    #[test]
    fn stale_callback_cannot_retire_reused_request_id() {
        let mut registry = Registry::new();
        let (stale, _) = registry.insert("r", "first", Owner::default());
        assert_eq!(registry.retire("r", stale).unwrap().payload, "first");
        let (live, _) = registry.insert("r", "second", Owner::default());

        assert!(registry.retire("r", stale).is_none());
        assert_eq!(registry.get("r").unwrap().payload, "second");
        assert!(registry.retire("missing", live).is_none());
        assert_eq!(registry.retire("r", live).unwrap().payload, "second");
        assert!(registry.retire("r", live).is_none());
    }

    #[test]
    fn generations_are_never_reissued_after_drain() {
        let mut registry = Registry::new();
        let (before, _) = registry.insert("r", (), Owner::default());
        registry.drain();
        let (after, _) = registry.insert("r", (), Owner::default());
        assert!(after > before);
        assert!(!registry.is_current("r", before));
    }

    #[test]
    fn rebind_updates_fence_without_new_generation() {
        let mut registry = Registry::new();
        let (generation, _) = registry.insert("r", (), duplex("s", 1, false));
        assert_eq!(registry.rebind("r", duplex("s", 2, true)), Some(generation));
        assert_eq!(registry.get("r").unwrap().owner, duplex("s", 2, true));
        assert!(registry.is_current("r", generation));
        assert_eq!(registry.rebind("missing", Owner::default()), None);
    }

    #[test]
    fn session_sidecars_follow_ownership() {
        let mut registry = Registry::new();
        registry.insert("turn", (), Owner::default());
        registry.insert("data", (), duplex("s", 0, false));
        registry.insert("atd", (), duplex("s", 0, true));
        registry.insert("other", (), duplex("t", 0, true));
        registry.insert("late", (), duplex("s", 3, false));
        assert_eq!(registry.session_sidecars("s"), ["atd"]);

        registry.rebind("late", duplex("s", 3, true));
        assert_eq!(registry.session_sidecars("s"), ["atd", "late"]);
        registry.remove("atd");
        assert_eq!(registry.session_sidecars("s"), ["late"]);
        assert!(registry.session_sidecars("absent").is_empty());
    }

    #[test]
    fn submission_binds_generation_and_fence() {
        let mut registry = Registry::new();
        let absent = registry.submission("r");
        assert!(registry.admits(&absent));
        assert!(registry.current_mut(&absent, false).is_none());

        registry.insert("r", 0, duplex("s", 1, false));
        assert!(!registry.admits(&absent));
        let issued = registry.submission("r");
        assert!(registry.current_mut(&issued, true).is_none());
        *registry.current_mut(&issued, false).unwrap().1 += 1;

        registry.rebind("r", duplex("s", 1, true));
        assert!(registry.admits(&issued), "control plane is not fenced");
        let next_turn = Owner {
            turn_id: Some(1),
            ..duplex("s", 1, false)
        };
        let generation = registry.rebind("r", next_turn.clone());
        assert!(!registry.admits(&issued) && registry.current_mut(&issued, false).is_none());
        let current = registry.submission("r");
        assert_eq!((current.generation, current.turn_id), (generation, Some(1)));
        assert!(registry.admits(&current));

        for owner in [
            duplex("s", 2, false),
            duplex("t", 1, false),
            Owner::default(),
        ] {
            registry.rebind("r", owner);
            assert!(!registry.admits(&current));
        }
        registry.rebind("r", next_turn.clone());
        assert!(registry.admits(&current));

        registry.insert("r", 0, next_turn.clone());
        assert!(!registry.admits(&current), "replacement");
        let replaced = registry.submission("r");
        registry.remove("r");
        assert!(!registry.admits(&replaced), "abort");
        registry.insert("r", 0, next_turn);
        assert!(!registry.admits(&replaced), "reuse after abort");
        assert_eq!(registry.get("r").unwrap().payload, 0);
    }
}
