// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use super::shm::ShmPool;
use super::{ConnectorError, TransferDescriptor};

pub const DEFAULT_TOMBSTONE_CAPACITY: usize = 4096;

#[derive(Debug, Clone)]
struct TrackedLease {
    pool_name: String,
    pool_id: [u8; 16],
    slot: u32,
    generation: u64,
    reader_mask: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegisterOutcome {
    Tracked,
    CancelledLateArrival { cancelled: bool },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AbortReport {
    pub tracked_leases: usize,
    pub cancelled_slots: usize,
    pub already_claimed_or_stale: usize,
    pub errors: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TrackerStats {
    pub active_requests: usize,
    pub active_leases: usize,
    pub tombstones: usize,
    pub attached_pools: usize,
}

struct TrackerInner {
    pools: HashMap<String, Arc<ShmPool>>,
    leases: HashMap<String, Vec<TrackedLease>>,
    aborted: HashSet<String>,
    aborted_order: VecDeque<String>,
    tombstone_cap: usize,
}

impl TrackerInner {
    fn record_tombstone(&mut self, request_id: &str) {
        if self.tombstone_cap == 0 || self.aborted.contains(request_id) {
            return;
        }
        while self.aborted.len() >= self.tombstone_cap {
            let Some(evicted) = self.aborted_order.pop_front() else { break };
            self.aborted.remove(&evicted);
        }
        self.aborted.insert(request_id.to_string());
        self.aborted_order.push_back(request_id.to_string());
    }
}

pub struct RequestLeaseTracker {
    inner: Mutex<TrackerInner>,
}

fn normalize_pool_name(pool_name: &str) -> Result<String, ConnectorError> {
    if pool_name.is_empty() || pool_name.len() > 200 {
        return Err(ConnectorError::InvalidArgument("invalid pool_name length"));
    }
    let norm = if pool_name.starts_with('/') { pool_name.to_string() } else { format!("/{pool_name}") };
    if norm[1..].contains('/') || norm.contains('\0') {
        return Err(ConnectorError::InvalidArgument("pool_name must not contain '/' or NUL"));
    }
    Ok(norm)
}

impl Default for RequestLeaseTracker {
    fn default() -> Self { Self::new(DEFAULT_TOMBSTONE_CAPACITY) }
}

impl RequestLeaseTracker {
    pub fn new(tombstone_capacity: usize) -> Self {
        Self {
            inner: Mutex::new(TrackerInner {
                pools: HashMap::new(),
                leases: HashMap::new(),
                aborted: HashSet::new(),
                aborted_order: VecDeque::new(),
                tombstone_cap: tombstone_capacity,
            }),
        }
    }

    pub fn attach_pool(&self, pool_name: &str) -> Result<bool, ConnectorError> {
        let norm = normalize_pool_name(pool_name)?;
        if self.inner.lock().unwrap_or_else(|e| e.into_inner()).pools.get(&norm).is_some_and(|p| !p.is_closed()) {
            return Ok(false);
        }
        let pool = Arc::new(ShmPool::attach_control(&norm)?);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.pools.get(&norm).is_some_and(|p| !p.is_closed() && p.pool_id() == pool.pool_id()) {
            return Ok(false);
        }
        inner.pools.insert(norm, pool);
        Ok(true)
    }

    pub fn detach_pool(&self, pool_name: &str) -> bool {
        normalize_pool_name(pool_name)
            .ok()
            .is_some_and(|norm| self.inner.lock().unwrap_or_else(|e| e.into_inner()).pools.remove(&norm).is_some())
    }

    pub fn close(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.pools.clear();
        inner.leases.clear();
        inner.aborted.clear();
        inner.aborted_order.clear();
    }

    fn ensure_pool_for_id(&self, norm_name: &str, expected_id: [u8; 16]) -> Result<Option<Arc<ShmPool>>, ConnectorError> {
        if let Some(pool) = self.inner.lock().unwrap_or_else(|e| e.into_inner()).pools.get(norm_name).cloned() {
            if pool.pool_id() == expected_id && !pool.is_closed() {
                return Ok(Some(pool));
            }
        }
        let attached = Arc::new(ShmPool::attach_control(norm_name)?);
        let matches = attached.pool_id() == expected_id;
        if !attached.is_closed() {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let should_replace = match inner.pools.get(norm_name) {
                None => true,
                Some(cur) => cur.is_closed() || (matches && cur.pool_id() != attached.pool_id()),
            };
            if should_replace {
                inner.pools.insert(norm_name.to_string(), Arc::clone(&attached));
            }
        }
        Ok(matches.then_some(attached))
    }

    pub fn register_descriptor(
        &self, request_id: &str, pool_name: &str, desc_bytes: &[u8], reader_mask: u8,
    ) -> Result<RegisterOutcome, ConnectorError> {
        if request_id.is_empty() || reader_mask == 0 {
            return Err(ConnectorError::InvalidArgument("invalid request_id or reader_mask"));
        }
        let (norm, desc) = (normalize_pool_name(pool_name)?, TransferDescriptor::decode(desc_bytes)?);
        let pool_opt = match self.ensure_pool_for_id(&norm, desc.pool_id) {
            Ok(p) => p,
            Err(e) => {
                if self.inner.lock().unwrap_or_else(|e| e.into_inner()).aborted.contains(request_id) {
                    return Ok(RegisterOutcome::CancelledLateArrival { cancelled: false });
                }
                return Err(e);
            }
        };
        let late_pool = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.aborted.contains(request_id) {
                Some(pool_opt)
            } else {
                if pool_opt.is_none() {
                    return Err(ConnectorError::InvalidDescriptor("descriptor pool_id mismatch"));
                }
                let entries = inner.leases.entry(request_id.to_string()).or_default();
                if let Some(ex) = entries.iter_mut().find(|l| l.pool_id == desc.pool_id && l.slot == desc.slot && l.generation == desc.generation) {
                    ex.reader_mask |= reader_mask;
                } else {
                    entries.push(TrackedLease { pool_name: norm, pool_id: desc.pool_id, slot: desc.slot, generation: desc.generation, reader_mask });
                }
                None
            }
        };
        if let Some(pool_opt) = late_pool {
            let cancelled = pool_opt.is_some_and(|p| p.cancel_slot(desc.slot, desc.generation, reader_mask).unwrap_or(false));
            return Ok(RegisterOutcome::CancelledLateArrival { cancelled });
        }
        Ok(RegisterOutcome::Tracked)
    }

    pub fn clear_tombstone(&self, request_id: &str) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.aborted.remove(request_id) {
            inner.aborted_order.retain(|id| id != request_id);
            return true;
        }
        false
    }

    pub fn complete_request(&self, request_id: &str) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).leases.remove(request_id).map_or(0, |v| v.len())
    }

    pub fn abort_request(&self, request_id: &str) -> AbortReport {
        if request_id.is_empty() {
            return AbortReport::default();
        }
        let work: Vec<(Option<Arc<ShmPool>>, TrackedLease)> = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.record_tombstone(request_id);
            inner.leases.remove(request_id).unwrap_or_default().into_iter().map(|lease| {
                let pool = inner.pools.get(&lease.pool_name).filter(|p| p.pool_id() == lease.pool_id).cloned();
                (pool, lease)
            }).collect()
        };
        let mut report = AbortReport { tracked_leases: work.len(), ..AbortReport::default() };
        for (pool_opt, lease) in work {
            match pool_opt {
                Some(pool) => match pool.cancel_slot(lease.slot, lease.generation, lease.reader_mask) {
                    Ok(true) => report.cancelled_slots += 1,
                    Ok(false) => report.already_claimed_or_stale += 1,
                    Err(_) => report.errors += 1,
                },
                None => report.already_claimed_or_stale += 1,
            }
        }
        report
    }

    pub fn stats(&self) -> TrackerStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        TrackerStats {
            active_requests: inner.leases.len(),
            active_leases: inner.leases.values().map(Vec::len).sum(),
            tombstones: inner.aborted.len(),
            attached_pools: inner.pools.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::omni_connectors::shm::ShmPoolConfig;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CNT: AtomicUsize = AtomicUsize::new(0);
    fn uname(tag: &str) -> String {
        format!("/omni_lt_{}_{}_{}", tag, std::process::id(), CNT.fetch_add(1, Ordering::Relaxed))
    }

    fn mk_pool(tag: &str, num_slots: usize) -> (String, ShmPool, ShmPool) {
        let name = uname(tag);
        let cfg = ShmPoolConfig {
            shm_name: name.clone(),
            num_slots,
            slot_payload_bytes: 256,
            slot_meta_bytes: 512,
            prefault: true,
            ipc_enabled: false,
        };
        let w = ShmPool::create(&cfg).unwrap();
        let r = ShmPool::attach(&name, true).unwrap();
        (name, w, r)
    }

    #[test]
    fn register_abort_reclaim_and_claimed_slot_protection() {
        let (name, w, r) = mk_pool("abort", 2);
        let tracker = RequestLeaseTracker::new(16);
        assert!(tracker.attach_pool(&name).unwrap() && !tracker.attach_pool(&name).unwrap());
        let (d0, d1) = (
            w.put_slices(b"r0", b"", &[b"p0"], 0, 0, 0b01).unwrap(),
            w.put_slices(b"r1", b"", &[b"p1"], 0, 0, 0b01).unwrap(),
        );
        assert!(matches!(w.put_slices(b"r2", b"", &[b"p2"], 0, 0, 0b01), Err(ConnectorError::PoolFull)));
        for (req, d) in [("req_0", &d0), ("req_0", &d0), ("req_1", &d1)] {
            assert_eq!(tracker.register_descriptor(req, &name, &d.encode(), 0b01).unwrap(), RegisterOutcome::Tracked);
        }
        assert_eq!(tracker.stats().active_leases, 2);

        let pin0 = r.claim_by_descriptor(&d0, 0).unwrap().unwrap();
        assert_eq!(
            tracker.abort_request("req_0"),
            AbortReport { tracked_leases: 1, cancelled_slots: 0, already_claimed_or_stale: 1, errors: 0 }
        );
        assert_eq!(pin0.payload_bytes(), b"p0");
        assert_eq!(
            tracker.abort_request("req_1"),
            AbortReport { tracked_leases: 1, cancelled_slots: 1, already_claimed_or_stale: 0, errors: 0 }
        );
        assert_eq!((w.stats().free_slots, w.stats().claimed_slots), (1, 1));
        w.put_slices(b"r2", b"", &[b"p2"], 0, 0, 0b01).unwrap();
        drop(pin0);
        tracker.close();
        assert!(std::path::Path::new(&format!("/dev/shm{name}")).exists());
    }

    #[test]
    fn late_arrival_tombstone_eviction_complete_and_epoch_rotation() {
        let (name, w, _r) = mk_pool("late", 2);
        let tracker = RequestLeaseTracker::new(2);

        tracker.abort_request("req_late");
        let d_late = w.put_slices(b"late", b"", &[b"x"], 0, 0, 0b01).unwrap();
        assert_eq!(
            tracker.register_descriptor("req_late", &name, &d_late.encode(), 0b01).unwrap(),
            RegisterOutcome::CancelledLateArrival { cancelled: true }
        );
        assert_eq!(w.stats().free_slots, 2);

        tracker.abort_request("t1");
        tracker.abort_request("t2");
        assert_eq!(tracker.stats().tombstones, 2);

        let d_ok = w.put_slices(b"ok", b"", &[b"y"], 0, 0, 0b01).unwrap();
        assert_eq!(
            tracker.register_descriptor("req_late", &name, &d_ok.encode(), 0b01).unwrap(),
            RegisterOutcome::Tracked
        );
        assert_eq!((tracker.complete_request("req_late"), tracker.stats().active_requests), (1, 0));

        let d_old = w.put_slices(b"old", b"", &[b"z"], 0, 0, 0b01).unwrap();
        tracker.register_descriptor("req_epoch", &name, &d_old.encode(), 0b01).unwrap();
        w.close();

        let cfg_new = ShmPoolConfig {
            shm_name: name.clone(),
            num_slots: 2,
            slot_payload_bytes: 256,
            slot_meta_bytes: 512,
            prefault: true,
            ipc_enabled: false,
        };
        let w_new = ShmPool::create(&cfg_new).unwrap();
        let d_new = w_new.put_slices(b"new", b"", &[b"w"], 0, 0, 0b01).unwrap();
        tracker.register_descriptor("req_new", &name, &d_new.encode(), 0b01).unwrap();
        let rep_old = tracker.abort_request("req_epoch");
        assert_eq!((rep_old.cancelled_slots, rep_old.already_claimed_or_stale, w_new.stats().pending_slots), (0, 1, 1));

        assert!(matches!(
            tracker.register_descriptor("req_mismatch", &name, &d_old.encode(), 0b01),
            Err(ConnectorError::InvalidDescriptor(_))
        ));
        assert_eq!(tracker.stats().active_leases, 1);

        tracker.abort_request("req_reuse");
        assert!(tracker.clear_tombstone("req_reuse") && !tracker.clear_tombstone("req_reuse"));
        let d_reuse = w_new.put_slices(b"reuse", b"", &[b"r"], 0, 0, 0b01).unwrap();
        assert_eq!(
            tracker.register_descriptor("req_reuse", &name, &d_reuse.encode(), 0b01).unwrap(),
            RegisterOutcome::Tracked
        );
    }
}
