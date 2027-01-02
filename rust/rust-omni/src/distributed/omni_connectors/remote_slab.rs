// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::rdma::{encode_rdma_frame, RdmaExtension, RDMA_EXT_VERSION};
use super::{ConnectorError, TransferDescriptor, TransferKind, MAX_GENERATION, MAX_READERS, WILDCARD_READER};

const SENTINEL_IF: u8 = 0xFF;
const RESERVED_P: u8 = 0xFF;
const QUARANTINED_P: u8 = 0xFE;
const COMMITTING_P: u8 = 0xFD;
static POOL_ID_SEQ: AtomicU64 = AtomicU64::new(1);

#[inline]
fn pack_state(gen: u64, inf: u8, pend: u8) -> u64 {
    (gen << 16) | ((inf as u64) << 8) | (pend as u64)
}
#[inline]
fn unpack_state(raw: u64) -> (u64, u8, u8) {
    (raw >> 16, ((raw >> 8) & 0xFF) as u8, (raw & 0xFF) as u8)
}
#[inline]
fn is_special(inf: u8, pend: u8) -> bool {
    inf == SENTINEL_IF && pend >= COMMITTING_P
}

fn generate_pool_id() -> [u8; 16] {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0u128, |d| d.as_nanos());
    let (seq, pid) = (POOL_ID_SEQ.fetch_add(1, Ordering::Relaxed), std::process::id() as u64);
    let mut id = [0u8; 16];
    id[..8].copy_from_slice(&((nanos as u64) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_le_bytes());
    id[8..].copy_from_slice(&(((nanos >> 64) as u64) ^ (pid << 32) ^ seq.rotate_left(17)).to_le_bytes());
    id
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReservedSlot { pub slot: u32, pub generation: u64, pub offset: u64, pub addr: u64 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PullGrant { pub offset: u64, pub addr: u64, pub payload_bytes: u64 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AckOutcome { Released, Remaining, StaleOrDuplicate }

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EvictReport { pub cancelled_pending: usize, pub cleared_in_flight: usize, pub quarantined_slots: usize }

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RemoteSlabStats { pub free: usize, pub reserved: usize, pub pending: usize, pub in_flight: usize, pub quarantined: usize, pub total: usize }

struct SlotEntry { state: AtomicU64, deadline_ns: AtomicU64, payload_bytes: AtomicU64 }

pub struct RemoteSlabPool {
    base_addr: u64,
    slot_bytes: u64,
    num_slots: u32,
    pool_id: [u8; 16],
    cursor: AtomicU32,
    slots: Vec<SlotEntry>,
}

impl RemoteSlabPool {
    pub fn new(base_addr: u64, slot_bytes: u64, num_slots: u32, pool_id: Option<[u8; 16]>) -> Result<Self, ConnectorError> {
        if slot_bytes == 0 || num_slots == 0 {
            return Err(ConnectorError::InvalidArgument("slot_bytes and num_slots must be > 0"));
        }
        let total = slot_bytes.checked_mul(num_slots as u64).ok_or(ConnectorError::InvalidArgument("slab size overflow"))?;
        base_addr.checked_add(total).ok_or(ConnectorError::InvalidArgument("slab address overflow"))?;
        let slots = (0..num_slots)
            .map(|_| SlotEntry { state: AtomicU64::new(0), deadline_ns: AtomicU64::new(0), payload_bytes: AtomicU64::new(0) })
            .collect();
        Ok(Self { base_addr, slot_bytes, num_slots, pool_id: pool_id.unwrap_or_else(generate_pool_id), cursor: AtomicU32::new(0), slots })
    }

    pub fn pool_id(&self) -> [u8; 16] { self.pool_id }
    pub fn base_addr(&self) -> u64 { self.base_addr }
    pub fn slot_bytes(&self) -> u64 { self.slot_bytes }
    pub fn num_slots(&self) -> u32 { self.num_slots }

    fn slot_entry(&self, slot: u32, generation: u64) -> Result<&SlotEntry, ConnectorError> {
        if slot >= self.num_slots { return Err(ConnectorError::InvalidArgument("slot out of range")); }
        if generation == 0 || generation > MAX_GENERATION { return Err(ConnectorError::InvalidArgument("generation out of range")); }
        Ok(&self.slots[slot as usize])
    }

    pub fn reserve_slot(&self) -> Result<ReservedSlot, ConnectorError> {
        let start = self.cursor.fetch_add(1, Ordering::Relaxed) % self.num_slots;
        let (mut saw_exhausted, mut saw_busy) = (false, false);
        for step in 0..self.num_slots {
            let idx = ((start as u64 + step as u64) % self.num_slots as u64) as u32;
            let entry = &self.slots[idx as usize];
            loop {
                let cur = entry.state.load(Ordering::Acquire);
                let (gen, inf, pend) = unpack_state(cur);
                if inf != 0 || pend != 0 { saw_busy = true; break; }
                if gen >= MAX_GENERATION { saw_exhausted = true; break; }
                let new_gen = gen + 1;
                if entry.state.compare_exchange_weak(cur, pack_state(new_gen, SENTINEL_IF, RESERVED_P), Ordering::AcqRel, Ordering::Acquire).is_ok() {
                    let offset = (idx as u64) * self.slot_bytes;
                    return Ok(ReservedSlot { slot: idx, generation: new_gen, offset, addr: self.base_addr + offset });
                }
            }
        }
        Err(if saw_exhausted && !saw_busy { ConnectorError::GenerationExhausted } else { ConnectorError::PoolFull })
    }

    pub fn abort_reserve(&self, slot: u32, generation: u64) -> Result<bool, ConnectorError> {
        let entry = self.slot_entry(slot, generation)?;
        Ok(entry.state.compare_exchange(pack_state(generation, SENTINEL_IF, RESERVED_P), pack_state(generation, 0, 0), Ordering::AcqRel, Ordering::Acquire).is_ok())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_slot(
        &self, slot: u32, generation: u64, payload_bytes: u64, reader_mask: u8, deadline_ns: u64,
        codec: u16, flags: u16, endpoint: &[u8], rkey: &[u8], remote_addr: u64,
    ) -> Result<Vec<u8>, ConnectorError> {
        let entry = self.slot_entry(slot, generation)?;
        if reader_mask == 0 { return Err(ConnectorError::InvalidArgument("reader_mask must be non-zero")); }
        if payload_bytes > self.slot_bytes {
            return Err(ConnectorError::PayloadTooLarge { size: payload_bytes as usize, capacity: self.slot_bytes as usize });
        }
        let offset = (slot as u64) * self.slot_bytes;
        let desc = TransferDescriptor {
            kind: TransferKind::Rdma, flags, pool_id: self.pool_id, generation, slot,
            reader: WILDCARD_READER, codec, payload_offset: offset, payload_bytes, metadata_bytes: 0, extension_bytes: 0,
        };
        let ext = RdmaExtension {
            version: RDMA_EXT_VERSION, flags: (flags & 0xFF) as u8, reserved: 0,
            remote_addr, remote_len: payload_bytes, endpoint: endpoint.to_vec(), rkey: rkey.to_vec(),
        };
        let frame = encode_rdma_frame(&desc, &ext)?;

        let (reserved, committing) = (pack_state(generation, SENTINEL_IF, RESERVED_P), pack_state(generation, SENTINEL_IF, COMMITTING_P));
        entry.state.compare_exchange(reserved, committing, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| ConnectorError::InvalidDescriptor("slot is not reserved for generation"))?;
        entry.deadline_ns.store(deadline_ns, Ordering::Release);
        entry.payload_bytes.store(payload_bytes, Ordering::Release);
        entry.state.compare_exchange(committing, pack_state(generation, 0, reader_mask), Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| ConnectorError::InvalidDescriptor("slot committing state lost"))?;
        Ok(frame)
    }

    pub fn begin_pull(&self, slot: u32, generation: u64, reader_id: u8) -> Result<PullGrant, ConnectorError> {
        if (reader_id as usize) >= MAX_READERS { return Err(ConnectorError::InvalidArgument("reader_id must be < 8")); }
        let (entry, bit) = (self.slot_entry(slot, generation)?, 1u8 << reader_id);
        loop {
            let cur = entry.state.load(Ordering::Acquire);
            let (cur_gen, inf, pend) = unpack_state(cur);
            if cur_gen != generation || is_special(inf, pend) || (pend & bit) == 0 || (inf & bit) != 0 {
                return Err(ConnectorError::InvalidDescriptor("pull lease unavailable"));
            }
            if entry.state.compare_exchange_weak(cur, pack_state(cur_gen, inf | bit, pend & !bit), Ordering::AcqRel, Ordering::Acquire).is_ok() {
                let offset = (slot as u64) * self.slot_bytes;
                return Ok(PullGrant { offset, addr: self.base_addr + offset, payload_bytes: entry.payload_bytes.load(Ordering::Acquire) });
            }
        }
    }

    pub fn ack_pull(&self, slot: u32, generation: u64, reader_id: u8) -> Result<AckOutcome, ConnectorError> {
        if (reader_id as usize) >= MAX_READERS { return Err(ConnectorError::InvalidArgument("reader_id must be < 8")); }
        let (entry, bit) = (self.slot_entry(slot, generation)?, 1u8 << reader_id);
        loop {
            let cur = entry.state.load(Ordering::Acquire);
            let (cur_gen, inf, pend) = unpack_state(cur);
            if cur_gen != generation || is_special(inf, pend) || (inf & bit) == 0 {
                return Ok(AckOutcome::StaleOrDuplicate);
            }
            let new_if = inf & !bit;
            if entry.state.compare_exchange_weak(cur, pack_state(cur_gen, new_if, pend), Ordering::AcqRel, Ordering::Acquire).is_ok() {
                return Ok(if new_if == 0 && pend == 0 { AckOutcome::Released } else { AckOutcome::Remaining });
            }
        }
    }

    pub fn quarantine_slot(&self, slot: u32, generation: u64) -> Result<bool, ConnectorError> {
        let entry = self.slot_entry(slot, generation)?;
        loop {
            let cur = entry.state.load(Ordering::Acquire);
            let (cur_gen, inf, pend) = unpack_state(cur);
            if cur_gen != generation || (inf == 0 && pend == 0) || (inf == SENTINEL_IF && (pend == QUARANTINED_P || pend == COMMITTING_P)) {
                return Ok(false);
            }
            if entry.state.compare_exchange_weak(cur, pack_state(cur_gen, SENTINEL_IF, QUARANTINED_P), Ordering::AcqRel, Ordering::Acquire).is_ok() {
                return Ok(true);
            }
        }
    }

    pub fn cancel_slot(&self, slot: u32, generation: u64, reader_mask: u8) -> Result<bool, ConnectorError> {
        let entry = self.slot_entry(slot, generation)?;
        if reader_mask == 0 { return Ok(false); }
        loop {
            let cur = entry.state.load(Ordering::Acquire);
            let (cur_gen, inf, pend) = unpack_state(cur);
            let new_pend = pend & !reader_mask;
            if cur_gen != generation || is_special(inf, pend) || new_pend == pend { return Ok(false); }
            if entry.state.compare_exchange_weak(cur, pack_state(cur_gen, inf, new_pend), Ordering::AcqRel, Ordering::Acquire).is_ok() {
                return Ok(true);
            }
        }
    }

    pub fn reap_expired_pending(&self, now_ns: u64) -> usize {
        let mut reaped = 0usize;
        for entry in &self.slots {
            loop {
                let cur = entry.state.load(Ordering::Acquire);
                let (cur_gen, inf, pend) = unpack_state(cur);
                let dl = entry.deadline_ns.load(Ordering::Acquire);
                if pend == 0 || is_special(inf, pend) || dl == 0 || now_ns < dl { break; }
                if entry.state.compare_exchange_weak(cur, pack_state(cur_gen, inf, 0), Ordering::AcqRel, Ordering::Acquire).is_ok() {
                    reaped += 1;
                    break;
                }
            }
        }
        reaped
    }

    pub fn evict_reader(&self, reader_id: u8, dma_stopped_confirmed: bool) -> Result<EvictReport, ConnectorError> {
        if (reader_id as usize) >= MAX_READERS { return Err(ConnectorError::InvalidArgument("reader_id must be < 8")); }
        let (bit, mut report) = (1u8 << reader_id, EvictReport::default());
        for entry in &self.slots {
            loop {
                let cur = entry.state.load(Ordering::Acquire);
                let (cur_gen, inf, pend) = unpack_state(cur);
                if is_special(inf, pend) { break; }
                if (pend & bit) != 0 {
                    if entry.state.compare_exchange_weak(cur, pack_state(cur_gen, inf, pend & !bit), Ordering::AcqRel, Ordering::Acquire).is_ok() {
                        report.cancelled_pending += 1;
                        break;
                    }
                    continue;
                }
                if (inf & bit) == 0 { break; }
                let next = if dma_stopped_confirmed { pack_state(cur_gen, inf & !bit, pend) } else { pack_state(cur_gen, SENTINEL_IF, QUARANTINED_P) };
                if entry.state.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                    if dma_stopped_confirmed { report.cleared_in_flight += 1; } else { report.quarantined_slots += 1; }
                    break;
                }
            }
        }
        Ok(report)
    }

    pub fn stats(&self) -> RemoteSlabStats {
        let mut st = RemoteSlabStats { total: self.slots.len(), ..RemoteSlabStats::default() };
        for entry in &self.slots {
            let (_, inf, pend) = unpack_state(entry.state.load(Ordering::Acquire));
            if inf == SENTINEL_IF && pend == QUARANTINED_P { st.quarantined += 1; }
            else if is_special(inf, pend) { st.reserved += 1; }
            else if inf != 0 { st.in_flight += 1; }
            else if pend != 0 { st.pending += 1; }
            else { st.free += 1; }
        }
        st
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{mpsc, Arc, Barrier};
    use std::thread;

    use super::*;
    use crate::distributed::omni_connectors::rdma::decode_rdma_frame;

    #[test]
    fn dma_safety_invariants_quarantine_cancel_reap_evict_aba() {
        let pool = RemoteSlabPool::new(0x1000_0000, 4096, 3, None).unwrap();
        let s0 = pool.reserve_slot().unwrap();
        let f0 = pool.commit_slot(s0.slot, s0.generation, 1024, 0b11, 100, 1, 0, b"ep", b"", 0).unwrap();
        let (d0, e0) = decode_rdma_frame(&f0).unwrap();
        assert_eq!((d0.slot, d0.generation, e0.remote_addr, e0.remote_len), (s0.slot, s0.generation, 0, 1024));

        let g0 = pool.begin_pull(s0.slot, s0.generation, 0).unwrap();
        assert_eq!((g0.offset, g0.addr, g0.payload_bytes), (s0.offset, s0.addr, 1024));
        assert!(pool.begin_pull(s0.slot, s0.generation, 0).is_err());
        assert!(pool.cancel_slot(s0.slot, s0.generation, 0xFF).unwrap() && !pool.cancel_slot(s0.slot, s0.generation, 0xFF).unwrap());
        assert_eq!((pool.stats().in_flight, pool.reap_expired_pending(1_000_000), pool.stats().in_flight), (1, 0, 1));
        assert_eq!(pool.ack_pull(s0.slot, s0.generation, 0).unwrap(), AckOutcome::Released);
        assert_eq!(pool.ack_pull(s0.slot, s0.generation, 0).unwrap(), AckOutcome::StaleOrDuplicate);
        assert!(!pool.quarantine_slot(s0.slot, s0.generation).unwrap() && pool.stats().free == 3);

        let s1 = pool.reserve_slot().unwrap();
        pool.commit_slot(s1.slot, s1.generation, 512, 0b01, 50, 1, 0, b"ep", b"", 0).unwrap();
        assert_eq!((pool.reap_expired_pending(49), pool.reap_expired_pending(50), pool.stats().free), (0, 1, 3));

        let s2 = pool.reserve_slot().unwrap();
        pool.commit_slot(s2.slot, s2.generation, 512, 0b11, 0, 1, 0, b"ep", b"", 0).unwrap();
        pool.begin_pull(s2.slot, s2.generation, 1).unwrap();
        assert_eq!(pool.evict_reader(1, false).unwrap(), EvictReport { cancelled_pending: 0, cleared_in_flight: 0, quarantined_slots: 1 });
        assert!(pool.stats().quarantined == 1 && pool.begin_pull(s2.slot, s2.generation, 0).is_err() && !pool.quarantine_slot(s2.slot, s2.generation).unwrap());

        let (ra, rb) = (pool.reserve_slot().unwrap(), pool.reserve_slot().unwrap());
        assert!(ra.slot != s2.slot && rb.slot != s2.slot && matches!(pool.reserve_slot(), Err(ConnectorError::PoolFull)));
        assert!(pool.abort_reserve(ra.slot, ra.generation).unwrap() && pool.abort_reserve(rb.slot, rb.generation).unwrap());

        let s3 = pool.reserve_slot().unwrap();
        pool.commit_slot(s3.slot, s3.generation, 128, 0b10, 0, 1, 0, b"ep", b"", 0).unwrap();
        pool.begin_pull(s3.slot, s3.generation, 1).unwrap();
        assert_eq!(pool.evict_reader(1, true).unwrap(), EvictReport { cancelled_pending: 0, cleared_in_flight: 1, quarantined_slots: 0 });
        assert_eq!(pool.ack_pull(s3.slot, s3.generation, 1).unwrap(), AckOutcome::StaleOrDuplicate);
        assert_eq!((pool.stats().free, pool.stats().quarantined), (2, 1));
    }

    #[test]
    fn concurrent_commit_vs_abort_and_quarantine_vs_reserve() {
        let pool = Arc::new(RemoteSlabPool::new(0x3000_0000, 4096, 1, None).unwrap());
        for _ in 0..200 {
            let (r, bar) = (pool.reserve_slot().unwrap(), Arc::new(Barrier::new(2)));
            let (p1, b1) = (Arc::clone(&pool), Arc::clone(&bar));
            let t = thread::spawn(move || { b1.wait(); p1.abort_reserve(r.slot, r.generation).unwrap() });
            bar.wait();
            let committed = pool.commit_slot(r.slot, r.generation, 64, 0b01, 0, 1, 0, b"ep", b"", 0).is_ok();
            let aborted = t.join().unwrap();
            assert_ne!(committed, aborted);
            if committed { assert!(pool.cancel_slot(r.slot, r.generation, 0b01).unwrap()); }
            assert_eq!(pool.stats().free, 1);
        }
        let qpool = Arc::new(RemoteSlabPool::new(0x4000_0000, 4096, 1, None).unwrap());
        let (r, bar) = (qpool.reserve_slot().unwrap(), Arc::new(Barrier::new(2)));
        let (p1, b1) = (Arc::clone(&qpool), Arc::clone(&bar));
        let t = thread::spawn(move || { b1.wait(); p1.quarantine_slot(r.slot, r.generation).unwrap() });
        bar.wait();
        let (aborted, quarantined) = (qpool.abort_reserve(r.slot, r.generation).unwrap(), t.join().unwrap());
        assert_ne!(aborted, quarantined);
        if quarantined {
            assert!(matches!(qpool.reserve_slot(), Err(ConnectorError::PoolFull)) && qpool.stats().quarantined == 1);
        } else {
            assert_eq!(qpool.stats().free, 1);
        }
    }

    #[test]
    fn concurrent_1w_4r_stress_zero_leaks() {
        let num_slots = 8u32;
        let pool = Arc::new(RemoteSlabPool::new(0x2000_0000, 4096, num_slots, None).unwrap());
        let (mut txs, mut handles) = (Vec::new(), Vec::new());
        for rid in 0u8..4 {
            let (tx, rx) = mpsc::channel::<(u32, u64)>();
            txs.push(tx);
            let p = Arc::clone(&pool);
            handles.push(thread::spawn(move || {
                while let Ok((slot, gen)) = rx.recv() {
                    if p.begin_pull(slot, gen, rid).is_ok() {
                        thread::yield_now();
                        assert_ne!(p.ack_pull(slot, gen, rid).unwrap(), AckOutcome::StaleOrDuplicate);
                    }
                }
            }));
        }
        for step in 0..400u64 {
            let res = loop {
                match pool.reserve_slot() {
                    Ok(r) => break r,
                    Err(ConnectorError::PoolFull) => { let _ = pool.reap_expired_pending(step * 10); thread::yield_now(); }
                    Err(e) => panic!("unexpected reserve error: {e}"),
                }
            };
            let dl = if step % 7 == 0 { step * 10 + 1 } else { 0 };
            pool.commit_slot(res.slot, res.generation, 256, 0b1111, dl, 1, 0, b"ep", b"", 0).unwrap();
            if step % 5 == 0 { let _ = pool.cancel_slot(res.slot, res.generation, 0b1100); }
            for tx in &txs { tx.send((res.slot, res.generation)).unwrap(); }
            if step % 7 == 0 { let _ = pool.reap_expired_pending(step * 10 + 5); }
        }
        drop(txs);
        for h in handles { h.join().unwrap(); }
        let _ = pool.reap_expired_pending(u64::MAX);
        let st = pool.stats();
        assert_eq!((st.free, st.reserved, st.pending, st.in_flight, st.quarantined), (num_slots as usize, 0, 0, 0, 0));
    }
}
