// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Linux single-writer, multi-reader (up to 8 readers) pre-faulted POSIX SHM pool.

#[cfg(not(target_os = "linux"))]
compile_error!("rust-omni SHM pool currently supports Linux only");

use std::ffi::CString;
use std::ptr;
use std::sync::atomic::{fence, AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{ConnectorError, TransferDescriptor, TransferKind, MAX_GENERATION, MAX_READERS};

const POOL_MAGIC: [u8; 8] = *b"OMNISHM1";
const POOL_VERSION: u32 = 1;
const PAGE_SIZE: usize = 4096;
const CACHE_LINE: usize = 64;
const MAX_SLOTS: usize = 4096;
pub const MAX_KEY_BYTES: usize = 256;

#[inline]
const fn checked_align_up(v: usize, align: usize) -> Option<usize> {
    match v.checked_add(align - 1) {
        Some(x) => Some(x & !(align - 1)),
        None => None,
    }
}
#[inline]
const fn pack_state(gen: u64, pending: u8, claimed: u8) -> u64 {
    (gen << 16) | ((pending as u64) << 8) | (claimed as u64)
}
#[inline]
const fn state_gen(s: u64) -> u64 { s >> 16 }
#[inline]
const fn state_pending(s: u64) -> u8 { ((s >> 8) & 0xFF) as u8 }
#[inline]
const fn state_claimed(s: u64) -> u8 { (s & 0xFF) as u8 }

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    h
}

#[repr(C, align(64))]
struct PoolHeader {
    magic: [u8; 8],
    version: u32,
    num_slots: u32,
    slot_meta_bytes: u64,
    slot_payload_bytes: u64,
    slot_stride: u64,
    data_offset: u64,
    pool_id: [u8; 16],
    ready: AtomicU32,
    closed: AtomicU32,
    wake_seq: AtomicU32,
    _pad0: u32,
    next_gen: AtomicU64,
    total_size: u64,
    _pad1: [u8; 32],
}

#[repr(C, align(64))]
struct SlotMeta {
    state: AtomicU64,
    key_tag: AtomicU64,
    payload_len: AtomicU64,
    key_len: AtomicU32,
    meta_len: AtomicU32,
    codec: AtomicU16,
    flags: AtomicU16,
    _pad: [u8; 28],
}

const _: () = assert!(std::mem::size_of::<PoolHeader>() == 128);
const _: () = assert!(std::mem::size_of::<SlotMeta>() == 64);

#[derive(Debug, Clone)]
pub struct ShmPoolConfig {
    pub shm_name: String,
    pub num_slots: usize,
    pub slot_payload_bytes: usize,
    pub slot_meta_bytes: usize,
    pub prefault: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct PoolStats {
    pub num_slots: usize,
    pub free_slots: usize,
    pub pending_slots: usize,
    pub claimed_slots: usize,
    pub slot_payload_bytes: usize,
    pub slot_meta_bytes: usize,
    pub total_bytes: usize,
}

struct MmapRegion {
    ptr: *mut u8,
    len: usize,
    shm_name: CString,
    unlink_on_drop: bool,
    unlinked: AtomicBool,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    #[inline]
    fn header(&self) -> &PoolHeader {
        unsafe { &*(self.ptr as *const PoolHeader) }
    }
    #[inline]
    fn slot_meta(&self, idx: usize) -> &SlotMeta {
        let off = std::mem::size_of::<PoolHeader>() + idx * std::mem::size_of::<SlotMeta>();
        unsafe { &*(self.ptr.add(off) as *const SlotMeta) }
    }
    #[inline]
    fn slot_data_ptr(&self, idx: usize) -> *mut u8 {
        let h = self.header();
        unsafe { self.ptr.add(h.data_offset as usize + idx * h.slot_stride as usize) }
    }
    fn unlink_once(&self) {
        if self.unlink_on_drop && !self.unlinked.swap(true, Ordering::AcqRel) {
            unsafe { libc::shm_unlink(self.shm_name.as_ptr()); }
        }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len); }
        self.unlink_once();
    }
}

pub struct SlotPin {
    region: Arc<MmapRegion>,
    slot_idx: usize,
    generation: u64,
    reader_id: u8,
    key_len: usize,
    meta_len: usize,
    payload_offset: usize,
    payload_len: usize,
    codec: u16,
    flags: u16,
}

unsafe impl Send for SlotPin {}
unsafe impl Sync for SlotPin {}

impl SlotPin {
    #[inline] pub fn slot_idx(&self) -> usize { self.slot_idx }
    #[inline] pub fn generation(&self) -> u64 { self.generation }
    #[inline] pub fn codec(&self) -> u16 { self.codec }
    #[inline] pub fn flags(&self) -> u16 { self.flags }
    #[inline] pub fn payload_len(&self) -> usize { self.payload_len }
    #[inline]
    pub fn payload_ptr(&self) -> *const u8 {
        unsafe { self.region.slot_data_ptr(self.slot_idx).add(self.payload_offset) }
    }
    #[inline]
    pub fn payload_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.payload_ptr(), self.payload_len) }
    }
    #[inline]
    pub fn metadata_bytes(&self) -> &[u8] {
        unsafe {
            let p = self.region.slot_data_ptr(self.slot_idx).add(MAX_KEY_BYTES);
            std::slice::from_raw_parts(p, self.meta_len)
        }
    }
}

impl Drop for SlotPin {
    fn drop(&mut self) {
        let bit = 1u8 << self.reader_id;
        let sm = self.region.slot_meta(self.slot_idx);
        let mut cur = sm.state.load(Ordering::Acquire);
        while state_gen(cur) == self.generation && (state_claimed(cur) & bit) != 0 {
            let next = pack_state(self.generation, state_pending(cur), state_claimed(cur) & !bit);
            match sm.state.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(a) => cur = a,
            }
        }
    }
}

pub struct ShmPool {
    region: Arc<MmapRegion>,
    is_writer: bool,
    cursor: AtomicU32,
    writer_lock: Mutex<()>,
    local_closed: AtomicBool,
}

fn compute_layout(num_slots: usize, meta: usize, payload: usize) -> Result<(usize, usize, usize, usize, usize), ConnectorError> {
    if num_slots == 0 || num_slots > MAX_SLOTS {
        return Err(ConnectorError::InvalidArgument("num_slots must be in 1..=4096"));
    }
    if meta < MAX_KEY_BYTES {
        return Err(ConnectorError::InvalidArgument("slot_meta_bytes must be >= 256"));
    }
    let meta_al = checked_align_up(meta, CACHE_LINE).ok_or(ConnectorError::InvalidArgument("meta overflow"))?;
    let pay_al = checked_align_up(payload, CACHE_LINE).ok_or(ConnectorError::InvalidArgument("payload overflow"))?;
    let stride = meta_al.checked_add(pay_al).ok_or(ConnectorError::InvalidArgument("stride overflow"))?;
    let slots_b = num_slots.checked_mul(std::mem::size_of::<SlotMeta>()).ok_or(ConnectorError::InvalidArgument("slots overflow"))?;
    let hdr_and_slots = std::mem::size_of::<PoolHeader>().checked_add(slots_b).ok_or(ConnectorError::InvalidArgument("header overflow"))?;
    let data_off = checked_align_up(hdr_and_slots, CACHE_LINE).ok_or(ConnectorError::InvalidArgument("data_offset overflow"))?;
    let total = num_slots.checked_mul(stride).and_then(|b| data_off.checked_add(b)).ok_or(ConnectorError::InvalidArgument("size overflow"))?;
    Ok((meta_al, pay_al, stride, data_off, total))
}

impl ShmPool {
    pub fn create(cfg: &ShmPoolConfig) -> Result<Self, ConnectorError> {
        let (meta_al, pay_al, stride, data_off, total) = compute_layout(cfg.num_slots, cfg.slot_meta_bytes, cfg.slot_payload_bytes)?;
        let shm_name = sanitize_shm_name(&cfg.shm_name)?;
        let pool_id = random_pool_id()?;
        let fd = unsafe {
            libc::shm_open(shm_name.as_ptr(), libc::O_CREAT | libc::O_EXCL | libc::O_RDWR, 0o600)
        };
        if fd < 0 { return Err(ConnectorError::Io(last_errno())); }
        let frc = fallocate_retry(fd, total);
        if frc != 0 {
            unsafe { libc::close(fd); libc::shm_unlink(shm_name.as_ptr()); }
            return Err(ConnectorError::Io(frc));
        }
        let region = map_region(fd, total, shm_name, true)?;
        unsafe {
            if cfg.prefault {
                for off in (PAGE_SIZE..total).step_by(PAGE_SIZE) {
                    ptr::write_volatile(region.ptr.add(off), 0u8);
                }
            }
            let h = region.ptr as *mut PoolHeader;
            ptr::addr_of_mut!((*h).magic).write(POOL_MAGIC);
            ptr::addr_of_mut!((*h).version).write(POOL_VERSION);
            ptr::addr_of_mut!((*h).num_slots).write(cfg.num_slots as u32);
            ptr::addr_of_mut!((*h).slot_meta_bytes).write(meta_al as u64);
            ptr::addr_of_mut!((*h).slot_payload_bytes).write(pay_al as u64);
            ptr::addr_of_mut!((*h).slot_stride).write(stride as u64);
            ptr::addr_of_mut!((*h).data_offset).write(data_off as u64);
            ptr::addr_of_mut!((*h).pool_id).write(pool_id);
            ptr::addr_of_mut!((*h).total_size).write(total as u64);
            (*h).closed.store(0, Ordering::Relaxed);
            (*h).wake_seq.store(0, Ordering::Relaxed);
            (*h).next_gen.store(1, Ordering::Relaxed);
            (*h).ready.store(1, Ordering::Release);
        }
        Ok(Self { region, is_writer: true, cursor: AtomicU32::new(0), writer_lock: Mutex::new(()), local_closed: AtomicBool::new(false) })
    }

    pub fn attach(shm_name: &str, prefault: bool) -> Result<Self, ConnectorError> {
        let cname = sanitize_shm_name(shm_name)?;
        let fd = unsafe { libc::shm_open(cname.as_ptr(), libc::O_RDWR, 0) };
        if fd < 0 { return Err(ConnectorError::Io(last_errno())); }
        let deadline = Instant::now() + Duration::from_secs(5);
        let min_hdr = std::mem::size_of::<PoolHeader>() as libc::off_t;
        let total = loop {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(fd, &mut st) } != 0 {
                let err = last_errno();
                unsafe { libc::close(fd) };
                return Err(ConnectorError::Io(err));
            }
            if st.st_size >= min_hdr { break st.st_size as usize; }
            if Instant::now() >= deadline {
                unsafe { libc::close(fd) };
                return Err(ConnectorError::InvalidDescriptor("SHM segment smaller than header"));
            }
            std::thread::sleep(Duration::from_micros(100));
        };
        let region = map_region(fd, total, cname, false)?;
        while region.header().ready.load(Ordering::Acquire) == 0 {
            if Instant::now() >= deadline {
                return Err(ConnectorError::InvalidDescriptor("SHM header not ready"));
            }
            std::thread::sleep(Duration::from_micros(100));
        }
        let h = region.header();
        if h.magic != POOL_MAGIC || h.version != POOL_VERSION || h.total_size as usize != total {
            return Err(ConnectorError::InvalidDescriptor("SHM header mismatch"));
        }
        let (ns, sm, sp) = (h.num_slots as usize, h.slot_meta_bytes as usize, h.slot_payload_bytes as usize);
        let (exp_meta, exp_pay, exp_stride, exp_off, exp_total) = compute_layout(ns, sm, sp)
            .map_err(|_| ConnectorError::InvalidDescriptor("invalid SHM header geometry"))?;
        if sm != exp_meta || sp != exp_pay || h.slot_stride as usize != exp_stride || h.data_offset as usize != exp_off || total != exp_total {
            return Err(ConnectorError::InvalidDescriptor("SHM header bounds check failed"));
        }
        if prefault {
            for off in (0..total).step_by(PAGE_SIZE) {
                unsafe { let _ = ptr::read_volatile(region.ptr.add(off)); }
            }
        }
        Ok(Self { region, is_writer: false, cursor: AtomicU32::new(0), writer_lock: Mutex::new(()), local_closed: AtomicBool::new(false) })
    }

    pub fn pool_id(&self) -> [u8; 16] { self.region.header().pool_id }
    pub fn num_slots(&self) -> usize { self.region.header().num_slots as usize }
    pub fn is_closed(&self) -> bool {
        self.local_closed.load(Ordering::Acquire) || self.region.header().closed.load(Ordering::Acquire) != 0
    }
    pub fn close(&self) {
        self.local_closed.store(true, Ordering::Release);
        let h = self.region.header();
        if self.is_writer {
            h.closed.store(1, Ordering::Release);
            h.wake_seq.fetch_add(1, Ordering::Release);
            futex_wake_all(&h.wake_seq);
            self.region.unlink_once();
        } else {
            futex_wake_all(&h.wake_seq);
        }
    }
    pub fn wakeup_generation(&self) -> u32 { self.region.header().wake_seq.load(Ordering::Acquire) }

    pub fn wait_for_change(&self, expected: u32, timeout: Duration) -> bool {
        let h = self.region.header();
        let Some(deadline) = Instant::now().checked_add(timeout) else { return false; };
        loop {
            if h.wake_seq.load(Ordering::Acquire) != expected { return true; }
            if self.is_closed() { return false; }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else { return false; };
            if rem.is_zero() { return false; }
            futex_wait(&h.wake_seq, expected, rem);
        }
    }

    pub fn put_slices(
        &self, key: &[u8], metadata: &[u8], payload_slices: &[&[u8]], codec: u16, flags: u16, reader_mask: u8,
    ) -> Result<TransferDescriptor, ConnectorError> {
        if !self.is_writer { return Err(ConnectorError::InvalidArgument("put on reader pool")); }
        let _guard = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_closed() { return Err(ConnectorError::PoolClosed); }
        if key.is_empty() || key.len() > MAX_KEY_BYTES {
            return Err(ConnectorError::InvalidArgument("key length must be in 1..=256"));
        }
        if reader_mask == 0 { return Err(ConnectorError::InvalidArgument("reader_mask must be non-zero")); }
        let h = self.region.header();
        let (meta_cap, pay_cap) = (h.slot_meta_bytes as usize, h.slot_payload_bytes as usize);
        let meta_total = MAX_KEY_BYTES
            .checked_add(metadata.len())
            .ok_or(ConnectorError::InvalidArgument("meta overflow"))?;
        if meta_total > meta_cap {
            return Err(ConnectorError::MetadataTooLarge { size: meta_total, capacity: meta_cap });
        }
        let mut pay_total = 0usize;
        for s in payload_slices {
            pay_total = pay_total.checked_add(s.len()).ok_or(ConnectorError::InvalidArgument("payload overflow"))?;
        }
        if pay_total > pay_cap {
            return Err(ConnectorError::PayloadTooLarge { size: pay_total, capacity: pay_cap });
        }

        let n = h.num_slots as usize;
        let start = self.cursor.load(Ordering::Relaxed) as usize % n;
        let slot_idx = (0..n)
            .map(|o| (start + o) % n)
            .find(|&i| {
                let st = self.region.slot_meta(i).state.load(Ordering::Acquire);
                state_pending(st) == 0 && state_claimed(st) == 0
            })
            .ok_or(ConnectorError::PoolFull)?;

        let gen = h.next_gen.fetch_add(1, Ordering::Relaxed);
        if gen == 0 || gen > MAX_GENERATION { return Err(ConnectorError::GenerationExhausted); }

        let sm = self.region.slot_meta(slot_idx);
        sm.state.store(pack_state(gen, 0, 0), Ordering::Release);
        fence(Ordering::Release);

        let base = self.region.slot_data_ptr(slot_idx);
        unsafe {
            let key_atoms = std::slice::from_raw_parts(base as *const AtomicU8, key.len());
            for (dst, &src) in key_atoms.iter().zip(key.iter()) {
                dst.store(src, Ordering::Relaxed);
            }
            if !metadata.is_empty() {
                ptr::copy_nonoverlapping(metadata.as_ptr(), base.add(MAX_KEY_BYTES), metadata.len());
            }
            let mut dst = base.add(meta_cap);
            for s in payload_slices {
                if !s.is_empty() {
                    ptr::copy_nonoverlapping(s.as_ptr(), dst, s.len());
                    dst = dst.add(s.len());
                }
            }
        }
        sm.key_tag.store(fnv1a_64(key), Ordering::Relaxed);
        sm.key_len.store(key.len() as u32, Ordering::Relaxed);
        sm.meta_len.store(metadata.len() as u32, Ordering::Relaxed);
        sm.payload_len.store(pay_total as u64, Ordering::Relaxed);
        sm.codec.store(codec, Ordering::Relaxed);
        sm.flags.store(flags, Ordering::Relaxed);
        sm.state.store(pack_state(gen, reader_mask, 0), Ordering::Release);

        self.cursor.store(((slot_idx + 1) % n) as u32, Ordering::Relaxed);
        h.wake_seq.fetch_add(1, Ordering::Release);
        futex_wake_all(&h.wake_seq);

        Ok(TransferDescriptor {
            kind: TransferKind::Shm, flags, pool_id: h.pool_id, generation: gen,
            slot: slot_idx as u32, reader: reader_mask.trailing_zeros() as u16, codec,
            payload_offset: meta_cap as u64, payload_bytes: pay_total as u64,
            metadata_bytes: metadata.len() as u32, extension_bytes: 0,
        })
    }

    fn build_pin(&self, slot_idx: usize, generation: u64, reader_id: u8) -> SlotPin {
        let h = self.region.header();
        let sm = self.region.slot_meta(slot_idx);
        SlotPin {
            region: Arc::clone(&self.region), slot_idx, generation, reader_id,
            key_len: sm.key_len.load(Ordering::Relaxed) as usize,
            meta_len: sm.meta_len.load(Ordering::Relaxed) as usize,
            payload_offset: h.slot_meta_bytes as usize,
            payload_len: sm.payload_len.load(Ordering::Relaxed) as usize,
            codec: sm.codec.load(Ordering::Relaxed),
            flags: sm.flags.load(Ordering::Relaxed),
        }
    }

    pub fn claim_by_descriptor(&self, desc: &TransferDescriptor, reader_id: u8) -> Result<Option<Arc<SlotPin>>, ConnectorError> {
        if self.local_closed.load(Ordering::Acquire) { return Err(ConnectorError::PoolClosed); }
        if desc.kind != TransferKind::Shm { return Err(ConnectorError::InvalidDescriptor("kind is not SHM")); }
        if reader_id as usize >= MAX_READERS { return Err(ConnectorError::InvalidArgument("reader_id must be in 0..8")); }
        let h = self.region.header();
        let slot_idx = desc.slot as usize;
        if desc.pool_id != h.pool_id || slot_idx >= h.num_slots as usize
            || desc.payload_offset != h.slot_meta_bytes
            || desc.payload_bytes > h.slot_payload_bytes
            || (desc.metadata_bytes as u64) > h.slot_meta_bytes
        {
            return Err(ConnectorError::InvalidDescriptor("descriptor does not match pool bounds"));
        }
        let bit = 1u8 << reader_id;
        let sm = self.region.slot_meta(slot_idx);
        let mut cur = sm.state.load(Ordering::Acquire);
        loop {
            if state_gen(cur) != desc.generation || (state_pending(cur) & bit) == 0 { return Ok(None); }
            let next = pack_state(desc.generation, state_pending(cur) & !bit, state_claimed(cur) | bit);
            match sm.state.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    let pin = self.build_pin(slot_idx, desc.generation, reader_id);
                    if MAX_KEY_BYTES + pin.meta_len > h.slot_meta_bytes as usize
                        || pin.key_len > MAX_KEY_BYTES
                        || pin.payload_len != desc.payload_bytes as usize
                        || pin.meta_len != desc.metadata_bytes as usize
                    {
                        drop(pin);
                        return Err(ConnectorError::InvalidDescriptor("slot metadata mismatch"));
                    }
                    return Ok(Some(Arc::new(pin)));
                }
                Err(a) => cur = a,
            }
        }
    }

    fn read_stable_key(&self, idx: usize, expected_gen: u64, key_buf: &mut [u8; MAX_KEY_BYTES]) -> Option<(u64, usize)> {
        let sm = self.region.slot_meta(idx);
        let klen = sm.key_len.load(Ordering::Relaxed) as usize;
        if klen == 0 || klen > MAX_KEY_BYTES { return None; }
        let atoms = unsafe { std::slice::from_raw_parts(self.region.slot_data_ptr(idx) as *const AtomicU8, klen) };
        for (dst, src) in key_buf[..klen].iter_mut().zip(atoms.iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        fence(Ordering::Acquire);
        let s2 = sm.state.load(Ordering::Acquire);
        (state_gen(s2) == expected_gen).then_some((s2, klen))
    }

    pub fn claim_by_key(&self, key: &[u8], reader_id: u8) -> Result<Option<(Arc<SlotPin>, TransferDescriptor)>, ConnectorError> {
        if self.local_closed.load(Ordering::Acquire) { return Err(ConnectorError::PoolClosed); }
        if key.is_empty() || key.len() > MAX_KEY_BYTES { return Err(ConnectorError::InvalidArgument("invalid key length")); }
        if reader_id as usize >= MAX_READERS { return Err(ConnectorError::InvalidArgument("reader_id must be in 0..8")); }
        let (bit, tag, h) = (1u8 << reader_id, fnv1a_64(key), self.region.header());
        let mut buf = [0u8; MAX_KEY_BYTES];
        for idx in 0..h.num_slots as usize {
            let sm = self.region.slot_meta(idx);
            loop {
                let s1 = sm.state.load(Ordering::Acquire);
                if (state_pending(s1) & bit) == 0 || sm.key_tag.load(Ordering::Relaxed) != tag { break; }
                let g1 = state_gen(s1);
                let Some((s2, klen)) = self.read_stable_key(idx, g1, &mut buf) else { continue };
                if (state_pending(s2) & bit) == 0 || &buf[..klen] != key { break; }
                let next = pack_state(g1, state_pending(s2) & !bit, state_claimed(s2) | bit);
                if sm.state.compare_exchange_weak(s2, next, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                    let pin = Arc::new(self.build_pin(idx, g1, reader_id));
                    let desc = TransferDescriptor {
                        kind: TransferKind::Shm, flags: pin.flags, pool_id: h.pool_id, generation: g1,
                        slot: idx as u32, reader: reader_id as u16, codec: pin.codec,
                        payload_offset: h.slot_meta_bytes, payload_bytes: pin.payload_len as u64,
                        metadata_bytes: pin.meta_len as u32, extension_bytes: 0,
                    };
                    return Ok(Some((pin, desc)));
                }
            }
        }
        Ok(None)
    }

    fn cancel_matching<F: Fn(&[u8]) -> bool>(&self, tag_filter: Option<u64>, pred: F) -> usize {
        let mut buf = [0u8; MAX_KEY_BYTES];
        let mut cleared = 0usize;
        for idx in 0..self.num_slots() {
            let sm = self.region.slot_meta(idx);
            loop {
                let s1 = sm.state.load(Ordering::Acquire);
                if state_pending(s1) == 0 { break; }
                if let Some(t) = tag_filter {
                    if sm.key_tag.load(Ordering::Relaxed) != t { break; }
                }
                let g1 = state_gen(s1);
                let Some((s2, klen)) = self.read_stable_key(idx, g1, &mut buf) else { continue };
                if state_pending(s2) == 0 || !pred(&buf[..klen]) { break; }
                let next = pack_state(g1, 0, state_claimed(s2));
                if sm.state.compare_exchange_weak(s2, next, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                    cleared += 1;
                    break;
                }
            }
        }
        cleared
    }

    pub fn cancel_key(&self, key: &[u8]) -> bool {
        !key.is_empty() && key.len() <= MAX_KEY_BYTES && self.cancel_matching(Some(fnv1a_64(key)), |k| k == key) > 0
    }

    pub fn cancel_prefix(&self, prefix: &[u8]) -> usize {
        if prefix.is_empty() || prefix.len() >= MAX_KEY_BYTES { return 0; }
        self.cancel_matching(None, |k| {
            k.len() > prefix.len() && &k[..prefix.len()] == prefix && k[prefix.len()..].iter().all(|b| b.is_ascii_digit())
        })
    }

    pub fn stats(&self) -> PoolStats {
        let h = self.region.header();
        let n = h.num_slots as usize;
        let (mut free, mut pending, mut claimed) = (0, 0, 0);
        for i in 0..n {
            let st = self.region.slot_meta(i).state.load(Ordering::Acquire);
            let (p, c) = (state_pending(st), state_claimed(st));
            if p == 0 && c == 0 { free += 1; } else {
                if p != 0 { pending += 1; }
                if c != 0 { claimed += 1; }
            }
        }
        PoolStats {
            num_slots: n, free_slots: free, pending_slots: pending, claimed_slots: claimed,
            slot_payload_bytes: h.slot_payload_bytes as usize, slot_meta_bytes: h.slot_meta_bytes as usize,
            total_bytes: h.total_size as usize,
        }
    }
}

fn map_region(fd: libc::c_int, len: usize, shm_name: CString, unlink_on_drop: bool) -> Result<Arc<MmapRegion>, ConnectorError> {
    let ptr = unsafe { libc::mmap(ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
    unsafe { libc::close(fd) };
    if ptr == libc::MAP_FAILED {
        let err = last_errno();
        if unlink_on_drop { unsafe { libc::shm_unlink(shm_name.as_ptr()) }; }
        return Err(ConnectorError::Io(err));
    }
    Ok(Arc::new(MmapRegion { ptr: ptr as *mut u8, len, shm_name, unlink_on_drop, unlinked: AtomicBool::new(false) }))
}

fn sanitize_shm_name(name: &str) -> Result<CString, ConnectorError> {
    if name.is_empty() || name.len() > 200 { return Err(ConnectorError::InvalidArgument("invalid shm_name length")); }
    let norm = if name.starts_with('/') { name.to_string() } else { format!("/{name}") };
    if norm[1..].contains('/') || norm.contains('\0') {
        return Err(ConnectorError::InvalidArgument("shm_name must not contain '/' or NUL"));
    }
    CString::new(norm).map_err(|_| ConnectorError::InvalidArgument("invalid shm_name"))
}

fn random_pool_id() -> Result<[u8; 16], ConnectorError> {
    let mut id = [0u8; 16];
    let fd = unsafe { libc::open(c"/dev/urandom".as_ptr(), libc::O_RDONLY) };
    if fd < 0 { return Err(ConnectorError::Io(last_errno())); }
    let mut got = 0usize;
    while got < id.len() {
        let n = unsafe { libc::read(fd, id.as_mut_ptr().add(got) as *mut libc::c_void, id.len() - got) };
        if n < 0 {
            let e = last_errno();
            if e == libc::EINTR { continue; }
            unsafe { libc::close(fd) };
            return Err(ConnectorError::Io(e));
        }
        if n == 0 { unsafe { libc::close(fd) }; return Err(ConnectorError::Io(libc::EIO)); }
        got += n as usize;
    }
    unsafe { libc::close(fd) };
    Ok(id)
}

fn last_errno() -> i32 { unsafe { *libc::__errno_location() } }
fn fallocate_retry(fd: libc::c_int, len: usize) -> i32 {
    loop {
        let rc = unsafe { libc::posix_fallocate(fd, 0, len as libc::off_t) };
        if rc != libc::EINTR { return rc; }
    }
}
fn futex_wake_all(atom: &AtomicU32) {
    unsafe {
        libc::syscall(libc::SYS_futex, atom as *const AtomicU32 as *const u32, libc::FUTEX_WAKE, i32::MAX, ptr::null::<libc::timespec>(), ptr::null::<u32>(), 0u32);
    }
}
fn futex_wait(atom: &AtomicU32, expected: u32, timeout: Duration) {
    let ts = libc::timespec { tv_sec: timeout.as_secs() as libc::time_t, tv_nsec: timeout.subsec_nanos() as libc::c_long };
    unsafe {
        libc::syscall(libc::SYS_futex, atom as *const AtomicU32 as *const u32, libc::FUTEX_WAIT, expected, &ts as *const libc::timespec, ptr::null::<u32>(), 0u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static CNT: AtomicUsize = AtomicUsize::new(0);
    fn uname(tag: &str) -> String { format!("/omni_ut_{}_{}_{}", tag, std::process::id(), CNT.fetch_add(1, Ordering::Relaxed)) }

    #[test]
    fn fanout_cancel_and_reader_close_isolation() {
        let name = uname("fanout");
        let w = ShmPool::create(&ShmPoolConfig { shm_name: name.clone(), num_slots: 2, slot_payload_bytes: 4096, slot_meta_bytes: 512, prefault: true }).unwrap();
        let r = ShmPool::attach(&name, true).unwrap();
        let payload = vec![0x5Au8; 1024];
        let desc = w.put_slices(b"req_0", b"meta", &[&payload], 0, 0, 0b11).unwrap();
        let p0 = r.claim_by_descriptor(&desc, 0).unwrap().unwrap();
        assert!(r.claim_by_descriptor(&desc, 0).unwrap().is_none());
        assert_eq!(p0.payload_bytes(), payload.as_slice());
        assert!(w.cancel_key(b"req_0"));
        assert!(r.claim_by_descriptor(&desc, 1).unwrap().is_none());
        r.close();
        assert!(!w.is_closed());
        assert_eq!(w.stats().free_slots, 1);
        drop(p0);
        assert_eq!(w.stats().free_slots, 2);
        w.put_slices(b"req_1", b"", &[b"ok"], 0, 0, 1).unwrap();
        w.close();
        assert!(!std::path::Path::new(&format!("/dev/shm{name}")).exists());
    }

    #[test]
    fn key_lookup_bounds_overflow_and_corrupted_attach() {
        assert!(compute_layout(1, usize::MAX, 64).is_err());
        let name = uname("bounds");
        let w = ShmPool::create(&ShmPoolConfig { shm_name: name.clone(), num_slots: 1, slot_payload_bytes: 256, slot_meta_bytes: 512, prefault: true }).unwrap();
        assert!(matches!(
            ShmPool::create(&ShmPoolConfig { shm_name: name.clone(), num_slots: 1, slot_payload_bytes: 256, slot_meta_bytes: 512, prefault: false }),
            Err(ConnectorError::Io(libc::EEXIST))
        ));
        let r = ShmPool::attach(&name, true).unwrap();
        assert!(matches!(w.put_slices(b"big", b"", &[&[0u8; 512]], 0, 0, 1), Err(ConnectorError::PayloadTooLarge { .. })));
        w.put_slices(b"k1", b"m1", &[b"hello"], 0, 0, 1).unwrap();
        assert!(matches!(w.put_slices(b"k2", b"", &[b"x"], 0, 0, 1), Err(ConnectorError::PoolFull)));
        let (pin, desc) = r.claim_by_key(b"k1", 0).unwrap().unwrap();
        assert_eq!((desc.payload_bytes, pin.payload_bytes(), pin.metadata_bytes()), (5, &b"hello"[..], &b"m1"[..]));
        drop(pin);
        w.put_slices(b"k2", b"", &[b"ok"], 0, 0, 1).unwrap();

        let bad_name = uname("corrupt");
        let bad_w = ShmPool::create(&ShmPoolConfig { shm_name: bad_name.clone(), num_slots: 1, slot_payload_bytes: 64, slot_meta_bytes: 512, prefault: false }).unwrap();
        unsafe { (*(bad_w.region.ptr as *mut PoolHeader)).num_slots = 9999; }
        assert!(matches!(ShmPool::attach(&bad_name, false), Err(ConnectorError::InvalidDescriptor(_))));
    }

    #[test]
    fn concurrent_put_scan_cancel_stress_and_close_wakeup() {
        let name = uname("stress");
        let w = Arc::new(ShmPool::create(&ShmPoolConfig { shm_name: name.clone(), num_slots: 4, slot_payload_bytes: 256, slot_meta_bytes: 512, prefault: true }).unwrap());
        let r = Arc::new(ShmPool::attach(&name, true).unwrap());
        let done = Arc::new(AtomicBool::new(false));
        let (wp, wc, rc, dp, dc, dcl) = (Arc::clone(&w), Arc::clone(&w), Arc::clone(&r), Arc::clone(&done), Arc::clone(&done), Arc::clone(&done));
        let producer = std::thread::spawn(move || {
            for i in 0..200u32 {
                for (k, p) in [(format!("k_{i}"), i.to_le_bytes()), (format!("ck_{i}"), (i + 1000).to_le_bytes()), (format!("cp_{}_{}", i / 4, i % 4), (i + 2000).to_le_bytes())] {
                    loop {
                        match wp.put_slices(k.as_bytes(), b"", &[&p], 0, 0, 1) {
                            Ok(_) => break,
                            Err(ConnectorError::PoolFull) => std::thread::yield_now(),
                            Err(e) => panic!("unexpected: {e}"),
                        }
                    }
                }
            }
            dp.store(true, Ordering::Release);
        });
        let consumer = std::thread::spawn(move || {
            let mut next_k = 0u32;
            while next_k < 200 || !dc.load(Ordering::Acquire) {
                if next_k < 200 {
                    let k = format!("k_{next_k}");
                    if let Some((pin, _)) = rc.claim_by_key(k.as_bytes(), 0).unwrap() {
                        assert_eq!(pin.payload_bytes(), &next_k.to_le_bytes());
                        next_k += 1;
                    }
                }
                let idx = next_k.min(199);
                if let Some((pin, _)) = rc.claim_by_key(format!("ck_{idx}").as_bytes(), 0).unwrap() {
                    assert_eq!(pin.payload_bytes(), &(idx + 1000).to_le_bytes());
                }
                if let Some((pin, _)) = rc.claim_by_key(format!("cp_{}_{}", idx / 4, idx % 4).as_bytes(), 0).unwrap() {
                    assert_eq!(pin.payload_bytes(), &(idx + 2000).to_le_bytes());
                }
                std::thread::yield_now();
            }
            assert_eq!(next_k, 200);
        });
        let canceller = std::thread::spawn(move || {
            let (mut cancelled_keys, mut cancelled_prefixes) = (0usize, 0usize);
            while !dcl.load(Ordering::Acquire) {
                for i in 0..200u32 {
                    if wc.cancel_key(format!("ck_{i}").as_bytes()) { cancelled_keys += 1; }
                }
                for g in 0..50u32 {
                    cancelled_prefixes += wc.cancel_prefix(format!("cp_{g}_").as_bytes());
                }
                std::thread::yield_now();
            }
            for i in 0..200u32 {
                if wc.cancel_key(format!("ck_{i}").as_bytes()) { cancelled_keys += 1; }
            }
            for g in 0..50u32 {
                cancelled_prefixes += wc.cancel_prefix(format!("cp_{g}_").as_bytes());
            }
            (cancelled_keys, cancelled_prefixes)
        });
        producer.join().unwrap();
        consumer.join().unwrap();
        let (ck, cp) = canceller.join().unwrap();
        assert!(ck > 0 && cp > 0);
        let st = w.stats();
        assert_eq!((st.free_slots, st.pending_slots, st.claimed_slots), (4, 0, 0));

        let g = r.wakeup_generation();
        w.close();
        assert!(r.wait_for_change(g, Duration::from_millis(200)));
        let g2 = r.wakeup_generation();
        assert!(!r.wait_for_change(g2, Duration::from_secs(2)));
    }
}
