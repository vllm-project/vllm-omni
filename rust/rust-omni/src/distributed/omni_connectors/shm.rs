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

use super::{
    ConnectorError, TransferDescriptor, TransferKind, MAX_GENERATION, MAX_READERS, WILDCARD_READER,
};

const POOL_MAGIC: [u8; 8] = *b"OMNISHM1";
const POOL_VERSION: u32 = 2;
const PAGE_SIZE: usize = 4096;
const CACHE_LINE: usize = 64;
const MAX_SLOTS: usize = 4096;
pub const MAX_KEY_BYTES: usize = 256;
pub const IPC_HANDLE_BYTES: usize = 64;
pub const IPC_UUID_BYTES: usize = 16;
pub const IPC_READER_EMPTY: u32 = 0;
pub const IPC_READER_READY: u32 = 1;
const IPC_READER_PUBLISHING: u32 = 2;
pub const IPC_READER_UNAVAILABLE: u32 = 3;
pub const IPC_READER_CLOSED: u32 = 4;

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
    ipc_offset: u64,
    ipc_bytes: u64,
    ipc_writer_ready: AtomicU32,
    ipc_poisoned: AtomicU32,
    ipc_stopping: AtomicU32,
    _pad1: [u8; 4],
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
    done_mask: AtomicU8,
    kind: AtomicU8,
    reserved: AtomicU8,
    _pad: [u8; 25],
}

#[repr(C, align(64))]
struct IpcWriterHeader { writer_pid: u32, device_index: u32, slab_bytes: u64, slab_slot_bytes: u64, writer_uuid: [u8; IPC_UUID_BYTES], mem_handle: [u8; IPC_HANDLE_BYTES], _pad: [u8; 24] }
#[repr(C, align(64))]
struct IpcReaderEntry { ready: AtomicU32, reader_pid: AtomicU32, device_index: AtomicU32, _pad0: u32, reader_uuid: [u8; IPC_UUID_BYTES], _pad1: [u8; 32] }

const _: () = assert!(std::mem::size_of::<PoolHeader>() == 128);
const _: () = assert!(std::mem::size_of::<SlotMeta>() == 64);
const _: () = assert!(std::mem::size_of::<IpcWriterHeader>() == 128);
const _: () = assert!(std::mem::size_of::<IpcReaderEntry>() == 64);

#[derive(Debug, Clone)]
pub struct ShmPoolConfig {
    pub shm_name: String,
    pub num_slots: usize,
    pub slot_payload_bytes: usize,
    pub slot_meta_bytes: usize,
    pub prefault: bool,
    pub ipc_enabled: bool,
}

#[derive(Debug, Clone)]
pub struct IpcWriterInfo { pub writer_pid: u32, pub device_index: u32, pub writer_uuid: [u8; IPC_UUID_BYTES], pub slab_bytes: u64, pub slab_slot_bytes: u64, pub mem_handle: [u8; IPC_HANDLE_BYTES], pub ready_event_handles: Vec<u8> }
#[derive(Debug, Clone)]
pub struct IpcReaderInfo { pub state: u32, pub reader_pid: u32, pub device_index: u32, pub reader_uuid: [u8; IPC_UUID_BYTES], pub done_event_handles: Vec<u8> }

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
    fn ipc_writer_hdr_ptr(&self) -> *mut IpcWriterHeader { unsafe { self.ptr.add(self.header().ipc_offset as usize) as *mut IpcWriterHeader } }
    fn ipc_ready_events_ptr(&self) -> *mut u8 { unsafe { self.ptr.add(self.header().ipc_offset as usize + std::mem::size_of::<IpcWriterHeader>()) } }
    fn ipc_reader_entry_ptr(&self, reader_id: usize) -> *mut IpcReaderEntry {
        let h = self.header();
        unsafe { self.ptr.add(h.ipc_offset as usize + std::mem::size_of::<IpcWriterHeader>() + (h.num_slots as usize) * IPC_HANDLE_BYTES + reader_id * std::mem::size_of::<IpcReaderEntry>()) as *mut IpcReaderEntry }
    }
    fn ipc_done_events_ptr(&self, reader_id: usize) -> *mut u8 {
        let (h, ns) = (self.header(), self.header().num_slots as usize);
        unsafe { self.ptr.add(h.ipc_offset as usize + std::mem::size_of::<IpcWriterHeader>() + ns * IPC_HANDLE_BYTES + MAX_READERS * std::mem::size_of::<IpcReaderEntry>() + reader_id * ns * IPC_HANDLE_BYTES) }
    }
    fn unclaim_slot(&self, slot_idx: usize, generation: u64, reader_id: u8) {
        let (bit, sm) = (1u8 << reader_id, self.slot_meta(slot_idx));
        let mut cur = sm.state.load(Ordering::Acquire);
        while state_gen(cur) == generation && (state_claimed(cur) & bit) != 0 {
            match sm.state.compare_exchange_weak(cur, pack_state(generation, state_pending(cur), state_claimed(cur) & !bit), Ordering::AcqRel, Ordering::Acquire) { Ok(_) => break, Err(a) => cur = a }
        }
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
    kind: TransferKind,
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
    #[inline] pub fn kind(&self) -> TransferKind { self.kind }
    #[inline] pub fn codec(&self) -> u16 { self.codec }
    #[inline] pub fn flags(&self) -> u16 { self.flags }
    #[inline] pub fn payload_len(&self) -> usize { self.payload_len }
    #[inline] pub fn host_payload_len(&self) -> usize { if self.kind == TransferKind::Ipc { 0 } else { self.payload_len } }
    #[inline]
    pub fn payload_ptr(&self) -> *const u8 {
        unsafe { self.region.slot_data_ptr(self.slot_idx).add(self.payload_offset) }
    }
    #[inline]
    pub fn payload_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.payload_ptr(), self.host_payload_len()) }
    }
    #[inline]
    pub fn metadata_bytes(&self) -> &[u8] {
        unsafe {
            let p = self.region.slot_data_ptr(self.slot_idx).add(MAX_KEY_BYTES);
            std::slice::from_raw_parts(p, self.meta_len)
        }
    }
    pub fn complete_ipc(&self) -> Result<(), ConnectorError> {
        if self.kind != TransferKind::Ipc { return Err(ConnectorError::InvalidArgument("complete_ipc called on non-IPC slot")); }
        let (bit, sm) = (1u8 << self.reader_id, self.region.slot_meta(self.slot_idx));
        let st = sm.state.load(Ordering::Acquire);
        if state_gen(st) != self.generation || (state_claimed(st) & bit) == 0 { return Err(ConnectorError::InvalidDescriptor("IPC slot claim is no longer active")); }
        sm.done_mask.fetch_or(bit, Ordering::Release); Ok(())
    }
}

impl Drop for SlotPin {
    fn drop(&mut self) {
        self.region.unclaim_slot(self.slot_idx, self.generation, self.reader_id);
    }
}

pub struct ShmPool {
    region: Arc<MmapRegion>,
    is_writer: bool,
    cursor: AtomicU32,
    writer_lock: Mutex<()>,
    local_closed: AtomicBool,
}

struct PoolLayout { meta_al: usize, pay_al: usize, stride: usize, ipc_off: usize, ipc_bytes: usize, data_off: usize, total: usize }

fn compute_layout(num_slots: usize, meta: usize, payload: usize, ipc_enabled: bool) -> Result<PoolLayout, ConnectorError> {
    if num_slots == 0 || num_slots > MAX_SLOTS || meta < MAX_KEY_BYTES {
        return Err(ConnectorError::InvalidArgument("invalid num_slots or slot_meta_bytes"));
    }
    let err = || ConnectorError::InvalidArgument("layout overflow");
    let (meta_al, pay_al) = (checked_align_up(meta, CACHE_LINE).ok_or_else(err)?, checked_align_up(payload, CACHE_LINE).ok_or_else(err)?);
    let stride = meta_al.checked_add(pay_al).ok_or_else(err)?;
    let hdr_and_slots = std::mem::size_of::<PoolHeader>().checked_add(num_slots.checked_mul(std::mem::size_of::<SlotMeta>()).ok_or_else(err)?).ok_or_else(err)?;
    let (ipc_off, ipc_bytes, data_off) = if ipc_enabled {
        let ready_b = num_slots.checked_mul(IPC_HANDLE_BYTES).ok_or_else(err)?;
        let raw_ipc = std::mem::size_of::<IpcWriterHeader>()
            .checked_add(ready_b).and_then(|v| v.checked_add(MAX_READERS * std::mem::size_of::<IpcReaderEntry>()))
            .and_then(|v| v.checked_add(MAX_READERS.checked_mul(ready_b)?)).ok_or_else(err)?;
        let ipc_b = checked_align_up(raw_ipc, CACHE_LINE).ok_or_else(err)?;
        let off = checked_align_up(hdr_and_slots, CACHE_LINE).ok_or_else(err)?;
        (off, ipc_b, checked_align_up(off.checked_add(ipc_b).ok_or_else(err)?, CACHE_LINE).ok_or_else(err)?)
    } else {
        (0, 0, checked_align_up(hdr_and_slots, CACHE_LINE).ok_or_else(err)?)
    };
    let total = num_slots.checked_mul(stride).and_then(|b| data_off.checked_add(b)).ok_or_else(err)?;
    Ok(PoolLayout { meta_al, pay_al, stride, ipc_off, ipc_bytes, data_off, total })
}

impl ShmPool {
    pub fn create(cfg: &ShmPoolConfig) -> Result<Self, ConnectorError> {
        let layout = compute_layout(cfg.num_slots, cfg.slot_meta_bytes, cfg.slot_payload_bytes, cfg.ipc_enabled)?;
        let shm_name = sanitize_shm_name(&cfg.shm_name)?;
        let pool_id = random_pool_id()?;
        let fd = unsafe {
            libc::shm_open(shm_name.as_ptr(), libc::O_CREAT | libc::O_EXCL | libc::O_RDWR, 0o600)
        };
        if fd < 0 { return Err(ConnectorError::Io(last_errno())); }
        let frc = fallocate_retry(fd, layout.total);
        if frc != 0 {
            unsafe { libc::close(fd); libc::shm_unlink(shm_name.as_ptr()); }
            return Err(ConnectorError::Io(frc));
        }
        let region = map_region(fd, layout.total, shm_name, true)?;
        unsafe {
            if cfg.prefault {
                for off in (PAGE_SIZE..layout.total).step_by(PAGE_SIZE) {
                    ptr::write_volatile(region.ptr.add(off), 0u8);
                }
            }
            let h = region.ptr as *mut PoolHeader;
            ptr::addr_of_mut!((*h).magic).write(POOL_MAGIC);
            ptr::addr_of_mut!((*h).version).write(POOL_VERSION);
            ptr::addr_of_mut!((*h).num_slots).write(cfg.num_slots as u32);
            ptr::addr_of_mut!((*h).slot_meta_bytes).write(layout.meta_al as u64);
            ptr::addr_of_mut!((*h).slot_payload_bytes).write(layout.pay_al as u64);
            ptr::addr_of_mut!((*h).slot_stride).write(layout.stride as u64);
            ptr::addr_of_mut!((*h).data_offset).write(layout.data_off as u64);
            ptr::addr_of_mut!((*h).pool_id).write(pool_id);
            ptr::addr_of_mut!((*h).total_size).write(layout.total as u64);
            ptr::addr_of_mut!((*h).ipc_offset).write(layout.ipc_off as u64);
            ptr::addr_of_mut!((*h).ipc_bytes).write(layout.ipc_bytes as u64);
            (*h).ipc_writer_ready.store(0, Ordering::Relaxed);
            (*h).ipc_poisoned.store(0, Ordering::Relaxed);
            (*h).ipc_stopping.store(0, Ordering::Relaxed);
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
        let layout = compute_layout(ns, sm, sp, h.ipc_bytes != 0)
            .map_err(|_| ConnectorError::InvalidDescriptor("invalid SHM header geometry"))?;
        if sm != layout.meta_al
            || sp != layout.pay_al
            || h.slot_stride as usize != layout.stride
            || h.ipc_offset as usize != layout.ipc_off
            || h.ipc_bytes as usize != layout.ipc_bytes
            || h.data_offset as usize != layout.data_off
            || total != layout.total
        {
            return Err(ConnectorError::InvalidDescriptor("SHM header bounds check failed"));
        }
        if prefault {
            for off in (0..total).step_by(PAGE_SIZE) {
                unsafe { let _ = ptr::read_volatile(region.ptr.add(off)); }
            }
        }
        Ok(Self { region, is_writer: false, cursor: AtomicU32::new(0), writer_lock: Mutex::new(()), local_closed: AtomicBool::new(false) })
    }

    pub fn attach_control(shm_name: &str) -> Result<Self, ConnectorError> {
        Self::attach(shm_name, false)
    }

    pub fn pool_id(&self) -> [u8; 16] { self.region.header().pool_id }
    pub fn num_slots(&self) -> usize { self.region.header().num_slots as usize }
    pub fn has_ipc(&self) -> bool { self.region.header().ipc_bytes != 0 }
    pub fn is_ipc_poisoned(&self) -> bool { self.region.header().ipc_poisoned.load(Ordering::Acquire) != 0 }
    pub fn is_ipc_stopping(&self) -> bool {
        self.has_ipc() && self.region.header().ipc_stopping.load(Ordering::SeqCst) != 0
    }
    fn wake_all(&self) { let h = self.region.header(); h.wake_seq.fetch_add(1, Ordering::Release); futex_wake_all(&h.wake_seq); }
    pub fn poison_ipc(&self) { self.region.header().ipc_poisoned.store(1, Ordering::Release); self.wake_all(); }
    pub fn mark_ipc_stopping(&self) {
        if self.has_ipc() {
            self.region.header().ipc_stopping.store(1, Ordering::SeqCst);
            self.wake_all();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn publish_ipc_writer(
        &self, writer_pid: u32, device_index: u32, writer_uuid: [u8; IPC_UUID_BYTES],
        slab_bytes: u64, slab_slot_bytes: u64, mem_handle: [u8; IPC_HANDLE_BYTES], ready_event_handles: &[u8],
    ) -> Result<(), ConnectorError> {
        let _guard = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (h, ns) = (self.region.header(), self.num_slots());
        if !self.is_writer || !self.has_ipc() || h.ipc_writer_ready.load(Ordering::Acquire) != 0
            || ready_event_handles.len() != ns * IPC_HANDLE_BYTES || slab_slot_bytes == 0
            || slab_bytes < (ns as u64).saturating_mul(slab_slot_bytes)
        { return Err(ConnectorError::InvalidArgument("invalid IPC writer publish")); }
        unsafe {
            self.region.ipc_writer_hdr_ptr().write(IpcWriterHeader { writer_pid, device_index, slab_bytes, slab_slot_bytes, writer_uuid, mem_handle, _pad: [0; 24] });
            ptr::copy_nonoverlapping(ready_event_handles.as_ptr(), self.region.ipc_ready_events_ptr(), ready_event_handles.len());
        }
        h.ipc_writer_ready.store(1, Ordering::Release);
        self.wake_all(); Ok(())
    }
    pub fn ipc_writer_info(&self) -> Option<IpcWriterInfo> {
        let h = self.region.header();
        if h.ipc_bytes == 0 || h.ipc_writer_ready.load(Ordering::Acquire) == 0 { return None; }
        let mut ready_event_handles = vec![0u8; self.num_slots() * IPC_HANDLE_BYTES];
        let wh = unsafe { ptr::copy_nonoverlapping(self.region.ipc_ready_events_ptr(), ready_event_handles.as_mut_ptr(), ready_event_handles.len()); &*self.region.ipc_writer_hdr_ptr() };
        Some(IpcWriterInfo { writer_pid: wh.writer_pid, device_index: wh.device_index, writer_uuid: wh.writer_uuid, slab_bytes: wh.slab_bytes, slab_slot_bytes: wh.slab_slot_bytes, mem_handle: wh.mem_handle, ready_event_handles })
    }
    pub fn begin_ipc_reader_attach(&self, reader_id: u8, reader_pid: u32) -> Result<(), ConnectorError> {
        if !self.has_ipc() || reader_id as usize >= MAX_READERS {
            return Err(ConnectorError::InvalidArgument("invalid IPC reader_id"));
        }
        let ep = self.region.ipc_reader_entry_ptr(reader_id as usize);
        let entry = unsafe { &*ep };
        if entry
            .ready
            .compare_exchange(IPC_READER_EMPTY, IPC_READER_PUBLISHING, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(ConnectorError::InvalidArgument("IPC reader slot already registered"));
        }
        entry.reader_pid.store(reader_pid, Ordering::SeqCst);
        if self.is_closed() || self.is_ipc_stopping() {
            entry.ready.store(IPC_READER_CLOSED, Ordering::SeqCst);
            self.wake_all();
            return Err(ConnectorError::PoolClosed);
        }
        Ok(())
    }
    pub fn publish_ipc_reader(&self, reader_id: u8, reader_pid: u32, device_index: u32, reader_uuid: [u8; IPC_UUID_BYTES], done_event_handles: &[u8]) -> Result<(), ConnectorError> {
        let expected = self.num_slots() * IPC_HANDLE_BYTES;
        if !self.has_ipc() || reader_id as usize >= MAX_READERS || done_event_handles.len() != expected { return Err(ConnectorError::InvalidArgument("invalid IPC reader registration")); }
        let ep = self.region.ipc_reader_entry_ptr(reader_id as usize);
        let entry = unsafe { &*ep };
        let prev = entry.ready.load(Ordering::SeqCst);
        if prev == IPC_READER_EMPTY {
            if entry.ready.compare_exchange(IPC_READER_EMPTY, IPC_READER_PUBLISHING, Ordering::SeqCst, Ordering::SeqCst).is_err() {
                return Err(ConnectorError::InvalidArgument("IPC reader slot already registered"));
            }
            entry.reader_pid.store(reader_pid, Ordering::SeqCst);
            if self.is_closed() || self.is_ipc_stopping() {
                entry.ready.store(IPC_READER_CLOSED, Ordering::SeqCst);
                self.wake_all();
                return Err(ConnectorError::PoolClosed);
            }
        } else if prev != IPC_READER_PUBLISHING {
            return Err(ConnectorError::InvalidArgument("IPC reader slot already registered"));
        } else if self.is_closed() || self.is_ipc_stopping() {
            return Err(ConnectorError::PoolClosed);
        }
        entry.reader_pid.store(reader_pid, Ordering::SeqCst); entry.device_index.store(device_index, Ordering::Relaxed);
        unsafe { ptr::addr_of_mut!((*ep).reader_uuid).write(reader_uuid); ptr::copy_nonoverlapping(done_event_handles.as_ptr(), self.region.ipc_done_events_ptr(reader_id as usize), expected); }
        entry.ready.store(IPC_READER_READY, Ordering::SeqCst); self.wake_all(); Ok(())
    }
    pub fn publish_ipc_reader_unavailable(&self, reader_id: u8, reader_pid: u32) -> Result<(), ConnectorError> {
        if !self.has_ipc() || reader_id as usize >= MAX_READERS { return Err(ConnectorError::InvalidArgument("invalid IPC reader_id")); }
        let entry = unsafe { &*self.region.ipc_reader_entry_ptr(reader_id as usize) };
        let prev = entry.ready.load(Ordering::SeqCst);
        if prev == IPC_READER_EMPTY {
            if entry.ready.compare_exchange(IPC_READER_EMPTY, IPC_READER_PUBLISHING, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
                entry.reader_pid.store(reader_pid, Ordering::Relaxed);
                entry.ready.store(IPC_READER_UNAVAILABLE, Ordering::SeqCst);
                self.wake_all();
            }
        } else if prev == IPC_READER_PUBLISHING {
            entry.reader_pid.store(reader_pid, Ordering::Relaxed);
            entry.ready.store(IPC_READER_UNAVAILABLE, Ordering::SeqCst);
            self.wake_all();
        }
        Ok(())
    }
    pub fn mark_ipc_reader_closed(&self, reader_id: u8) -> Result<(), ConnectorError> {
        if !self.has_ipc() || reader_id as usize >= MAX_READERS {
            return Err(ConnectorError::InvalidArgument("invalid IPC reader_id"));
        }
        let entry = unsafe { &*self.region.ipc_reader_entry_ptr(reader_id as usize) };
        if entry.ready.swap(IPC_READER_CLOSED, Ordering::SeqCst) != IPC_READER_CLOSED {
            self.wake_all();
        }
        Ok(())
    }
    pub fn ipc_reader_info(&self, reader_id: u8) -> Result<IpcReaderInfo, ConnectorError> {
        if !self.has_ipc() || reader_id as usize >= MAX_READERS { return Err(ConnectorError::InvalidArgument("invalid IPC reader_id")); }
        let ep = self.region.ipc_reader_entry_ptr(reader_id as usize);
        let (entry, state, reader_pid) = (unsafe { &*ep }, unsafe { (*ep).ready.load(Ordering::SeqCst) }, unsafe { (*ep).reader_pid.load(Ordering::SeqCst) });
        if state != IPC_READER_READY { return Ok(IpcReaderInfo { state, reader_pid, device_index: 0, reader_uuid: [0; IPC_UUID_BYTES], done_event_handles: Vec::new() }); }
        let mut done_event_handles = vec![0u8; self.num_slots() * IPC_HANDLE_BYTES];
        unsafe { ptr::copy_nonoverlapping(self.region.ipc_done_events_ptr(reader_id as usize), done_event_handles.as_mut_ptr(), done_event_handles.len()); }
        Ok(IpcReaderInfo { state, reader_pid, device_index: entry.device_index.load(Ordering::Relaxed), reader_uuid: unsafe { (*ep).reader_uuid }, done_event_handles })
    }
    pub fn is_closed(&self) -> bool {
        self.local_closed.load(Ordering::Acquire)
            || self.region.header().closed.load(Ordering::Acquire) != 0
            || (!self.is_writer && self.is_ipc_stopping())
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
            if self.is_closed() || (self.has_ipc() && self.is_ipc_poisoned()) { return false; }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else { return false; };
            if rem.is_zero() { return false; }
            futex_wait(&h.wake_seq, expected, rem);
        }
    }

    fn find_free_slot_locked(&self) -> Result<usize, ConnectorError> {
        let (n, start) = (self.num_slots(), self.cursor.load(Ordering::Relaxed) as usize % self.num_slots());
        let slot_idx = (0..n).map(|o| (start + o) % n).find(|&i| {
            let sm = self.region.slot_meta(i);
            let st = sm.state.load(Ordering::Acquire);
            state_pending(st) == 0 && state_claimed(st) == 0 && sm.reserved.load(Ordering::Acquire) == 0
        }).ok_or(ConnectorError::PoolFull)?;
        self.cursor.store(((slot_idx + 1) % n) as u32, Ordering::Relaxed);
        Ok(slot_idx)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_and_publish_locked(
        &self, slot_idx: usize, key: &[u8], metadata: &[u8], payload_slices: &[&[u8]],
        kind: TransferKind, codec: u16, flags: u16, reader_mask: u8, payload_len: u64,
    ) -> Result<TransferDescriptor, ConnectorError> {
        let (h, sm) = (self.region.header(), self.region.slot_meta(slot_idx));
        let gen = h.next_gen.fetch_add(1, Ordering::Relaxed);
        if gen == 0 || gen > MAX_GENERATION { return Err(ConnectorError::GenerationExhausted); }
        sm.state.store(pack_state(gen, 0, 0), Ordering::Release);
        fence(Ordering::Release);
        let (base, meta_cap) = (self.region.slot_data_ptr(slot_idx), h.slot_meta_bytes as usize);
        unsafe {
            for (dst, &src) in std::slice::from_raw_parts(base as *const AtomicU8, key.len()).iter().zip(key.iter()) { dst.store(src, Ordering::Relaxed); }
            if !metadata.is_empty() { ptr::copy_nonoverlapping(metadata.as_ptr(), base.add(MAX_KEY_BYTES), metadata.len()); }
            let mut dst = base.add(meta_cap);
            for s in payload_slices { if !s.is_empty() { ptr::copy_nonoverlapping(s.as_ptr(), dst, s.len()); dst = dst.add(s.len()); } }
        }
        sm.key_tag.store(fnv1a_64(key), Ordering::Relaxed); sm.key_len.store(key.len() as u32, Ordering::Relaxed);
        sm.meta_len.store(metadata.len() as u32, Ordering::Relaxed); sm.payload_len.store(payload_len, Ordering::Relaxed);
        sm.codec.store(codec, Ordering::Relaxed); sm.flags.store(flags, Ordering::Relaxed); sm.kind.store(kind as u8, Ordering::Relaxed);
        if kind == TransferKind::Ipc { sm.done_mask.store(0, Ordering::Relaxed); sm.reserved.store(0, Ordering::Relaxed); }
        sm.state.store(pack_state(gen, reader_mask, 0), Ordering::Release);
        self.wake_all();
        let desc_reader = if reader_mask.count_ones() == 1 {
            reader_mask.trailing_zeros() as u16
        } else {
            WILDCARD_READER
        };
        Ok(TransferDescriptor { kind, flags, pool_id: h.pool_id, generation: gen, slot: slot_idx as u32, reader: desc_reader, codec, payload_offset: if kind == TransferKind::Ipc { 0 } else { meta_cap as u64 }, payload_bytes: payload_len, metadata_bytes: metadata.len() as u32, extension_bytes: 0 })
    }

    pub fn put_slices(
        &self, key: &[u8], metadata: &[u8], payload_slices: &[&[u8]], codec: u16, flags: u16, reader_mask: u8,
    ) -> Result<TransferDescriptor, ConnectorError> {
        if !self.is_writer { return Err(ConnectorError::InvalidArgument("put on reader pool")); }
        let _guard = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_closed() || self.is_ipc_stopping() { return Err(ConnectorError::PoolClosed); }
        if key.is_empty() || key.len() > MAX_KEY_BYTES || reader_mask == 0 {
            return Err(ConnectorError::InvalidArgument("invalid key or reader_mask"));
        }
        let h = self.region.header();
        let (meta_cap, pay_cap) = (h.slot_meta_bytes as usize, h.slot_payload_bytes as usize);
        let meta_total = MAX_KEY_BYTES.checked_add(metadata.len()).ok_or(ConnectorError::InvalidArgument("meta overflow"))?;
        if meta_total > meta_cap { return Err(ConnectorError::MetadataTooLarge { size: meta_total, capacity: meta_cap }); }
        let mut pay_total = 0usize;
        for s in payload_slices {
            pay_total = pay_total.checked_add(s.len()).ok_or(ConnectorError::InvalidArgument("payload overflow"))?;
        }
        if pay_total > pay_cap { return Err(ConnectorError::PayloadTooLarge { size: pay_total, capacity: pay_cap }); }
        let slot_idx = self.find_free_slot_locked()?;
        self.write_and_publish_locked(slot_idx, key, metadata, payload_slices, TransferKind::Shm, codec, flags, reader_mask, pay_total as u64)
    }

    fn ipc_writer_check(&self) -> Result<(), ConnectorError> {
        if !self.is_writer || !self.has_ipc() { return Err(ConnectorError::InvalidArgument("requires IPC writer pool")); }
        if self.is_closed() || self.is_ipc_stopping() { return Err(ConnectorError::PoolClosed); }
        if self.is_ipc_poisoned() { return Err(ConnectorError::IpcPoisoned); }
        Ok(())
    }
    pub fn reserve_ipc_slot(&self) -> Result<(usize, u8), ConnectorError> {
        let _guard = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.ipc_writer_check()?;
        if self.region.header().ipc_writer_ready.load(Ordering::Acquire) == 0 { return Err(ConnectorError::InvalidArgument("IPC writer not published")); }
        let (slot_idx, sm) = { let i = self.find_free_slot_locked()?; (i, self.region.slot_meta(i)) };
        sm.reserved.store(1, Ordering::Release);
        Ok((slot_idx, sm.done_mask.load(Ordering::Acquire)))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn commit_ipc_slot(&self, slot_idx: usize, key: &[u8], metadata: &[u8], codec: u16, flags: u16, reader_mask: u8, gpu_payload_bytes: u64) -> Result<TransferDescriptor, ConnectorError> {
        let _guard = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.ipc_writer_check()?;
        if key.is_empty() || key.len() > MAX_KEY_BYTES || reader_mask == 0 || slot_idx >= self.num_slots() || self.region.slot_meta(slot_idx).reserved.load(Ordering::Acquire) == 0 {
            return Err(ConnectorError::InvalidArgument("invalid IPC commit arguments"));
        }
        let meta_cap = self.region.header().slot_meta_bytes as usize;
        let meta_total = MAX_KEY_BYTES.checked_add(metadata.len()).ok_or(ConnectorError::InvalidArgument("meta overflow"))?;
        if meta_total > meta_cap { return Err(ConnectorError::MetadataTooLarge { size: meta_total, capacity: meta_cap }); }
        let slab_slot_bytes = unsafe { (*self.region.ipc_writer_hdr_ptr()).slab_slot_bytes };
        if gpu_payload_bytes > slab_slot_bytes { return Err(ConnectorError::PayloadTooLarge { size: gpu_payload_bytes as usize, capacity: slab_slot_bytes as usize }); }
        self.write_and_publish_locked(slot_idx, key, metadata, &[], TransferKind::Ipc, codec, flags, reader_mask, gpu_payload_bytes)
    }
    pub fn abort_ipc_slot(&self, slot_idx: usize) -> Result<(), ConnectorError> {
        if !self.is_writer || !self.has_ipc() { return Err(ConnectorError::InvalidArgument("requires IPC writer pool")); }
        let _guard = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        if slot_idx >= self.num_slots() { return Err(ConnectorError::InvalidArgument("slot_idx out of range")); }
        self.region.slot_meta(slot_idx).reserved.store(0, Ordering::Release); Ok(())
    }

    fn build_pin(&self, slot_idx: usize, generation: u64, reader_id: u8) -> Result<SlotPin, ConnectorError> {
        let (h, sm) = (self.region.header(), self.region.slot_meta(slot_idx));
        let kind = TransferKind::from_u8(sm.kind.load(Ordering::Relaxed)).ok_or(ConnectorError::InvalidDescriptor("corrupted slot transfer kind"))?;
        let (klen, meta_len, payload_len) = (sm.key_len.load(Ordering::Relaxed) as usize, sm.meta_len.load(Ordering::Relaxed) as usize, sm.payload_len.load(Ordering::Relaxed) as usize);
        if klen == 0 || klen > MAX_KEY_BYTES || MAX_KEY_BYTES.saturating_add(meta_len) > h.slot_meta_bytes as usize {
            return Err(ConnectorError::InvalidDescriptor("slot metadata out of bounds"));
        }
        let max_pay = if kind == TransferKind::Ipc {
            if !self.has_ipc() || h.ipc_writer_ready.load(Ordering::Acquire) == 0 { return Err(ConnectorError::InvalidDescriptor("IPC slot on non-IPC pool")); }
            unsafe { (*self.region.ipc_writer_hdr_ptr()).slab_slot_bytes as usize }
        } else { h.slot_payload_bytes as usize };
        if payload_len > max_pay { return Err(ConnectorError::InvalidDescriptor("slot payload out of bounds")); }
        Ok(SlotPin { region: Arc::clone(&self.region), slot_idx, generation, reader_id, kind, meta_len, payload_offset: if kind == TransferKind::Ipc { 0 } else { h.slot_meta_bytes as usize }, payload_len, codec: sm.codec.load(Ordering::Relaxed), flags: sm.flags.load(Ordering::Relaxed) })
    }

    fn claim_by_descriptor_inner(
        &self,
        desc: &TransferDescriptor,
        reader_id: u8,
        expected_key: Option<&[u8]>,
    ) -> Result<Option<Arc<SlotPin>>, ConnectorError> {
        if self.local_closed.load(Ordering::Acquire) {
            return Err(ConnectorError::PoolClosed);
        }
        if desc.kind != TransferKind::Shm && desc.kind != TransferKind::Ipc {
            return Err(ConnectorError::InvalidDescriptor("unsupported descriptor kind"));
        }
        if desc.kind == TransferKind::Ipc && self.is_ipc_poisoned() {
            return Err(ConnectorError::IpcPoisoned);
        }
        if reader_id as usize >= MAX_READERS {
            return Err(ConnectorError::InvalidArgument("reader_id must be in 0..8"));
        }
        if desc.reader != WILDCARD_READER && desc.reader != reader_id as u16 {
            return Err(ConnectorError::InvalidDescriptor("descriptor reader mismatch"));
        }
        if let Some(ek) = expected_key {
            if ek.is_empty() || ek.len() > MAX_KEY_BYTES {
                return Err(ConnectorError::InvalidArgument("invalid key length"));
            }
        }
        let h = self.region.header();
        let slot_idx = desc.slot as usize;
        let exp_offset = if desc.kind == TransferKind::Ipc { 0 } else { h.slot_meta_bytes };
        if desc.pool_id != h.pool_id
            || slot_idx >= h.num_slots as usize
            || desc.payload_offset != exp_offset
            || (desc.metadata_bytes as u64) > h.slot_meta_bytes
        {
            return Err(ConnectorError::InvalidDescriptor("descriptor does not match pool bounds"));
        }
        let bit = 1u8 << reader_id;
        let sm = self.region.slot_meta(slot_idx);
        let expected_tag = expected_key.map(fnv1a_64);
        let mut key_buf = [0u8; MAX_KEY_BYTES];
        let mut cur = sm.state.load(Ordering::Acquire);
        loop {
            if state_gen(cur) != desc.generation || (state_pending(cur) & bit) == 0 {
                return Ok(None);
            }
            if let Some(ek) = expected_key {
                if sm.key_tag.load(Ordering::Relaxed) != expected_tag.unwrap() {
                    return Ok(None);
                }
                let Some((s2, klen)) = self.read_stable_key(slot_idx, desc.generation, &mut key_buf) else {
                    cur = sm.state.load(Ordering::Acquire);
                    continue;
                };
                cur = s2;
                if state_gen(cur) != desc.generation || (state_pending(cur) & bit) == 0 {
                    return Ok(None);
                }
                if &key_buf[..klen] != ek {
                    return Ok(None);
                }
            }
            let next = pack_state(desc.generation, state_pending(cur) & !bit, state_claimed(cur) | bit);
            match sm.state.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    let pin = match self.build_pin(slot_idx, desc.generation, reader_id) {
                        Ok(p) => p,
                        Err(e) => {
                            self.region.unclaim_slot(slot_idx, desc.generation, reader_id);
                            return Err(e);
                        }
                    };
                    if pin.kind != desc.kind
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

    pub fn claim_by_descriptor(&self, desc: &TransferDescriptor, reader_id: u8) -> Result<Option<Arc<SlotPin>>, ConnectorError> {
        self.claim_by_descriptor_inner(desc, reader_id, None)
    }

    pub fn claim_by_descriptor_checked(
        &self,
        desc_bytes: &[u8],
        reader_id: u16,
        expected_key: Option<&[u8]>,
    ) -> Result<Option<Arc<SlotPin>>, ConnectorError> {
        if reader_id as usize >= MAX_READERS {
            return Err(ConnectorError::InvalidArgument("reader_id must be in 0..8"));
        }
        let desc = TransferDescriptor::decode(desc_bytes)?;
        self.claim_by_descriptor_inner(&desc, reader_id as u8, expected_key)
    }

    pub fn cancel_slot(&self, slot_idx: u32, generation: u64, reader_mask: u8) -> Result<bool, ConnectorError> {
        if self.local_closed.load(Ordering::Acquire) {
            return Err(ConnectorError::PoolClosed);
        }
        if (slot_idx as usize) >= self.num_slots()
            || generation == 0
            || generation > MAX_GENERATION
            || reader_mask == 0
        {
            return Err(ConnectorError::InvalidArgument("invalid cancel_slot arguments"));
        }
        let sm = self.region.slot_meta(slot_idx as usize);
        let mut cur = sm.state.load(Ordering::Acquire);
        loop {
            if state_gen(cur) != generation {
                return Ok(false);
            }
            let pending = state_pending(cur);
            let next_pending = pending & !reader_mask;
            if next_pending == pending {
                return Ok(false);
            }
            let next = pack_state(generation, next_pending, state_claimed(cur));
            match sm.state.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    self.wake_all();
                    return Ok(true);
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
                    let pin = match self.build_pin(idx, g1, reader_id) {
                        Ok(p) => p,
                        Err(e) => {
                            self.region.unclaim_slot(idx, g1, reader_id);
                            return Err(e);
                        }
                    };
                    if pin.kind == TransferKind::Ipc && self.is_ipc_poisoned() {
                        drop(pin);
                        return Err(ConnectorError::IpcPoisoned);
                    }
                    let pin = Arc::new(pin);
                    let desc = TransferDescriptor {
                        kind: pin.kind, flags: pin.flags, pool_id: h.pool_id, generation: g1,
                        slot: idx as u32, reader: reader_id as u16, codec: pin.codec,
                        payload_offset: if pin.kind == TransferKind::Ipc { 0 } else { h.slot_meta_bytes },
                        payload_bytes: pin.payload_len as u64,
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
            let sm = self.region.slot_meta(i);
            let st = sm.state.load(Ordering::Acquire);
            let (p, c, r) = (state_pending(st), state_claimed(st), sm.reserved.load(Ordering::Acquire));
            if p == 0 && c == 0 && r == 0 { free += 1; } else {
                if p != 0 { pending += 1; }
                if c != 0 || r != 0 { claimed += 1; }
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
        let w = ShmPool::create(&ShmPoolConfig { shm_name: name.clone(), num_slots: 2, slot_payload_bytes: 4096, slot_meta_bytes: 512, prefault: true, ipc_enabled: false }).unwrap();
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
        assert!(compute_layout(1, usize::MAX, 64, false).is_err());
        let name = uname("bounds");
        let w = ShmPool::create(&ShmPoolConfig { shm_name: name.clone(), num_slots: 1, slot_payload_bytes: 256, slot_meta_bytes: 512, prefault: true, ipc_enabled: false }).unwrap();
        assert!(matches!(
            ShmPool::create(&ShmPoolConfig { shm_name: name.clone(), num_slots: 1, slot_payload_bytes: 256, slot_meta_bytes: 512, prefault: false, ipc_enabled: false }),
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
        let bad_w = ShmPool::create(&ShmPoolConfig { shm_name: bad_name.clone(), num_slots: 1, slot_payload_bytes: 64, slot_meta_bytes: 512, prefault: false, ipc_enabled: false }).unwrap();
        unsafe { (*(bad_w.region.ptr as *mut PoolHeader)).num_slots = 9999; }
        assert!(matches!(ShmPool::attach(&bad_name, false), Err(ConnectorError::InvalidDescriptor(_))));
    }

    #[test]
    fn concurrent_put_scan_cancel_stress_and_close_wakeup() {
        let name = uname("stress");
        let w = Arc::new(ShmPool::create(&ShmPoolConfig { shm_name: name.clone(), num_slots: 4, slot_payload_bytes: 256, slot_meta_bytes: 512, prefault: true, ipc_enabled: false }).unwrap());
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

    #[test]
    fn ipc_control_plane_reserve_commit_done_mask_abort_and_poison() {
        let mk = |tag, ipc| {
            let n = uname(tag);
            let c = ShmPoolConfig { shm_name: n.clone(), num_slots: 1, slot_payload_bytes: 256, slot_meta_bytes: 512, prefault: true, ipc_enabled: ipc };
            (ShmPool::create(&c).unwrap(), ShmPool::attach(&n, true).unwrap())
        };
        let ((w, r), (mh, rh, dh)) = (mk("ipc", true), ([0x11u8; IPC_HANDLE_BYTES], [0x22u8; IPC_HANDLE_BYTES], [0x44u8; IPC_HANDLE_BYTES]));
        assert!(w.has_ipc() && r.has_ipc() && r.ipc_writer_info().is_none());
        w.publish_ipc_writer(100, 0, [0x33u8; IPC_UUID_BYTES], 4096, 4096, mh, &rh).unwrap();
        let wi = r.ipc_writer_info().unwrap();
        assert_eq!((wi.writer_pid, wi.slab_slot_bytes, wi.mem_handle, wi.ready_event_handles.as_slice()), (100, 4096, mh, &rh[..]));
        r.publish_ipc_reader(0, 200, 1, [0x55u8; IPC_UUID_BYTES], &dh).unwrap();
        r.publish_ipc_reader(1, 201, 2, [0x66u8; IPC_UUID_BYTES], &dh).unwrap();
        assert_eq!((w.ipc_reader_info(0).unwrap().state, w.reserve_ipc_slot().unwrap()), (IPC_READER_READY, (0, 0)));
        assert!(matches!(w.reserve_ipc_slot(), Err(ConnectorError::PoolFull)) && matches!(w.put_slices(b"shm", b"", &[b"a"], 0, 0, 1), Err(ConnectorError::PoolFull)));
        w.abort_ipc_slot(0).unwrap();
        assert_eq!(w.reserve_ipc_slot().unwrap(), (0, 0));
        assert!(matches!(w.commit_ipc_slot(0, b"k", b"m", 5, 0, 0b11, 8192), Err(ConnectorError::PayloadTooLarge { .. })));
        let desc = w.commit_ipc_slot(0, b"ipc_0", b"meta0", 5, 0, 0b11, 1024).unwrap();
        assert_eq!((desc.kind, desc.payload_offset, desc.payload_bytes), (TransferKind::Ipc, 0, 1024));
        let p0 = r.claim_by_descriptor(&desc, 0).unwrap().unwrap();
        assert_eq!((p0.kind(), p0.payload_len(), p0.host_payload_len(), p0.metadata_bytes()), (TransferKind::Ipc, 1024, 0, &b"meta0"[..]));
        p0.complete_ipc().unwrap(); drop(p0);
        let (p1, d1) = r.claim_by_key(b"ipc_0", 1).unwrap().unwrap();
        assert_eq!((d1.kind, d1.payload_bytes), (TransferKind::Ipc, 1024));
        p1.complete_ipc().unwrap(); drop(p1);
        w.put_slices(b"l2", b"", &[b"ok"], 0, 0, 1).unwrap();
        assert_eq!(r.claim_by_key(b"l2", 0).unwrap().unwrap().1.kind, TransferKind::Shm);
        assert_eq!(w.reserve_ipc_slot().unwrap(), (0, 0b11));
        let desc2 = w.commit_ipc_slot(0, b"ipc_1", b"m1", 5, 0, 1, 512).unwrap();
        let g = r.wakeup_generation();
        w.poison_ipc();
        assert!(r.is_ipc_poisoned() && r.wait_for_change(g, Duration::from_millis(50)) && !r.wait_for_change(r.wakeup_generation(), Duration::from_secs(2)));
        assert!(matches!(w.reserve_ipc_slot(), Err(ConnectorError::IpcPoisoned)) && matches!(r.claim_by_descriptor(&desc2, 0), Err(ConnectorError::IpcPoisoned)) && matches!(r.claim_by_key(b"ipc_1", 0), Err(ConnectorError::IpcPoisoned)));
        let (cw, cr) = mk("corrupt_key", false);
        cw.put_slices(b"bad", b"m", &[b"ok"], 0, 0, 1).unwrap();
        cw.region.slot_meta(0).meta_len.store(9999, Ordering::Relaxed);
        assert!(matches!(cr.claim_by_key(b"bad", 0), Err(ConnectorError::InvalidDescriptor(_))) && cw.stats().claimed_slots == 0);
    }

    #[test]
    fn cancel_slot_pending_only_aba_safe_and_ipc_reclaim() {
        let name = uname("cancel_slot");
        let cfg = ShmPoolConfig { shm_name: name.clone(), num_slots: 2, slot_payload_bytes: 256, slot_meta_bytes: 512, prefault: true, ipc_enabled: true };
        let (w, r, ctrl) = (ShmPool::create(&cfg).unwrap(), ShmPool::attach(&name, true).unwrap(), ShmPool::attach_control(&name).unwrap());
        w.publish_ipc_writer(100, 0, [0x11u8; IPC_UUID_BYTES], 8192, 4096, [0x22u8; IPC_HANDLE_BYTES], &[0x33u8; 2 * IPC_HANDLE_BYTES]).unwrap();

        let d0 = w.put_slices(b"shm_fan", b"m0", &[b"hello"], 0, 0, 0b11).unwrap();
        assert_eq!(d0.reader, WILDCARD_READER);
        let p0 = r.claim_by_descriptor(&d0, 0).unwrap().unwrap();
        let g = r.wakeup_generation();
        assert!(ctrl.cancel_slot(d0.slot, d0.generation, 0b11).unwrap());
        assert_ne!(r.wakeup_generation(), g);
        assert!(!ctrl.cancel_slot(d0.slot, d0.generation, 0b11).unwrap());
        assert!(r.claim_by_descriptor(&d0, 1).unwrap().is_none());
        assert_eq!((w.stats().claimed_slots, p0.payload_bytes()), (1, &b"hello"[..]));
        drop(p0);
        assert_eq!(w.stats().free_slots, 2);

        let d0_reused = w.put_slices(b"shm_new", b"", &[b"world"], 0, 0, 0b01).unwrap();
        assert_eq!(d0_reused.reader, 0);
        assert!(!ctrl.cancel_slot(d0.slot, d0.generation, 0xFF).unwrap());
        let p_new = r.claim_by_descriptor(&d0_reused, 0).unwrap().unwrap();
        assert_eq!(p_new.payload_bytes(), b"world");
        drop(p_new);

        let ((s0, dm0), (s1, dm1)) = (w.reserve_ipc_slot().unwrap(), w.reserve_ipc_slot().unwrap());
        assert_eq!((dm0, dm1), (0, 0));
        let d_ipc0 = w.commit_ipc_slot(s0, b"ipc_c", b"mc", 5, 0, 0b01, 1024).unwrap();
        let d_ipc1 = w.commit_ipc_slot(s1, b"ipc_p", b"mp", 5, 0, 0b01, 1024).unwrap();
        assert!(matches!(w.reserve_ipc_slot(), Err(ConnectorError::PoolFull)));

        let pin_ipc0 = r.claim_by_descriptor(&d_ipc0, 0).unwrap().unwrap();
        assert!(!ctrl.cancel_slot(d_ipc0.slot, d_ipc0.generation, 0xFF).unwrap());
        assert!(ctrl.cancel_slot(d_ipc1.slot, d_ipc1.generation, 0xFF).unwrap());
        assert_eq!((w.stats().free_slots, w.stats().claimed_slots), (1, 1));
        let (reclaimed_slot, reclaimed_done) = w.reserve_ipc_slot().unwrap();
        assert_eq!((reclaimed_slot, reclaimed_done), (s1, 0));
        w.abort_ipc_slot(reclaimed_slot).unwrap();
        pin_ipc0.complete_ipc().unwrap();
        drop((pin_ipc0, ctrl));
        assert!(std::path::Path::new(&format!("/dev/shm{name}")).exists() && !w.is_closed());
    }

    #[test]
    fn claim_by_descriptor_checked_key_mismatch_wildcard_and_errors() {
        let name = uname("checked");
        let cfg = ShmPoolConfig { shm_name: name.clone(), num_slots: 2, slot_payload_bytes: 256, slot_meta_bytes: 512, prefault: true, ipc_enabled: false };
        let (w, r) = (ShmPool::create(&cfg).unwrap(), ShmPool::attach(&name, true).unwrap());

        let d_single = w.put_slices(b"req_one", b"m1", &[b"abc"], 0, 0, 0b01).unwrap();
        let enc_single = d_single.encode();
        assert!(r.claim_by_descriptor_checked(&enc_single, 0, Some(b"wrong_key")).unwrap().is_none());
        assert_eq!((w.stats().claimed_slots, w.stats().pending_slots), (0, 1));
        assert!(matches!(r.claim_by_descriptor_checked(&enc_single, 1, Some(b"req_one")), Err(ConnectorError::InvalidDescriptor(_))));
        let p = r.claim_by_descriptor_checked(&enc_single, 0, Some(b"req_one")).unwrap().unwrap();
        assert_eq!(p.payload_bytes(), b"abc");
        assert!(r.claim_by_descriptor_checked(&enc_single, 0, Some(b"req_one")).unwrap().is_none());
        drop(p);

        let d_fan = w.put_slices(b"req_fan", b"m2", &[b"xyz"], 0, 0, 0b11).unwrap();
        let enc_fan = d_fan.encode();
        let p0 = r.claim_by_descriptor_checked(&enc_fan, 0, Some(b"req_fan")).unwrap().unwrap();
        let p1 = r.claim_by_descriptor_checked(&enc_fan, 1, Some(b"req_fan")).unwrap().unwrap();
        assert_eq!((d_fan.reader, p0.payload_bytes(), p1.payload_bytes()), (WILDCARD_READER, &b"xyz"[..], &b"xyz"[..]));
        drop((p0, p1));

        let mut bad_pool = enc_fan;
        bad_pool[8] ^= 0xFF;
        assert!(matches!(r.claim_by_descriptor_checked(&bad_pool, 0, Some(b"req_fan")), Err(ConnectorError::InvalidDescriptor(_))));
        assert!(matches!(r.claim_by_descriptor_checked(&enc_fan[..16], 0, None), Err(ConnectorError::InvalidDescriptor(_))));
    }

    #[test]
    fn ipc_teardown_stopping_reader_closed_and_futex_wakeup() {
        let name = uname("ipc_teardown");
        let cfg = ShmPoolConfig {
            shm_name: name.clone(),
            num_slots: 2,
            slot_payload_bytes: 256,
            slot_meta_bytes: 512,
            prefault: true,
            ipc_enabled: true,
        };
        let w = Arc::new(ShmPool::create(&cfg).unwrap());
        let r = Arc::new(ShmPool::attach(&name, true).unwrap());
        let rh = [0x22u8; 2 * IPC_HANDLE_BYTES];
        let dh = [0x44u8; 2 * IPC_HANDLE_BYTES];
        w.publish_ipc_writer(100, 0, [0x33u8; IPC_UUID_BYTES], 8192, 4096, [0x11u8; IPC_HANDLE_BYTES], &rh)
            .unwrap();
        r.publish_ipc_reader(0, 200, 1, [0x55u8; IPC_UUID_BYTES], &dh).unwrap();
        assert!(!w.is_ipc_stopping() && !r.is_ipc_stopping() && !r.is_closed());
        assert_eq!(w.ipc_reader_info(0).unwrap().state, IPC_READER_READY);

        let r_gen = r.wakeup_generation();
        w.mark_ipc_stopping();
        assert!(w.is_ipc_stopping() && r.is_ipc_stopping());
        assert!(!w.is_closed() && r.is_closed());
        assert!(r.wait_for_change(r_gen, Duration::from_millis(100)));
        assert!(!r.wait_for_change(r.wakeup_generation(), Duration::from_secs(2)));
        assert!(matches!(w.put_slices(b"k", b"", &[b"a"], 0, 0, 1), Err(ConnectorError::PoolClosed)));
        assert!(matches!(w.reserve_ipc_slot(), Err(ConnectorError::PoolClosed)));
        assert!(matches!(
            r.publish_ipc_reader(1, 201, 1, [0x66u8; IPC_UUID_BYTES], &dh),
            Err(ConnectorError::PoolClosed)
        ));
        assert_eq!(w.ipc_reader_info(1).unwrap().state, IPC_READER_CLOSED);
        assert!(matches!(r.begin_ipc_reader_attach(2, 202), Err(ConnectorError::PoolClosed)));
        assert_eq!(w.ipc_reader_info(2).unwrap().state, IPC_READER_CLOSED);

        let w_gen = w.wakeup_generation();
        let w_wait = Arc::clone(&w);
        let waiter = std::thread::spawn(move || {
            let t0 = Instant::now();
            let woke = w_wait.wait_for_change(w_gen, Duration::from_secs(2));
            (woke, t0.elapsed())
        });
        std::thread::sleep(Duration::from_millis(25));
        r.mark_ipc_reader_closed(0).unwrap();
        let (woke, elapsed) = waiter.join().unwrap();
        assert!(woke && elapsed < Duration::from_millis(500));
        assert_eq!(w.ipc_reader_info(0).unwrap().state, IPC_READER_CLOSED);

        let gen_after = w.wakeup_generation();
        r.mark_ipc_reader_closed(0).unwrap();
        assert_eq!(w.wakeup_generation(), gen_after);
        assert!(matches!(r.mark_ipc_reader_closed(8), Err(ConnectorError::InvalidArgument(_))));

        let non_ipc_name = uname("non_ipc_teardown");
        let non_ipc = ShmPool::create(&ShmPoolConfig {
            shm_name: non_ipc_name,
            num_slots: 1,
            slot_payload_bytes: 256,
            slot_meta_bytes: 512,
            prefault: false,
            ipc_enabled: false,
        })
        .unwrap();
        non_ipc.mark_ipc_stopping();
        assert!(!non_ipc.is_ipc_stopping());
        assert!(matches!(non_ipc.mark_ipc_reader_closed(0), Err(ConnectorError::InvalidArgument(_))));
        r.close();
        w.close();
    }
}
