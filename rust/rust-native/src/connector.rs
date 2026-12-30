// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use rust_omni::distributed::omni_connectors::kv_sg::{KvSgManifest, KV_SG_ALIGN, KV_SG_FLAG_SHM};
use rust_omni::distributed::omni_connectors::lease::{
    RegisterOutcome, RequestLeaseTracker, DEFAULT_TOMBSTONE_CAPACITY,
};
use rust_omni::distributed::omni_connectors::rdma::decode_rdma_frame as decode_rdma_frame_rs;
use rust_omni::distributed::omni_connectors::remote_slab::{AckOutcome, RemoteSlabPool};
use rust_omni::distributed::omni_connectors::shm::{
    ShmPool, ShmPoolConfig, SlotPin, IPC_HANDLE_BYTES, IPC_UUID_BYTES,
};
use rust_omni::distributed::omni_connectors::{ConnectorError, TransferKind};

const MAX_TIMEOUT_SECS: f64 = 86_400.0 * 365.0;

fn to_py_err(err: ConnectorError) -> PyErr {
    match err {
        ConnectorError::PoolFull => PyMemoryError::new_err(err.to_string()),
        ConnectorError::PayloadTooLarge { .. }
        | ConnectorError::MetadataTooLarge { .. }
        | ConnectorError::InvalidDescriptor(_)
        | ConnectorError::InvalidArgument(_) => PyValueError::new_err(err.to_string()),
        ConnectorError::PoolClosed
        | ConnectorError::GenerationExhausted
        | ConnectorError::IpcPoisoned
        | ConnectorError::Io(_) => PyRuntimeError::new_err(err.to_string()),
    }
}

#[pyclass(name = "_ShmSliceExporter")]
struct ShmSliceExporter {
    pin: Arc<SlotPin>,
    offset: usize,
    len: usize,
    shape: [isize; 1],
    strides: [isize; 1],
}

#[pymethods]
impl ShmSliceExporter {
    unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("null Py_buffer"));
        }
        if (flags & ffi::PyBUF_WRITABLE) != 0 {
            return Err(PyBufferError::new_err("SHM lease buffer is read-only"));
        }
        let this = slf.borrow();
        let data_ptr = if this.len == 0 {
            this.pin.payload_ptr() as *mut c_void
        } else {
            this.pin.payload_ptr().add(this.offset) as *mut c_void
        };
        let (shape_ptr, strides_ptr, len) = (
            this.shape.as_ptr() as *mut isize,
            this.strides.as_ptr() as *mut isize,
            this.len as isize,
        );
        drop(this);

        (*view).buf = data_ptr;
        (*view).obj = slf.into_ptr();
        (*view).len = len;
        (*view).readonly = 1;
        (*view).itemsize = 1;
        (*view).format = if (flags & ffi::PyBUF_FORMAT) != 0 {
            c"B".as_ptr() as *mut c_char
        } else {
            ptr::null_mut()
        };
        (*view).ndim = 1;
        (*view).shape = if (flags & ffi::PyBUF_ND) != 0 { shape_ptr } else { ptr::null_mut() };
        (*view).strides = if (flags & ffi::PyBUF_STRIDES) != 0 { strides_ptr } else { ptr::null_mut() };
        (*view).suboffsets = ptr::null_mut();
        (*view).internal = ptr::null_mut();
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {}
}

#[pyclass(name = "ShmReadLease")]
pub struct PyShmReadLease {
    pin: Option<Arc<SlotPin>>,
}

impl PyShmReadLease {
    fn pin(&self) -> PyResult<&Arc<SlotPin>> {
        self.pin.as_ref().ok_or_else(|| PyRuntimeError::new_err("ShmReadLease already released"))
    }
}

#[pymethods]
impl PyShmReadLease {
    #[getter] fn is_released(&self) -> bool { self.pin.is_none() }
    #[getter] fn payload_len(&self) -> PyResult<usize> { Ok(self.pin()?.payload_len()) }
    #[getter] fn codec(&self) -> PyResult<u16> { Ok(self.pin()?.codec()) }
    #[getter] fn flags(&self) -> PyResult<u16> { Ok(self.pin()?.flags()) }
    #[getter] fn generation(&self) -> PyResult<u64> { Ok(self.pin()?.generation()) }
    #[getter] fn slot(&self) -> PyResult<usize> { Ok(self.pin()?.slot_idx()) }
    #[getter] fn is_ipc(&self) -> PyResult<bool> { Ok(self.pin()?.kind() == TransferKind::Ipc) }

    fn complete_ipc(&self) -> PyResult<()> {
        self.pin()?.complete_ipc().map_err(to_py_err)
    }

    fn metadata_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, self.pin()?.metadata_bytes()))
    }
    fn copy_payload_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, self.pin()?.payload_bytes()))
    }
    fn slice_exporter(&self, offset: usize, len: usize) -> PyResult<ShmSliceExporter> {
        let pin = self.pin()?;
        let end = offset.checked_add(len).ok_or_else(|| PyValueError::new_err("slice range overflow"))?;
        if end > pin.host_payload_len() {
            return Err(PyValueError::new_err("slice exceeds slot payload bounds"));
        }
        Ok(ShmSliceExporter { pin: Arc::clone(pin), offset, len, shape: [len as isize], strides: [1] })
    }
    fn release(&mut self) { self.pin = None; }
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }
    fn __exit__(&mut self, _t: Option<&Bound<'_, PyAny>>, _v: Option<&Bound<'_, PyAny>>, _tb: Option<&Bound<'_, PyAny>>) {
        self.release();
    }
}

struct SendRawSlice(*const u8, usize);
unsafe impl Send for SendRawSlice {}
unsafe impl Sync for SendRawSlice {}

#[pyclass(name = "RustShmPool")]
pub struct PyRustShmPool {
    pool: Mutex<Option<Arc<ShmPool>>>,
    cached_pool_id: [u8; 16],
}

impl PyRustShmPool {
    fn snapshot(&self) -> Option<Arc<ShmPool>> {
        self.pool.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(Arc::clone)
    }

    fn active(&self) -> PyResult<Arc<ShmPool>> {
        self.snapshot().ok_or_else(|| to_py_err(ConnectorError::PoolClosed))
    }
}

#[pymethods]
impl PyRustShmPool {
    #[staticmethod]
    #[pyo3(signature = (shm_name, num_slots, slot_payload_bytes, slot_meta_bytes=4096, prefault=true, ipc_enabled=false))]
    fn create(
        py: Python<'_>, shm_name: &str, num_slots: usize, slot_payload_bytes: usize, slot_meta_bytes: usize, prefault: bool, ipc_enabled: bool,
    ) -> PyResult<Self> {
        let cfg = ShmPoolConfig { shm_name: shm_name.to_string(), num_slots, slot_payload_bytes, slot_meta_bytes, prefault, ipc_enabled };
        let pool = py.allow_threads(move || ShmPool::create(&cfg)).map_err(to_py_err)?;
        let cached_pool_id = pool.pool_id();
        Ok(Self { pool: Mutex::new(Some(Arc::new(pool))), cached_pool_id })
    }

    #[staticmethod]
    #[pyo3(signature = (shm_name, prefault=true))]
    fn attach(py: Python<'_>, shm_name: &str, prefault: bool) -> PyResult<Self> {
        let name = shm_name.to_string();
        let pool = py.allow_threads(move || ShmPool::attach(&name, prefault)).map_err(to_py_err)?;
        let cached_pool_id = pool.pool_id();
        Ok(Self { pool: Mutex::new(Some(Arc::new(pool))), cached_pool_id })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (key, metadata, buffers, codec=0, flags=0, reader_mask=1))]
    fn put_buffers<'py>(
        &self, py: Python<'py>, key: &[u8], metadata: &[u8], buffers: Vec<Bound<'py, PyAny>>, codec: u16, flags: u16, reader_mask: u8,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let pool = self.active()?;
        let mut guards: Vec<PyBuffer<u8>> = Vec::with_capacity(buffers.len());
        let mut raw_slices: Vec<SendRawSlice> = Vec::with_capacity(buffers.len());
        for obj in buffers {
            let buf = PyBuffer::<u8>::get(&obj)?;
            if !buf.is_c_contiguous() {
                return Err(PyValueError::new_err("input buffer must be C-contiguous"));
            }
            raw_slices.push(SendRawSlice(buf.buf_ptr() as *const u8, buf.len_bytes()));
            guards.push(buf);
        }
        let desc = py.allow_threads(move || {
            let slices: Vec<&[u8]> = raw_slices
                .iter()
                .map(|s| if s.1 == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(s.0, s.1) } })
                .collect();
            pool.put_slices(key, metadata, &slices, codec, flags, reader_mask)
        }).map_err(to_py_err)?;
        drop(guards);
        Ok(PyBytes::new(py, &desc.encode()))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (key, buffers, num_layers, entries_meta, side_meta=None, reader_mask=1, codec=6, flags=0))]
    fn put_kv_sg<'py>(
        &self,
        py: Python<'py>,
        key: &[u8],
        buffers: Vec<Bound<'py, PyAny>>,
        num_layers: u32,
        entries_meta: Vec<(u32, u8, u8, Vec<u64>)>,
        side_meta: Option<&[u8]>,
        reader_mask: u8,
        codec: u16,
        flags: u16,
    ) -> PyResult<Bound<'py, PyBytes>> {
        static ZERO_PAD: [u8; KV_SG_ALIGN as usize] = [0u8; KV_SG_ALIGN as usize];
        if buffers.len() != entries_meta.len() {
            return Err(PyValueError::new_err("buffers and entries_meta length mismatch"));
        }
        let pool = self.active()?;
        let manifest = KvSgManifest::build(
            num_layers,
            KV_SG_FLAG_SHM,
            &entries_meta,
            side_meta.unwrap_or(&[]).to_vec(),
        )
        .map_err(to_py_err)?;
        let meta_bytes = manifest.encode().map_err(to_py_err)?;
        let mut guards: Vec<PyBuffer<u8>> = Vec::with_capacity(buffers.len());
        let mut raw_slices: Vec<SendRawSlice> = Vec::with_capacity(buffers.len() * 2);
        let mut cursor = 0u64;
        for (obj, entry) in buffers.into_iter().zip(manifest.entries.iter()) {
            let buf = PyBuffer::<u8>::get(&obj)?;
            if !buf.is_c_contiguous() {
                return Err(PyValueError::new_err("input buffer must be C-contiguous"));
            }
            if buf.len_bytes() as u64 != entry.nbytes {
                return Err(PyValueError::new_err("input buffer byte length mismatch"));
            }
            if entry.offset > cursor {
                let pad = (entry.offset - cursor) as usize;
                raw_slices.push(SendRawSlice(ZERO_PAD.as_ptr(), pad));
            }
            if entry.nbytes > 0 {
                raw_slices.push(SendRawSlice(buf.buf_ptr() as *const u8, buf.len_bytes()));
            }
            cursor = entry.offset + entry.nbytes;
            guards.push(buf);
        }
        let desc = py
            .allow_threads(move || {
                let slices: Vec<&[u8]> = raw_slices
                    .iter()
                    .map(|s| if s.1 == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(s.0, s.1) } })
                    .collect();
                pool.put_slices(key, &meta_bytes, &slices, codec, flags, reader_mask)
            })
            .map_err(to_py_err)?;
        drop(guards);
        Ok(PyBytes::new(py, &desc.encode()))
    }

    #[pyo3(signature = (descriptor_bytes, reader_id=0, expected_key=None))]
    fn claim_by_descriptor(
        &self,
        descriptor_bytes: &[u8],
        reader_id: u16,
        expected_key: Option<&[u8]>,
    ) -> PyResult<Option<PyShmReadLease>> {
        Ok(self
            .active()?
            .claim_by_descriptor_checked(descriptor_bytes, reader_id, expected_key)
            .map_err(to_py_err)?
            .map(|p| PyShmReadLease { pin: Some(p) }))
    }

    #[pyo3(signature = (slot_idx, generation, reader_mask=0xFF))]
    fn cancel_slot(&self, slot_idx: u32, generation: u64, reader_mask: u8) -> PyResult<bool> {
        self.active()?.cancel_slot(slot_idx, generation, reader_mask).map_err(to_py_err)
    }

    #[pyo3(signature = (key, reader_id=0))]
    fn claim_by_key<'py>(&self, py: Python<'py>, key: &[u8], reader_id: u8) -> PyResult<Option<(PyShmReadLease, Bound<'py, PyBytes>)>> {
        let res = self.active()?.claim_by_key(key, reader_id).map_err(to_py_err)?;
        Ok(res.map(|(pin, desc)| (PyShmReadLease { pin: Some(pin) }, PyBytes::new(py, &desc.encode()))))
    }

    fn cancel_key(&self, key: &[u8]) -> bool {
        self.snapshot().is_some_and(|p| p.cancel_key(key))
    }
    fn cancel_prefix(&self, prefix: &[u8]) -> usize {
        self.snapshot().map_or(0, |p| p.cancel_prefix(prefix))
    }
    fn wakeup_generation(&self) -> u32 {
        self.snapshot().map_or(0, |p| p.wakeup_generation())
    }
    fn is_closed(&self) -> bool {
        self.snapshot().is_none_or(|p| p.is_closed())
    }
    fn has_ipc(&self) -> bool { self.snapshot().is_some_and(|p| p.has_ipc()) }
    fn num_slots(&self) -> usize { self.snapshot().map_or(0, |p| p.num_slots()) }
    fn is_ipc_poisoned(&self) -> bool { self.snapshot().is_none_or(|p| p.is_ipc_poisoned()) }
    fn poison_ipc(&self) { if let Some(p) = self.snapshot() { p.poison_ipc(); } }
    fn is_ipc_stopping(&self) -> bool { self.snapshot().is_some_and(|p| p.is_ipc_stopping()) }
    fn mark_ipc_stopping(&self) { if let Some(p) = self.snapshot() { p.mark_ipc_stopping(); } }
    fn begin_ipc_reader_attach(&self, reader_id: u8, reader_pid: u32) -> PyResult<()> {
        self.active()?.begin_ipc_reader_attach(reader_id, reader_pid).map_err(to_py_err)
    }
    fn mark_ipc_reader_closed(&self, reader_id: u8) -> PyResult<()> {
        self.active()?.mark_ipc_reader_closed(reader_id).map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_ipc_writer(&self, writer_pid: u32, device_index: u32, writer_uuid: &[u8], slab_bytes: u64, slab_slot_bytes: u64, mem_handle: &[u8], ready_event_handles: &[u8]) -> PyResult<()> {
        let uuid: [u8; IPC_UUID_BYTES] = writer_uuid.try_into().map_err(|_| PyValueError::new_err("writer_uuid must be 16 bytes"))?;
        let mh: [u8; IPC_HANDLE_BYTES] = mem_handle.try_into().map_err(|_| PyValueError::new_err("mem_handle must be 64 bytes"))?;
        self.active()?.publish_ipc_writer(writer_pid, device_index, uuid, slab_bytes, slab_slot_bytes, mh, ready_event_handles).map_err(to_py_err)
    }
    fn ipc_writer_info<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(i) = self.active()?.ipc_writer_info() else { return Ok(None); };
        let d = PyDict::new(py);
        d.set_item("writer_pid", i.writer_pid)?; d.set_item("device_index", i.device_index)?;
        d.set_item("writer_uuid", PyBytes::new(py, &i.writer_uuid))?; d.set_item("slab_bytes", i.slab_bytes)?;
        d.set_item("slab_slot_bytes", i.slab_slot_bytes)?; d.set_item("mem_handle", PyBytes::new(py, &i.mem_handle))?;
        d.set_item("ready_event_handles", PyBytes::new(py, &i.ready_event_handles))?;
        Ok(Some(d))
    }
    fn publish_ipc_reader(&self, reader_id: u8, reader_pid: u32, device_index: u32, reader_uuid: &[u8], done_event_handles: &[u8]) -> PyResult<()> {
        let uuid: [u8; IPC_UUID_BYTES] = reader_uuid.try_into().map_err(|_| PyValueError::new_err("reader_uuid must be 16 bytes"))?;
        self.active()?.publish_ipc_reader(reader_id, reader_pid, device_index, uuid, done_event_handles).map_err(to_py_err)
    }
    fn publish_ipc_reader_unavailable(&self, reader_id: u8, reader_pid: u32) -> PyResult<()> {
        self.active()?.publish_ipc_reader_unavailable(reader_id, reader_pid).map_err(to_py_err)
    }
    fn ipc_reader_info<'py>(&self, py: Python<'py>, reader_id: u8) -> PyResult<Bound<'py, PyDict>> {
        let (i, d) = (self.active()?.ipc_reader_info(reader_id).map_err(to_py_err)?, PyDict::new(py));
        d.set_item("state", i.state)?; d.set_item("reader_pid", i.reader_pid)?; d.set_item("device_index", i.device_index)?;
        d.set_item("reader_uuid", PyBytes::new(py, &i.reader_uuid))?; d.set_item("done_event_handles", PyBytes::new(py, &i.done_event_handles))?;
        Ok(d)
    }
    fn reserve_ipc_slot(&self) -> PyResult<(usize, u8)> { self.active()?.reserve_ipc_slot().map_err(to_py_err) }
    #[allow(clippy::too_many_arguments)]
    fn commit_ipc_slot<'py>(&self, py: Python<'py>, slot_idx: usize, key: &[u8], metadata: &[u8], codec: u16, flags: u16, reader_mask: u8, gpu_payload_bytes: u64) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.active()?.commit_ipc_slot(slot_idx, key, metadata, codec, flags, reader_mask, gpu_payload_bytes).map_err(to_py_err)?.encode()))
    }
    fn abort_ipc_slot(&self, slot_idx: usize) -> PyResult<()> { self.active()?.abort_ipc_slot(slot_idx).map_err(to_py_err) }

    fn wait_for_change(&self, py: Python<'_>, expected: u32, timeout_s: f64) -> PyResult<bool> {
        if !timeout_s.is_finite() || timeout_s < 0.0 {
            return Err(PyValueError::new_err("timeout_s must be finite and >= 0"));
        }
        let Some(pool) = self.snapshot() else { return Ok(false); };
        let dur = Duration::try_from_secs_f64(timeout_s.min(MAX_TIMEOUT_SECS))
            .map_err(|_| PyValueError::new_err("invalid timeout_s"))?;
        Ok(py.allow_threads(move || pool.wait_for_change(expected, dur)))
    }

    fn close(&self) {
        let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(pool) = pool {
            pool.close();
        }
    }

    #[getter]
    fn pool_id<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.cached_pool_id)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        if let Some(pool) = self.snapshot() {
            let s = pool.stats();
            d.set_item("num_slots", s.num_slots)?;
            d.set_item("free_slots", s.free_slots)?;
            d.set_item("pending_slots", s.pending_slots)?;
            d.set_item("claimed_slots", s.claimed_slots)?;
            d.set_item("slot_payload_bytes", s.slot_payload_bytes)?;
            d.set_item("slot_meta_bytes", s.slot_meta_bytes)?;
            d.set_item("total_bytes", s.total_bytes)?;
        }
        Ok(d)
    }
}

#[pyclass(name = "RustLeaseTracker")]
pub struct PyRustLeaseTracker {
    tracker: RequestLeaseTracker,
}

#[pymethods]
impl PyRustLeaseTracker {
    #[new]
    #[pyo3(signature = (tombstone_capacity=DEFAULT_TOMBSTONE_CAPACITY))]
    fn new(tombstone_capacity: usize) -> Self {
        Self { tracker: RequestLeaseTracker::new(tombstone_capacity) }
    }

    fn attach_pool(&self, py: Python<'_>, pool_name: &str) -> PyResult<bool> {
        let name = pool_name.to_string();
        py.allow_threads(|| self.tracker.attach_pool(&name)).map_err(to_py_err)
    }

    fn detach_pool(&self, pool_name: &str) -> bool {
        self.tracker.detach_pool(pool_name)
    }

    #[pyo3(signature = (request_id, pool_name, descriptor_bytes, reader_mask=0xFF))]
    fn register_descriptor<'py>(
        &self,
        py: Python<'py>,
        request_id: &str,
        pool_name: &str,
        descriptor_bytes: &[u8],
        reader_mask: u8,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (req_id, pool_name, desc_vec) = (request_id.to_string(), pool_name.to_string(), descriptor_bytes.to_vec());
        let outcome = py
            .allow_threads(move || self.tracker.register_descriptor(&req_id, &pool_name, &desc_vec, reader_mask))
            .map_err(to_py_err)?;
        let d = PyDict::new(py);
        match outcome {
            RegisterOutcome::Tracked => {
                d.set_item("tracked", true)?;
                d.set_item("cancelled_late_arrival", false)?;
                d.set_item("cancelled", false)?;
            }
            RegisterOutcome::CancelledLateArrival { cancelled } => {
                d.set_item("tracked", false)?;
                d.set_item("cancelled_late_arrival", true)?;
                d.set_item("cancelled", cancelled)?;
            }
        }
        Ok(d)
    }

    fn clear_tombstone(&self, request_id: &str) -> bool {
        self.tracker.clear_tombstone(request_id)
    }

    fn complete_request(&self, request_id: &str) -> usize {
        self.tracker.complete_request(request_id)
    }

    fn abort_request<'py>(&self, py: Python<'py>, request_id: &str) -> PyResult<Bound<'py, PyDict>> {
        let rep = self.tracker.abort_request(request_id);
        let d = PyDict::new(py);
        d.set_item("tracked_leases", rep.tracked_leases)?;
        d.set_item("cancelled_slots", rep.cancelled_slots)?;
        d.set_item("already_claimed_or_stale", rep.already_claimed_or_stale)?;
        d.set_item("errors", rep.errors)?;
        Ok(d)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.tracker.stats();
        let d = PyDict::new(py);
        d.set_item("active_requests", st.active_requests)?;
        d.set_item("active_leases", st.active_leases)?;
        d.set_item("tombstones", st.tombstones)?;
        d.set_item("attached_pools", st.attached_pools)?;
        Ok(d)
    }

    fn close(&self) {
        self.tracker.close();
    }
}

#[pyclass(name = "RustRemoteSlab")]
pub struct PyRustRemoteSlab {
    slab: RemoteSlabPool,
}

#[pymethods]
impl PyRustRemoteSlab {
    #[new]
    #[pyo3(signature = (base_addr, slot_bytes, num_slots, pool_id=None))]
    fn new(base_addr: u64, slot_bytes: u64, num_slots: u32, pool_id: Option<&[u8]>) -> PyResult<Self> {
        let parsed = pool_id
            .map(|b| b.try_into().map_err(|_| PyValueError::new_err("pool_id must be 16 bytes")))
            .transpose()?;
        Ok(Self { slab: RemoteSlabPool::new(base_addr, slot_bytes, num_slots, parsed).map_err(to_py_err)? })
    }

    #[getter] fn pool_id<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> { PyBytes::new(py, &self.slab.pool_id()) }
    #[getter] fn base_addr(&self) -> u64 { self.slab.base_addr() }
    #[getter] fn slot_bytes(&self) -> u64 { self.slab.slot_bytes() }
    #[getter] fn num_slots(&self) -> u32 { self.slab.num_slots() }

    fn reserve_slot(&self) -> PyResult<(u32, u64, u64, u64)> {
        let s = self.slab.reserve_slot().map_err(to_py_err)?;
        Ok((s.slot, s.generation, s.offset, s.addr))
    }
    fn abort_reserve(&self, slot: u32, generation: u64) -> PyResult<bool> {
        self.slab.abort_reserve(slot, generation).map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (slot, generation, payload_bytes, reader_mask, deadline_ns=0, codec=0, flags=0, endpoint=None, rkey=None, remote_addr=0))]
    fn commit_slot<'py>(
        &self, py: Python<'py>, slot: u32, generation: u64, payload_bytes: u64, reader_mask: u8,
        deadline_ns: u64, codec: u16, flags: u16, endpoint: Option<&[u8]>, rkey: Option<&[u8]>, remote_addr: u64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let frame = self.slab.commit_slot(
            slot, generation, payload_bytes, reader_mask, deadline_ns, codec, flags,
            endpoint.unwrap_or(&[]), rkey.unwrap_or(&[]), remote_addr,
        ).map_err(to_py_err)?;
        Ok(PyBytes::new(py, &frame))
    }

    fn begin_pull(&self, slot: u32, generation: u64, reader_id: u8) -> PyResult<Option<(u64, u64, u64)>> {
        match self.slab.begin_pull(slot, generation, reader_id) {
            Ok(g) => Ok(Some((g.offset, g.addr, g.payload_bytes))),
            Err(ConnectorError::InvalidDescriptor(_)) => Ok(None),
            Err(e) => Err(to_py_err(e)),
        }
    }
    fn ack_pull(&self, slot: u32, generation: u64, reader_id: u8) -> PyResult<&'static str> {
        match self.slab.ack_pull(slot, generation, reader_id).map_err(to_py_err)? {
            AckOutcome::Released => Ok("released"),
            AckOutcome::Remaining => Ok("remaining"),
            AckOutcome::StaleOrDuplicate => Ok("stale_or_duplicate"),
        }
    }
    fn quarantine_slot(&self, slot: u32, generation: u64) -> PyResult<bool> {
        self.slab.quarantine_slot(slot, generation).map_err(to_py_err)
    }
    #[pyo3(signature = (slot, generation, reader_mask=0xFF))]
    fn cancel_slot(&self, slot: u32, generation: u64, reader_mask: u8) -> PyResult<bool> {
        self.slab.cancel_slot(slot, generation, reader_mask).map_err(to_py_err)
    }
    fn reap_expired_pending(&self, now_ns: u64) -> usize { self.slab.reap_expired_pending(now_ns) }

    #[pyo3(signature = (reader_id, dma_stopped_confirmed=false))]
    fn evict_reader<'py>(&self, py: Python<'py>, reader_id: u8, dma_stopped_confirmed: bool) -> PyResult<Bound<'py, PyDict>> {
        let rep = self.slab.evict_reader(reader_id, dma_stopped_confirmed).map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("cancelled_pending", rep.cancelled_pending)?;
        d.set_item("cleared_in_flight", rep.cleared_in_flight)?;
        d.set_item("quarantined_slots", rep.quarantined_slots)?;
        Ok(d)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (st, d) = (self.slab.stats(), PyDict::new(py));
        for (k, v) in [
            ("free", st.free), ("reserved", st.reserved), ("pending", st.pending),
            ("in_flight", st.in_flight), ("quarantined", st.quarantined), ("total", st.total),
        ] { d.set_item(k, v)?; }
        Ok(d)
    }
}

#[pyfunction]
fn decode_rdma_frame<'py>(py: Python<'py>, frame_bytes: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let ((desc, ext), d) = (decode_rdma_frame_rs(frame_bytes).map_err(to_py_err)?, PyDict::new(py));
    d.set_item("kind", desc.kind as u8)?; d.set_item("flags", desc.flags)?;
    d.set_item("pool_id", PyBytes::new(py, &desc.pool_id))?; d.set_item("generation", desc.generation)?;
    d.set_item("slot", desc.slot)?; d.set_item("reader", desc.reader)?;
    d.set_item("codec", desc.codec)?; d.set_item("payload_offset", desc.payload_offset)?;
    d.set_item("payload_bytes", desc.payload_bytes)?; d.set_item("metadata_bytes", desc.metadata_bytes)?;
    d.set_item("extension_bytes", desc.extension_bytes)?; d.set_item("ext_version", ext.version)?;
    d.set_item("ext_flags", ext.flags)?; d.set_item("remote_addr", ext.remote_addr)?;
    d.set_item("remote_len", ext.remote_len)?; d.set_item("endpoint", PyBytes::new(py, &ext.endpoint))?;
    d.set_item("rkey", PyBytes::new(py, &ext.rkey))?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (num_layers, entries, side_meta=None, flags=0))]
fn encode_kv_sg_manifest<'py>(
    py: Python<'py>,
    num_layers: u32,
    entries: Vec<(u32, u8, u8, Vec<u64>)>,
    side_meta: Option<&[u8]>,
    flags: u8,
) -> PyResult<(Bound<'py, PyBytes>, u64, Vec<u64>)> {
    let manifest = KvSgManifest::build(num_layers, flags, &entries, side_meta.unwrap_or(&[]).to_vec())
        .map_err(to_py_err)?;
    let encoded = manifest.encode().map_err(to_py_err)?;
    let offsets = manifest.entries.iter().map(|e| e.offset).collect();
    Ok((PyBytes::new(py, &encoded), manifest.total_payload_bytes, offsets))
}

type DecodedKvSgEntry = (u32, u8, u8, Vec<u64>, u64, u64);
type DecodedKvSgManifest<'py> = (u32, u8, u64, Vec<DecodedKvSgEntry>, Bound<'py, PyBytes>);

#[pyfunction]
#[pyo3(signature = (meta_bytes, expected_payload_bytes=None))]
fn decode_kv_sg_manifest<'py>(
    py: Python<'py>,
    meta_bytes: &[u8],
    expected_payload_bytes: Option<u64>,
) -> PyResult<DecodedKvSgManifest<'py>> {
    let manifest = KvSgManifest::decode(meta_bytes, expected_payload_bytes).map_err(to_py_err)?;
    let entries = manifest
        .entries
        .into_iter()
        .map(|e| (e.layer_idx, e.kind, e.dtype_id, e.dims, e.offset, e.nbytes))
        .collect();
    Ok((
        manifest.num_layers,
        manifest.flags,
        manifest.total_payload_bytes,
        entries,
        PyBytes::new(py, &manifest.side_meta),
    ))
}

pub fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRustShmPool>()?;
    m.add_class::<PyShmReadLease>()?;
    m.add_class::<ShmSliceExporter>()?;
    m.add_class::<PyRustLeaseTracker>()?;
    m.add_class::<PyRustRemoteSlab>()?;
    m.add_function(wrap_pyfunction!(decode_rdma_frame, m)?)?;
    m.add_function(wrap_pyfunction!(encode_kv_sg_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(decode_kv_sg_manifest, m)?)?;
    Ok(())
}
