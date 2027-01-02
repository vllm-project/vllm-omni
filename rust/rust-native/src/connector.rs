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

use rust_omni::distributed::omni_connectors::shm::{ShmPool, ShmPoolConfig, SlotPin};
use rust_omni::distributed::omni_connectors::{ConnectorError, TransferDescriptor};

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

    fn metadata_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, self.pin()?.metadata_bytes()))
    }
    fn copy_payload_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, self.pin()?.payload_bytes()))
    }
    fn slice_exporter(&self, offset: usize, len: usize) -> PyResult<ShmSliceExporter> {
        let pin = self.pin()?;
        let end = offset.checked_add(len).ok_or_else(|| PyValueError::new_err("slice range overflow"))?;
        if end > pin.payload_len() {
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
    #[pyo3(signature = (shm_name, num_slots, slot_payload_bytes, slot_meta_bytes=4096, prefault=true))]
    fn create(
        py: Python<'_>, shm_name: &str, num_slots: usize, slot_payload_bytes: usize, slot_meta_bytes: usize, prefault: bool,
    ) -> PyResult<Self> {
        let cfg = ShmPoolConfig { shm_name: shm_name.to_string(), num_slots, slot_payload_bytes, slot_meta_bytes, prefault };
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

    #[pyo3(signature = (descriptor_bytes, reader_id=0))]
    fn claim_by_descriptor(&self, descriptor_bytes: &[u8], reader_id: u8) -> PyResult<Option<PyShmReadLease>> {
        let desc = TransferDescriptor::decode(descriptor_bytes).map_err(to_py_err)?;
        Ok(self.active()?.claim_by_descriptor(&desc, reader_id).map_err(to_py_err)?.map(|p| PyShmReadLease { pin: Some(p) }))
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

pub fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRustShmPool>()?;
    m.add_class::<PyShmReadLease>()?;
    m.add_class::<ShmSliceExporter>()?;
    Ok(())
}
