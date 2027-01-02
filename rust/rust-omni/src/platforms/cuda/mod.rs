// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{CStr, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::dynlib::Library;
use super::{
    Capability, DeviceBackend, DeviceCaps, DeviceError, DeviceId, DeviceKind, DeviceResult,
};

mod copy;
mod ipc;
mod memory;
mod scope;
mod stream;

#[cfg(test)]
mod copy_tests;
#[cfg(test)]
mod ipc_tests;
#[cfg(test)]
mod stream_tests;
#[cfg(test)]
mod tests;

pub use copy::CopySpan;
pub use ipc::{EventHandle, IpcBuffer, Mapping, MemHandle, ProducerEvent, ReaderEvent};
pub use memory::DeviceBuffer;
pub use stream::{CudaEvent, CudaStream, StreamRef};

pub(super) const CUDA_ERROR_NOT_READY: c_int = 600;
const CUDART: &[&CStr] = &[
    c"libcudart.so.13",
    c"libcudart.so.12",
    c"libcudart.so.11.0",
    c"libcudart.so",
];
const DRIVER: &[&CStr] = &[c"libcuda.so.1"];

pub(super) type Handle = *mut c_void;

pub(super) struct CoreApi {
    pub(super) get_device_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    pub(super) get_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    pub(super) set_device: unsafe extern "C" fn(c_int) -> c_int,
    pub(super) can_access_peer: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    pub(super) last_error: unsafe extern "C" fn() -> c_int,
    pub(super) stream_create: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int,
    pub(super) stream_destroy: unsafe extern "C" fn(Handle) -> c_int,
    pub(super) stream_synchronize: unsafe extern "C" fn(Handle) -> c_int,
    pub(super) stream_wait: unsafe extern "C" fn(Handle, Handle, c_uint) -> c_int,
    pub(super) event_create: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int,
    pub(super) event_destroy: unsafe extern "C" fn(Handle) -> c_int,
    pub(super) event_record: unsafe extern "C" fn(Handle, Handle) -> c_int,
    pub(super) event_query: unsafe extern "C" fn(Handle) -> c_int,
    pub(super) event_synchronize: unsafe extern "C" fn(Handle) -> c_int,
    pub(super) cu_init: unsafe extern "C" fn(c_uint) -> c_int,
    pub(super) cu_device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int,
    pub(super) cu_device_get_uuid: unsafe extern "C" fn(*mut [u8; 16], c_int) -> c_int,
}

impl CoreApi {
    fn load(rt: &Library, drv: &Library) -> DeviceResult<Self> {
        unsafe {
            Ok(Self {
                get_device_count: rt.load_fn(c"cudaGetDeviceCount")?,
                get_device: rt.load_fn(c"cudaGetDevice")?,
                set_device: rt.load_fn(c"cudaSetDevice")?,
                can_access_peer: rt.load_fn(c"cudaDeviceCanAccessPeer")?,
                last_error: rt.load_fn(c"cudaGetLastError")?,
                stream_create: rt.load_fn(c"cudaStreamCreateWithFlags")?,
                stream_destroy: rt.load_fn(c"cudaStreamDestroy")?,
                stream_synchronize: rt.load_fn(c"cudaStreamSynchronize")?,
                stream_wait: rt.load_fn(c"cudaStreamWaitEvent")?,
                event_create: rt.load_fn(c"cudaEventCreateWithFlags")?,
                event_destroy: rt.load_fn(c"cudaEventDestroy")?,
                event_record: rt.load_fn(c"cudaEventRecord")?,
                event_query: rt.load_fn(c"cudaEventQuery")?,
                event_synchronize: rt.load_fn(c"cudaEventSynchronize")?,
                cu_init: drv.load_fn(c"cuInit")?,
                cu_device_get: drv.load_fn(c"cuDeviceGet")?,
                cu_device_get_uuid: drv.load_fn(c"cuDeviceGetUuid_v2")?,
            })
        }
    }
}

fn check_cuda_allow(
    last_fn: unsafe extern "C" fn() -> c_int,
    op: &'static str,
    code: c_int,
    allowed: c_int,
) -> DeviceResult<bool> {
    if code == 0 {
        return Ok(true);
    }
    let p = unsafe { last_fn() };
    if allowed != 0 && code == allowed && (p == 0 || p == allowed) {
        return Ok(false);
    }
    Err(DeviceError::Cuda {
        op,
        code,
        last: (p != 0 && p != code).then_some(p),
    })
}

pub(super) struct D2dApi {
    pub(super) malloc: unsafe extern "C" fn(*mut Handle, usize) -> c_int,
    pub(super) free: unsafe extern "C" fn(Handle) -> c_int,
    pub(super) memcpy_async:
        unsafe extern "C" fn(Handle, *const c_void, usize, c_int, Handle) -> c_int,
}

impl D2dApi {
    fn load(rt: &Library) -> Result<Self, LibMissing> {
        unsafe {
            Ok(Self {
                malloc: rt.load_fn(c"cudaMalloc").map_err(LibMissing::from_err)?,
                free: rt.load_fn(c"cudaFree").map_err(LibMissing::from_err)?,
                memcpy_async: rt
                    .load_fn(c"cudaMemcpyAsync")
                    .map_err(LibMissing::from_err)?,
            })
        }
    }
}

pub(super) struct LibMissing {
    lib: String,
    symbol: Option<String>,
    detail: String,
}

impl LibMissing {
    pub(super) fn from_err(err: DeviceError) -> Self {
        match err {
            DeviceError::Library {
                lib,
                symbol,
                detail,
            } => Self {
                lib,
                symbol,
                detail,
            },
            other => Self {
                lib: "cuda".into(),
                symbol: None,
                detail: other.to_string(),
            },
        }
    }
    pub(super) fn to_error(&self) -> DeviceError {
        DeviceError::Library {
            lib: self.lib.clone(),
            symbol: self.symbol.clone(),
            detail: self.detail.clone(),
        }
    }
}

pub(super) struct IpcMemApi {
    pub(super) enable_peer: unsafe extern "C" fn(c_int, c_uint) -> c_int,
    pub(super) memset_async: unsafe extern "C" fn(Handle, c_int, usize, Handle) -> c_int,
    pub(super) get_mem_handle: unsafe extern "C" fn(*mut MemHandle, Handle) -> c_int,
    pub(super) open_mem_handle: unsafe extern "C" fn(*mut Handle, MemHandle, c_uint) -> c_int,
    pub(super) close_mem_handle: unsafe extern "C" fn(Handle) -> c_int,
}

impl IpcMemApi {
    fn load(rt: &Library) -> Result<Self, LibMissing> {
        unsafe {
            Ok(Self {
                enable_peer: rt
                    .load_fn(c"cudaDeviceEnablePeerAccess")
                    .map_err(LibMissing::from_err)?,
                memset_async: rt
                    .load_fn(c"cudaMemsetAsync")
                    .map_err(LibMissing::from_err)?,
                get_mem_handle: rt
                    .load_fn(c"cudaIpcGetMemHandle")
                    .map_err(LibMissing::from_err)?,
                open_mem_handle: rt
                    .load_fn(c"cudaIpcOpenMemHandle")
                    .map_err(LibMissing::from_err)?,
                close_mem_handle: rt
                    .load_fn(c"cudaIpcCloseMemHandle")
                    .map_err(LibMissing::from_err)?,
            })
        }
    }
}

pub(super) struct IpcEventApi {
    pub(super) get_event_handle: unsafe extern "C" fn(*mut EventHandle, Handle) -> c_int,
    pub(super) open_event_handle: unsafe extern "C" fn(*mut Handle, EventHandle) -> c_int,
}

impl IpcEventApi {
    fn load(rt: &Library) -> Result<Self, LibMissing> {
        unsafe {
            Ok(Self {
                get_event_handle: rt
                    .load_fn(c"cudaIpcGetEventHandle")
                    .map_err(LibMissing::from_err)?,
                open_event_handle: rt
                    .load_fn(c"cudaIpcOpenEventHandle")
                    .map_err(LibMissing::from_err)?,
            })
        }
    }
}

pub(super) struct CudaRuntime {
    pub(super) count: u32,
    pub(super) api: CoreApi,
    pub(super) d2d: Result<D2dApi, LibMissing>,
    pub(super) ipc_mem: Result<IpcMemApi, LibMissing>,
    pub(super) ipc_event: Result<IpcEventApi, LibMissing>,
    poisoned: AtomicBool,
    pub(super) _libs: Option<(Library, Library)>,
}

impl CudaRuntime {
    pub(super) fn from_api(
        api: CoreApi,
        d2d: Result<D2dApi, LibMissing>,
        ipc_mem: Result<IpcMemApi, LibMissing>,
        ipc_event: Result<IpcEventApi, LibMissing>,
        libs: Option<(Library, Library)>,
    ) -> DeviceResult<Arc<Self>> {
        let mut raw_count: c_int = 0;
        let rc = unsafe { (api.get_device_count)(&mut raw_count) };
        check_cuda_allow(api.last_error, "cudaGetDeviceCount", rc, 0)?;
        let count =
            u32::try_from(raw_count).map_err(|_| DeviceError::InvalidState("negative count"))?;
        Ok(Arc::new(Self {
            count,
            api,
            d2d,
            ipc_mem,
            ipc_event,
            poisoned: AtomicBool::new(false),
            _libs: libs,
        }))
    }

    pub(super) fn d2d(&self) -> DeviceResult<&D2dApi> {
        self.d2d.as_ref().map_err(LibMissing::to_error)
    }
    pub(super) fn ipc_mem(&self) -> DeviceResult<&IpcMemApi> {
        self.ipc_mem.as_ref().map_err(LibMissing::to_error)
    }
    pub(super) fn ipc_event(&self) -> DeviceResult<&IpcEventApi> {
        self.ipc_event.as_ref().map_err(LibMissing::to_error)
    }

    pub(super) fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }
    pub(super) fn poison(&self) {
        self.poisoned.store(true, Ordering::Release);
    }
    pub(super) fn ensure_healthy(&self) -> DeviceResult<()> {
        (!self.is_poisoned())
            .then_some(())
            .ok_or(DeviceError::Poisoned)
    }
    pub(super) fn ordinal(&self, device: DeviceId) -> DeviceResult<c_int> {
        let bad = DeviceError::InvalidDevice {
            device,
            count: self.count,
        };
        if device.kind != DeviceKind::Cuda || device.index >= self.count {
            return Err(bad);
        }
        c_int::try_from(device.index).map_err(|_| bad)
    }
    pub(super) fn check_rt(&self, op: &'static str, code: c_int) -> DeviceResult<()> {
        check_cuda_allow(self.api.last_error, op, code, 0).map(|_| ())
    }
    pub(super) fn check_rt_allow(
        &self,
        op: &'static str,
        code: c_int,
        allowed: c_int,
    ) -> DeviceResult<bool> {
        check_cuda_allow(self.api.last_error, op, code, allowed)
    }
    pub(super) fn check_drv(op: &'static str, code: c_int) -> DeviceResult<()> {
        (code == 0)
            .then_some(())
            .ok_or(DeviceError::Driver { op, code })
    }
    pub(super) fn raw_current_device(&self) -> DeviceResult<c_int> {
        if self.count == 0 {
            return Err(DeviceError::InvalidState("no visible CUDA devices"));
        }
        let mut dev: c_int = 0;
        self.check_rt("cudaGetDevice", unsafe { (self.api.get_device)(&mut dev) })?;
        Ok(dev)
    }
    pub(super) fn raw_set_device(&self, dev: c_int) -> DeviceResult<()> {
        self.check_rt("cudaSetDevice", unsafe { (self.api.set_device)(dev) })
    }
}

pub struct CudaBackend {
    pub(super) rt: Arc<CudaRuntime>,
    _nosend: PhantomData<*const ()>,
}

impl CudaBackend {
    pub const KIND: DeviceKind = DeviceKind::Cuda;

    pub fn load() -> DeviceResult<Self> {
        let (rt_lib, drv_lib) = (Library::open(CUDART)?, Library::open(DRIVER)?);
        let api = CoreApi::load(&rt_lib, &drv_lib)?;
        let d2d = D2dApi::load(&rt_lib);
        let ipc_mem = IpcMemApi::load(&rt_lib);
        let ipc_event = IpcEventApi::load(&rt_lib);
        let rt = CudaRuntime::from_api(api, d2d, ipc_mem, ipc_event, Some((rt_lib, drv_lib)))?;
        Ok(Self {
            rt,
            _nosend: PhantomData,
        })
    }

    #[cfg(test)]
    pub(super) fn from_runtime(rt: Arc<CudaRuntime>) -> Self {
        Self {
            rt,
            _nosend: PhantomData,
        }
    }

    pub fn uuid(&self, d: DeviceId) -> DeviceResult<[u8; 16]> {
        self.rt.ensure_healthy()?;
        let (ord, mut dev, mut uuid) = (self.rt.ordinal(d)?, 0, [0u8; 16]);
        let api = &self.rt.api;
        CudaRuntime::check_drv("cuInit", unsafe { (api.cu_init)(0) })?;
        CudaRuntime::check_drv("cuDeviceGet", unsafe { (api.cu_device_get)(&mut dev, ord) })?;
        let rc = unsafe { (api.cu_device_get_uuid)(&mut uuid, dev) };
        CudaRuntime::check_drv("cuDeviceGetUuid_v2", rc)?;
        Ok(uuid)
    }

    pub fn can_access_peer(&self, from: DeviceId, to: DeviceId) -> DeviceResult<bool> {
        self.rt.ensure_healthy()?;
        let (f, t, mut ok) = (self.rt.ordinal(from)?, self.rt.ordinal(to)?, 0);
        let rc = unsafe { (self.rt.api.can_access_peer)(&mut ok, f, t) };
        self.rt.check_rt("cudaDeviceCanAccessPeer", rc)?;
        Ok(ok != 0)
    }

    pub fn stream(&self, d: DeviceId) -> DeviceResult<CudaStream> {
        CudaStream::new(Arc::clone(&self.rt), d)
    }

    pub fn event(&self, d: DeviceId) -> DeviceResult<CudaEvent> {
        CudaEvent::new(Arc::clone(&self.rt), d)
    }

    pub fn alloc(&self, d: DeviceId, bytes: NonZeroUsize) -> DeviceResult<DeviceBuffer> {
        DeviceBuffer::alloc(Arc::clone(&self.rt), d, bytes)
    }

    pub fn ipc_buffer(&self, d: DeviceId, pages: NonZeroUsize) -> DeviceResult<IpcBuffer> {
        IpcBuffer::new(Arc::clone(&self.rt), d, pages)
    }

    pub fn enable_peer(&self, from: DeviceId, to: DeviceId) -> DeviceResult<()> {
        ipc::enable_peer(&self.rt, from, to)
    }

    /// Open a trusted peer's exported CUDA IPC memory handle on `d`.
    ///
    /// # Safety
    /// `h` must be a live exported handle whose owner remains alive until [`Mapping::close`],
    /// and `bytes` must match the exact exported allocation size.
    pub unsafe fn open_ipc(
        &self,
        d: DeviceId,
        h: MemHandle,
        bytes: NonZeroUsize,
    ) -> DeviceResult<Mapping> {
        unsafe { Mapping::open(Arc::clone(&self.rt), d, h, bytes) }
    }

    pub fn ipc_event(&self, d: DeviceId) -> DeviceResult<ProducerEvent> {
        ProducerEvent::new(Arc::clone(&self.rt), d)
    }

    /// Open a trusted peer's exported CUDA IPC event handle on `d`.
    ///
    /// # Safety
    /// `h` must be a live exported event handle whose producer remains alive until [`ReaderEvent::close`].
    pub unsafe fn open_event(&self, d: DeviceId, h: EventHandle) -> DeviceResult<ReaderEvent> {
        unsafe { ReaderEvent::open(Arc::clone(&self.rt), d, h) }
    }

    /// Borrow an externally owned explicit CUDA stream without taking ownership.
    ///
    /// # Safety
    /// `raw` must be a live non-default stream in this runtime's primary context on `d`.
    ///
    /// ```compile_fail
    /// use std::ffi::c_void;
    /// use rust_omni::platforms::{DeviceId, cuda::CudaBackend};
    /// fn escape(b: &CudaBackend, raw: *mut c_void) {
    ///     let _ = unsafe { b.with_borrowed_stream(DeviceId::cuda(0), raw, |s| Ok(s)) };
    /// }
    /// ```
    pub unsafe fn with_borrowed_stream<T>(
        &self,
        d: DeviceId,
        raw: *mut c_void,
        f: impl for<'s> FnOnce(StreamRef<'s>) -> DeviceResult<T>,
    ) -> DeviceResult<T> {
        self.rt.ensure_healthy()?;
        self.rt.ordinal(d)?;
        let ptr = NonNull::new(raw)
            .filter(|p| p.as_ptr() as usize > 2)
            .ok_or(DeviceError::InvalidHandle(
                "expected explicit non-default stream",
            ))?;
        f(StreamRef::borrowed(&self.rt, d, ptr))
    }
}

impl DeviceBackend for CudaBackend {
    fn device_count(&self) -> u32 {
        self.rt.count
    }

    fn current_device(&self) -> DeviceResult<DeviceId> {
        self.rt.ensure_healthy()?;
        let dev = self.rt.raw_current_device()?;
        let idx = u32::try_from(dev).map_err(|_| DeviceError::InvalidState("negative device"))?;
        let id = DeviceId::cuda(idx);
        self.rt.ordinal(id)?;
        Ok(id)
    }

    fn caps(&self, d: DeviceId) -> DeviceResult<DeviceCaps> {
        self.rt.ordinal(d)?;
        let mut caps = DeviceCaps::EMPTY
            .with(Capability::Streams)
            .with(Capability::Events);
        if self.rt.d2d.is_ok() {
            caps = caps.with(Capability::D2d);
            if self.rt.ipc_mem.is_ok() {
                caps = caps.with(Capability::IpcMemory);
            }
        }
        if self.rt.ipc_event.is_ok() {
            caps = caps.with(Capability::IpcEvent);
        }
        Ok(caps)
    }
}
