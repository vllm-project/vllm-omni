// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use super::memory::DeviceBuffer;
use super::scope::DeviceScope;
use super::stream::{CudaEvent, CudaStream, StreamRef};
use super::{CudaRuntime, Handle};
use crate::platforms::memory::DeviceSlice;
use crate::platforms::{DeviceError, DeviceId, DeviceResult};

pub(super) const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: c_int = 704;
const IPC_PAGE_BYTES: usize = 2 << 20;
const CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: c_uint = 1;
const EVENT_INTERPROCESS_FLAGS: c_uint = 2 | 4; // disable timing | interprocess

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemHandle(pub [u8; 64]);

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventHandle(pub [u8; 64]);

pub(super) fn ipc_page_bytes(pages: NonZeroUsize) -> DeviceResult<NonZeroUsize> {
    let bytes = pages
        .get()
        .checked_mul(IPC_PAGE_BYTES)
        .ok_or(DeviceError::InvalidRange("IPC buffer size overflow"))?;
    NonZeroUsize::new(bytes).ok_or(DeviceError::InvalidRange("zero IPC buffer size"))
}

pub(super) fn enable_peer(rt: &CudaRuntime, from: DeviceId, to: DeviceId) -> DeviceResult<()> {
    rt.ensure_healthy()?;
    let enable = rt.ipc_mem()?.enable_peer;
    let _from_ord = rt.ordinal(from)?;
    let to_ord = rt.ordinal(to)?;
    if from == to {
        return Ok(());
    }
    DeviceScope::run(rt, from, false, || {
        let rc = unsafe { enable(to_ord, 0) };
        rt.check_rt_allow(
            "cudaDeviceEnablePeerAccess",
            rc,
            CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED,
        )
        .map(|_| ())
    })
}

/// Owned `pages * 2 MiB` zero-initialized CUDA IPC workspace.
/// Once exported, `Drop` will not `cudaFree`; callers must explicitly [`IpcBuffer::close`]
/// only after all peer importers acknowledge release.
pub struct IpcBuffer {
    buf: DeviceBuffer,
}

impl IpcBuffer {
    pub(super) fn new(
        rt: Arc<CudaRuntime>,
        device: DeviceId,
        pages: NonZeroUsize,
    ) -> DeviceResult<Self> {
        let memset_async = rt.ipc_mem()?.memset_async;
        let bytes = ipc_page_bytes(pages)?;
        let mut buf = DeviceBuffer::alloc(Arc::clone(&rt), device, bytes)?;
        let stream = CudaStream::new(Arc::clone(&rt), device)?;
        let st_ref = stream.as_ref();
        DeviceScope::run(&rt, device, false, || {
            let rc = unsafe {
                memset_async(
                    buf.raw().as_ptr().cast::<c_void>(),
                    0,
                    bytes.get(),
                    st_ref.raw().as_ptr(),
                )
            };
            rt.check_rt("cudaMemsetAsync", rc)
        })?;
        if let Err(err) = st_ref.drain() {
            // Memset was submitted; do not cudaFree active memory on drop.
            buf.disarm();
            rt.poison();
            return Err(err);
        }
        stream.close()?;
        Ok(Self { buf })
    }

    pub const fn device(&self) -> DeviceId {
        self.buf.device()
    }

    pub const fn bytes(&self) -> usize {
        self.buf.bytes()
    }

    pub fn view(&self) -> DeviceSlice<'_> {
        self.buf.view()
    }

    pub fn export(&mut self) -> DeviceResult<MemHandle> {
        let rt = self.buf.runtime();
        let get_handle = rt.ipc_mem()?.get_mem_handle;
        let raw = self.buf.raw();
        let dev = self.buf.device();
        let mut handle = MemHandle([0u8; 64]);
        let mut exported = false;
        let res = DeviceScope::run(rt, dev, false, || {
            let rc = unsafe { get_handle(&mut handle, raw.as_ptr().cast::<c_void>()) };
            rt.check_rt("cudaIpcGetMemHandle", rc)?;
            exported = true;
            Ok(handle)
        });
        if exported {
            self.buf.disarm();
        }
        res
    }

    /// Free the underlying allocation after all local streams and remote importers have closed.
    ///
    /// # Safety
    /// All local streams and external processes holding imported handles must have finished
    /// and closed their mappings.
    pub unsafe fn close(self) -> DeviceResult<()> {
        unsafe { self.buf.close() }
    }
}

/// Imported CUDA IPC memory mapping. Never calls `cudaFree`; `Drop` does not auto-close.
pub struct Mapping {
    rt: Arc<CudaRuntime>,
    device: DeviceId,
    raw: NonNull<u8>,
    bytes: usize,
    _nosend: PhantomData<*const ()>,
}

impl Mapping {
    pub(super) unsafe fn open(
        rt: Arc<CudaRuntime>,
        device: DeviceId,
        handle: MemHandle,
        bytes: NonZeroUsize,
    ) -> DeviceResult<Self> {
        let ipc = rt.ipc_mem()?;
        let (open_fn, close_fn) = (ipc.open_mem_handle, ipc.close_mem_handle);
        let len = bytes.get();
        let raw = DeviceScope::run(&rt, device, false, || {
            let mut ptr: Handle = ptr::null_mut();
            let rc = unsafe { open_fn(&mut ptr, handle, CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS) };
            rt.check_rt("cudaIpcOpenMemHandle", rc)?;
            let nn = NonNull::new(ptr.cast::<u8>()).ok_or(DeviceError::InvalidHandle(
                "cudaIpcOpenMemHandle returned null",
            ))?;
            if (nn.as_ptr() as usize).checked_add(len).is_none() {
                let _ = rt.check_rt("cudaIpcCloseMemHandle", unsafe {
                    close_fn(nn.as_ptr().cast::<c_void>())
                });
                return Err(DeviceError::InvalidRange("IPC mapping address overflow"));
            }
            Ok(nn)
        })?;
        Ok(Self {
            rt,
            device,
            raw,
            bytes: len,
            _nosend: PhantomData,
        })
    }

    pub const fn device(&self) -> DeviceId {
        self.device
    }

    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn view(&self) -> DeviceSlice<'_> {
        DeviceSlice::from_checked(self.device, self.raw, self.bytes)
    }

    /// Close the IPC mapping via `cudaIpcCloseMemHandle` (never `cudaFree`).
    ///
    /// # Safety
    /// All streams using this mapping must have drained before closing.
    pub unsafe fn close(self) -> DeviceResult<()> {
        let close_fn = self.rt.ipc_mem()?.close_mem_handle;
        DeviceScope::run(&self.rt, self.device, true, || {
            let rc = unsafe { close_fn(self.raw.as_ptr().cast::<c_void>()) };
            self.rt.check_rt("cudaIpcCloseMemHandle", rc)
        })
    }
}

/// Producer-side interprocess timing-disabled CUDA event.
pub struct ProducerEvent {
    event: CudaEvent,
}

impl ProducerEvent {
    pub(super) fn new(rt: Arc<CudaRuntime>, device: DeviceId) -> DeviceResult<Self> {
        let _ = rt.ipc_event()?;
        let event = CudaEvent::new_with_flags(rt, device, EVENT_INTERPROCESS_FLAGS)?;
        Ok(Self { event })
    }

    pub const fn device(&self) -> DeviceId {
        self.event.device()
    }

    pub fn export(&mut self) -> DeviceResult<EventHandle> {
        let rt = self.event.runtime();
        let get_ev = rt.ipc_event()?.get_event_handle;
        let raw = self.event.raw();
        let dev = self.event.device();
        let mut handle = EventHandle([0u8; 64]);
        let mut exported = false;
        let res = DeviceScope::run(rt, dev, false, || {
            let rc = unsafe { get_ev(&mut handle, raw.as_ptr()) };
            rt.check_rt("cudaIpcGetEventHandle", rc)?;
            exported = true;
            Ok(handle)
        });
        if exported {
            self.event.disarm();
        }
        res
    }

    pub fn record(&mut self, stream: StreamRef<'_>) -> DeviceResult<()> {
        self.event.record(stream)
    }

    /// Destroy the producer event after all readers have closed their imported events.
    ///
    /// # Safety
    /// All reader processes must have finished waiting and closed their imported handles.
    pub unsafe fn close(self) -> DeviceResult<()> {
        self.event.close()
    }
}

/// Reader-side imported CUDA IPC event. `Drop` does not auto-destroy.
pub struct ReaderEvent {
    event: CudaEvent,
}

impl ReaderEvent {
    pub(super) unsafe fn open(
        rt: Arc<CudaRuntime>,
        device: DeviceId,
        handle: EventHandle,
    ) -> DeviceResult<Self> {
        let open_ev = rt.ipc_event()?.open_event_handle;
        let raw = DeviceScope::run(&rt, device, false, || {
            let mut ptr: Handle = ptr::null_mut();
            let rc = unsafe { open_ev(&mut ptr, handle) };
            rt.check_rt("cudaIpcOpenEventHandle", rc)?;
            NonNull::new(ptr).ok_or(DeviceError::InvalidHandle(
                "cudaIpcOpenEventHandle returned null",
            ))
        })?;
        Ok(Self {
            event: CudaEvent::from_imported(rt, device, raw),
        })
    }

    pub const fn device(&self) -> DeviceId {
        self.event.device()
    }

    /// Enqueue a stream wait on the remote producer's recorded event generation.
    ///
    /// # Safety
    /// The producer must have published a successful record for the current generation.
    pub unsafe fn wait(&self, stream: StreamRef<'_>) -> DeviceResult<()> {
        stream.wait(&self.event)
    }

    /// Explicitly destroy the imported event handle.
    ///
    /// # Safety
    /// All streams waiting on this event must have been submitted or drained appropriately.
    pub unsafe fn close(self) -> DeviceResult<()> {
        self.event.close()
    }
}
