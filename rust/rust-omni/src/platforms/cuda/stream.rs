// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{c_uint, c_void};
use std::marker::PhantomData;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use super::copy::{self, CopySpan};
use super::graph::GraphExec;
use super::scope::DeviceScope;
use super::{CUDA_ERROR_NOT_READY, CudaRuntime, Handle};
use crate::platforms::memory::DeviceSlice;
use crate::platforms::{DeviceError, DeviceId, DeviceResult};

const STREAM_NON_BLOCKING: c_uint = 1;
const EVENT_DISABLE_TIMING: c_uint = 2;

struct OwnedRaw {
    rt: Arc<CudaRuntime>,
    device: DeviceId,
    raw: NonNull<c_void>,
    armed: bool,
    is_event: bool,
    _nosend: PhantomData<*const ()>,
}

impl OwnedRaw {
    fn create(
        rt: Arc<CudaRuntime>,
        device: DeviceId,
        is_event: bool,
        flags: c_uint,
    ) -> DeviceResult<Self> {
        let (op, create) = if is_event {
            ("cudaEventCreateWithFlags", rt.api.event_create)
        } else {
            ("cudaStreamCreateWithFlags", rt.api.stream_create)
        };
        let raw = DeviceScope::run(&rt, device, false, || {
            let mut h: Handle = ptr::null_mut();
            rt.check_rt(op, unsafe { create(&mut h, flags) })?;
            NonNull::new(h).ok_or(DeviceError::InvalidHandle("null CUDA handle"))
        })?;
        Ok(Self {
            rt,
            device,
            raw,
            armed: true,
            is_event,
            _nosend: PhantomData,
        })
    }

    fn destroy_now(&mut self) -> DeviceResult<()> {
        self.armed = false;
        let (op, del) = if self.is_event {
            ("cudaEventDestroy", self.rt.api.event_destroy)
        } else {
            ("cudaStreamDestroy", self.rt.api.stream_destroy)
        };
        DeviceScope::run(&self.rt, self.device, true, || {
            self.rt.check_rt(op, unsafe { del(self.raw.as_ptr()) })
        })
    }

    fn close(mut self) -> DeviceResult<()> {
        self.destroy_now()
    }
}

impl Drop for OwnedRaw {
    fn drop(&mut self) {
        if self.armed && !self.rt.is_poisoned() {
            let _ = self.destroy_now();
        }
    }
}

#[derive(Clone, Copy)]
pub struct StreamRef<'a> {
    rt: &'a Arc<CudaRuntime>,
    device: DeviceId,
    raw: NonNull<c_void>,
    _nosend: PhantomData<*const ()>,
}

impl<'a> StreamRef<'a> {
    pub(super) fn borrowed(
        rt: &'a Arc<CudaRuntime>,
        device: DeviceId,
        raw: NonNull<c_void>,
    ) -> Self {
        Self {
            rt,
            device,
            raw,
            _nosend: PhantomData,
        }
    }
    pub const fn device(self) -> DeviceId {
        self.device
    }
    pub(super) const fn raw(self) -> NonNull<c_void> {
        self.raw
    }
    pub(super) fn runtime(self) -> &'a Arc<CudaRuntime> {
        self.rt
    }

    /// Asynchronously copy validated non-overlapping D2D spans into `dst` on this stream.
    ///
    /// # Safety
    /// All source and destination slices must remain valid on this device until this stream drains,
    /// and must not alias through distinct virtual mappings.
    pub unsafe fn copy_d2d(
        &self,
        dst: DeviceSlice<'_>,
        spans: &[CopySpan<'_>],
    ) -> DeviceResult<usize> {
        copy::copy_d2d(*self, dst, spans)
    }

    /// Submit a native CUDA runtime call targeting this stream's raw `cudaStream_t`.
    ///
    /// # Safety
    /// `f` must only enqueue asynchronous work on the given stream and return its `cudaError_t`.
    pub unsafe fn submit_native(
        &self,
        op: &'static str,
        f: impl FnOnce(*mut c_void) -> i32,
    ) -> DeviceResult<()> {
        DeviceScope::run(self.rt, self.device, false, || {
            let rc = f(self.raw.as_ptr());
            self.rt.check_rt(op, rc)
        })
    }

    pub fn wait(self, event: &CudaEvent) -> DeviceResult<()> {
        if !Arc::ptr_eq(self.rt, &event.inner.rt) {
            return Err(DeviceError::ForeignRuntime);
        }
        if !event.recorded {
            return Err(DeviceError::InvalidState("CUDA event not recorded"));
        }
        DeviceScope::run(self.rt, self.device, false, || {
            let rc = unsafe {
                (self.rt.api.stream_wait)(self.raw.as_ptr(), event.inner.raw.as_ptr(), 0)
            };
            self.rt.check_rt("cudaStreamWaitEvent", rc)
        })
    }

    pub fn drain(self) -> DeviceResult<()> {
        DeviceScope::run(self.rt, self.device, false, || {
            let rc = unsafe { (self.rt.api.stream_synchronize)(self.raw.as_ptr()) };
            self.rt.check_rt("cudaStreamSynchronize", rc)
        })
    }
}

pub struct CudaStream(OwnedRaw);

impl CudaStream {
    pub(super) fn new(rt: Arc<CudaRuntime>, device: DeviceId) -> DeviceResult<Self> {
        OwnedRaw::create(rt, device, false, STREAM_NON_BLOCKING).map(Self)
    }
    pub const fn device(&self) -> DeviceId {
        self.0.device
    }
    pub fn as_ref(&self) -> StreamRef<'_> {
        StreamRef::borrowed(&self.0.rt, self.0.device, self.0.raw)
    }
    pub(super) fn disarm(&mut self) {
        self.0.armed = false;
    }

    /// Capture work submitted on this dedicated stream into an executable CUDA graph.
    ///
    /// The stream is consumed and exclusively owned by the returned [`GraphExec`];
    /// on failure, the stream is destroyed and never returned to the caller.
    ///
    /// # Safety
    /// Captured buffers, workspaces, and native library state must stay valid until
    /// [`GraphExec::close`] completes.
    pub unsafe fn capture(
        self,
        f: impl FnOnce(StreamRef<'_>) -> DeviceResult<()>,
    ) -> DeviceResult<GraphExec> {
        unsafe { GraphExec::capture(self, f) }
    }

    pub fn close(self) -> DeviceResult<()> {
        self.0.close()
    }
}

pub struct CudaEvent {
    inner: OwnedRaw,
    recorded: bool,
}

impl CudaEvent {
    pub(super) fn new(rt: Arc<CudaRuntime>, device: DeviceId) -> DeviceResult<Self> {
        Self::new_with_flags(rt, device, EVENT_DISABLE_TIMING)
    }

    pub(super) fn new_with_flags(
        rt: Arc<CudaRuntime>,
        device: DeviceId,
        flags: c_uint,
    ) -> DeviceResult<Self> {
        let inner = OwnedRaw::create(rt, device, true, flags)?;
        Ok(Self {
            inner,
            recorded: false,
        })
    }

    pub(super) fn from_imported(
        rt: Arc<CudaRuntime>,
        device: DeviceId,
        raw: NonNull<c_void>,
    ) -> Self {
        Self {
            inner: OwnedRaw {
                rt,
                device,
                raw,
                armed: false,
                is_event: true,
                _nosend: PhantomData,
            },
            recorded: true,
        }
    }

    pub(super) fn disarm(&mut self) {
        self.inner.armed = false;
    }

    pub(super) const fn raw(&self) -> NonNull<c_void> {
        self.inner.raw
    }

    pub(super) fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.inner.rt
    }

    pub const fn device(&self) -> DeviceId {
        self.inner.device
    }

    pub fn record(&mut self, stream: StreamRef<'_>) -> DeviceResult<()> {
        if !Arc::ptr_eq(&self.inner.rt, stream.rt) {
            return Err(DeviceError::ForeignRuntime);
        }
        if self.inner.device != stream.device {
            return Err(DeviceError::DeviceMismatch {
                expected: self.inner.device,
                actual: stream.device,
            });
        }
        self.inner.rt.ensure_healthy()?;
        self.recorded = false;
        DeviceScope::run(&self.inner.rt, self.inner.device, false, || {
            let rc = unsafe {
                (self.inner.rt.api.event_record)(self.inner.raw.as_ptr(), stream.raw.as_ptr())
            };
            self.inner.rt.check_rt("cudaEventRecord", rc)
        })?;
        self.recorded = true;
        Ok(())
    }

    pub fn query(&self) -> DeviceResult<bool> {
        if !self.recorded {
            return Err(DeviceError::InvalidState("CUDA event not recorded"));
        }
        DeviceScope::run(&self.inner.rt, self.inner.device, false, || {
            let rc = unsafe { (self.inner.rt.api.event_query)(self.inner.raw.as_ptr()) };
            self.inner
                .rt
                .check_rt_allow("cudaEventQuery", rc, CUDA_ERROR_NOT_READY)
        })
    }

    pub fn synchronize(&self) -> DeviceResult<()> {
        if !self.recorded {
            return Err(DeviceError::InvalidState("CUDA event not recorded"));
        }
        DeviceScope::run(&self.inner.rt, self.inner.device, false, || {
            let rc = unsafe { (self.inner.rt.api.event_synchronize)(self.inner.raw.as_ptr()) };
            self.inner.rt.check_rt("cudaEventSynchronize", rc)
        })
    }

    pub fn close(self) -> DeviceResult<()> {
        self.inner.close()
    }
}
