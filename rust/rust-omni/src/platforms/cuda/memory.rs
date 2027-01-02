// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::c_void;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use super::scope::DeviceScope;
use super::{CudaRuntime, Handle};
use crate::platforms::memory::DeviceSlice;
use crate::platforms::{DeviceError, DeviceId, DeviceResult};

/// Single owner of a `cudaMalloc` device allocation.
pub struct DeviceBuffer {
    rt: Arc<CudaRuntime>,
    device: DeviceId,
    raw: NonNull<u8>,
    bytes: usize,
    armed: bool,
    _nosend: PhantomData<*const ()>,
}

impl DeviceBuffer {
    pub(super) fn alloc(
        rt: Arc<CudaRuntime>,
        device: DeviceId,
        bytes: NonZeroUsize,
    ) -> DeviceResult<Self> {
        let d2d = rt.d2d()?;
        let len = bytes.get();
        let raw = DeviceScope::run(&rt, device, false, || {
            let mut ptr: Handle = ptr::null_mut();
            rt.check_rt("cudaMalloc", unsafe { (d2d.malloc)(&mut ptr, len) })?;
            let nn = NonNull::new(ptr.cast::<u8>())
                .ok_or(DeviceError::InvalidHandle("cudaMalloc returned null"))?;
            if (nn.as_ptr() as usize).checked_add(len).is_none() {
                let _ = rt.check_rt("cudaFree", unsafe {
                    (d2d.free)(nn.as_ptr().cast::<c_void>())
                });
                return Err(DeviceError::InvalidRange("cudaMalloc address overflow"));
            }
            Ok(nn)
        })?;
        Ok(Self {
            rt,
            device,
            raw,
            bytes: len,
            armed: true,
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

    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }

    pub(super) const fn raw(&self) -> NonNull<u8> {
        self.raw
    }

    pub(super) fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    fn free_now(&mut self) -> DeviceResult<()> {
        self.armed = false;
        let free = self.rt.d2d()?.free;
        DeviceScope::run(&self.rt, self.device, true, || {
            self.rt
                .check_rt("cudaFree", unsafe { free(self.raw.as_ptr().cast()) })
        })
    }

    /// Explicitly free the allocation and observe any CUDA error.
    ///
    /// # Safety
    /// All streams and external readers using this buffer must have completed.
    pub unsafe fn close(mut self) -> DeviceResult<()> {
        self.free_now()
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.armed && !self.rt.is_poisoned() {
            let _ = self.free_now();
        }
    }
}
