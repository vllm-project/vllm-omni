// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::Arc;

use super::CudaRuntime;
use super::scope::DeviceScope;
use super::stream::StreamRef;
use crate::platforms::memory::DeviceSlice;
use crate::platforms::{Capability, DeviceError, DeviceId, DeviceResult};

pub(super) const CUDA_DEV_ATTR_HOST_REGISTER_READ_ONLY_SUPPORTED: c_int = 113;
const CUDA_HOST_REGISTER_DEFAULT: c_uint = 0;
const CUDA_HOST_REGISTER_PORTABLE: c_uint = 0x01;
const CUDA_HOST_REGISTER_READ_ONLY: c_uint = 0x08;
const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostMode {
    ReadOnly,
    Writable,
    PortableWritable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    H2D,
    D2H,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegState {
    Active,
    UnregFailed,
    Closed,
}

/// Token for a host memory range registered with `cudaHostRegister`.
///
/// Mapping ownership stays with the caller. `Drop` does not auto-unregister
/// because in-flight asynchronous DMA completion cannot be proved without an
/// explicit caller drain followed by [`Registration::close`].
pub struct Registration {
    rt: Arc<CudaRuntime>,
    device: DeviceId,
    base: NonNull<u8>,
    bytes: usize,
    mode: HostMode,
    state: RegState,
    _nosend: PhantomData<*const ()>,
}

impl Registration {
    pub(super) unsafe fn register(
        rt: Arc<CudaRuntime>,
        device: DeviceId,
        base: NonNull<u8>,
        bytes: NonZeroUsize,
        mode: HostMode,
    ) -> DeviceResult<Self> {
        rt.ensure_healthy()?;
        let _ = rt.d2d()?;
        let pinned = rt.pinned()?;
        let ord = rt.ordinal(device)?;
        let len = bytes.get();
        (base.as_ptr() as usize)
            .checked_add(len)
            .ok_or(DeviceError::InvalidRange(
                "host registration address overflow",
            ))?;

        let flags = match mode {
            HostMode::ReadOnly => {
                if !rt.supports_read_only_host(ord) {
                    return Err(DeviceError::Unsupported {
                        device: Some(device),
                        cap: Some(Capability::ReadOnlyHost),
                    });
                }
                CUDA_HOST_REGISTER_READ_ONLY
            }
            HostMode::Writable => CUDA_HOST_REGISTER_DEFAULT,
            HostMode::PortableWritable => CUDA_HOST_REGISTER_PORTABLE,
        };

        DeviceScope::run(&rt, device, false, || {
            let rc = unsafe { (pinned.host_register)(base.as_ptr().cast::<c_void>(), len, flags) };
            rt.check_rt("cudaHostRegister", rc)
        })?;

        Ok(Self {
            rt,
            device,
            base,
            bytes: len,
            mode,
            state: RegState::Active,
            _nosend: PhantomData,
        })
    }

    pub const fn device(&self) -> DeviceId {
        self.device
    }

    pub const fn base(&self) -> NonNull<u8> {
        self.base
    }

    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    pub const fn mode(&self) -> HostMode {
        self.mode
    }

    pub const fn is_registered(&self) -> bool {
        !matches!(self.state, RegState::Closed)
    }

    /// Enqueue an asynchronous H2D or D2H copy between `range` in this registered
    /// host buffer and `gpu` on `stream`.
    ///
    /// # Safety
    /// The backing host mapping and `gpu` memory must remain valid and free of
    /// conflicting accesses until `stream` drains.
    pub unsafe fn copy(
        &mut self,
        stream: StreamRef<'_>,
        range: Range<usize>,
        gpu: DeviceSlice<'_>,
        dir: Direction,
    ) -> DeviceResult<()> {
        if self.state != RegState::Active {
            return Err(DeviceError::InvalidState("host registration is not active"));
        }
        if !Arc::ptr_eq(&self.rt, stream.runtime()) {
            return Err(DeviceError::ForeignRuntime);
        }
        self.rt.ensure_healthy()?;
        let memcpy_async = self.rt.d2d()?.memcpy_async;

        if self.mode == HostMode::ReadOnly && dir == Direction::D2H {
            return Err(DeviceError::InvalidState(
                "read-only host registration only supports H2D",
            ));
        }

        let dev = stream.device();
        if gpu.device() != dev {
            return Err(DeviceError::DeviceMismatch {
                expected: dev,
                actual: gpu.device(),
            });
        }
        if self.mode != HostMode::PortableWritable && dev != self.device {
            return Err(DeviceError::DeviceMismatch {
                expected: self.device,
                actual: dev,
            });
        }

        if range.start > range.end || range.end > self.bytes {
            return Err(DeviceError::InvalidRange("host copy range out of bounds"));
        }
        let len = range.end - range.start;
        if len != gpu.bytes() {
            return Err(DeviceError::InvalidRange(
                "host copy range and device slice length mismatch",
            ));
        }
        if len == 0 {
            return Ok(());
        }

        let host_ptr = self.base.as_ptr().wrapping_add(range.start);
        let gpu_ptr = gpu.as_ptr().as_ptr();
        let (dst, src, kind) = match dir {
            Direction::H2D => (
                gpu_ptr.cast::<c_void>(),
                host_ptr.cast::<c_void>().cast_const(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
            ),
            Direction::D2H => (
                host_ptr.cast::<c_void>(),
                gpu_ptr.cast::<c_void>().cast_const(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
            ),
        };

        DeviceScope::run(&self.rt, dev, false, || {
            let rc = unsafe { memcpy_async(dst, src, len, kind, stream.raw().as_ptr()) };
            if let Err(err) = self.rt.check_rt("cudaMemcpyAsync", rc) {
                self.rt.poison();
                return Err(err);
            }
            Ok(())
        })
    }

    /// Explicitly unregister the host memory via `cudaHostUnregister`.
    ///
    /// May only be retried if a previous call failed before unregistering and
    /// all streams are proved drained. Once `cudaHostUnregister` succeeds (even
    /// if device restoration fails), further calls return `InvalidState` and
    /// will never double-unregister.
    ///
    /// # Safety
    /// All streams referencing this host registration must have drained.
    pub unsafe fn close(&mut self) -> DeviceResult<()> {
        if self.state == RegState::Closed {
            return Err(DeviceError::InvalidState(
                "host registration already closed",
            ));
        }
        let unreg = self.rt.pinned()?.host_unregister;
        let base = self.base.as_ptr().cast::<c_void>();
        let mut unregistered = false;
        let res = DeviceScope::run(&self.rt, self.device, true, || {
            let rc = unsafe { unreg(base) };
            self.rt.check_rt("cudaHostUnregister", rc)?;
            unregistered = true;
            Ok(())
        });
        if unregistered {
            self.state = RegState::Closed;
        } else {
            self.state = RegState::UnregFailed;
        }
        res
    }
}
