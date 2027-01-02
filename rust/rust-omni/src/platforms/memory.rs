// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::marker::PhantomData;
use std::ops::Range;
use std::ptr::NonNull;

use super::{DeviceError, DeviceId, DeviceResult};

/// Opaque, non-dereferenceable byte view into device-visible memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceSlice<'a> {
    device: DeviceId,
    ptr: NonNull<u8>,
    bytes: usize,
    _life: PhantomData<&'a [u8]>,
}

impl<'a> DeviceSlice<'a> {
    /// Wrap a raw device address range after checking for address-space overflow.
    ///
    /// # Safety
    /// `ptr..ptr+bytes` must refer to valid device-accessible storage on `device` for `'a`.
    pub unsafe fn from_raw(device: DeviceId, ptr: NonNull<u8>, bytes: usize) -> DeviceResult<Self> {
        (ptr.as_ptr() as usize)
            .checked_add(bytes)
            .ok_or(DeviceError::InvalidRange("device slice address overflow"))?;
        Ok(Self::from_checked(device, ptr, bytes))
    }

    pub(crate) const fn from_checked(device: DeviceId, ptr: NonNull<u8>, bytes: usize) -> Self {
        Self {
            device,
            ptr,
            bytes,
            _life: PhantomData,
        }
    }

    pub const fn device(self) -> DeviceId {
        self.device
    }

    pub const fn as_ptr(self) -> NonNull<u8> {
        self.ptr
    }

    pub const fn bytes(self) -> usize {
        self.bytes
    }

    pub const fn is_empty(self) -> bool {
        self.bytes == 0
    }

    pub fn sub(&self, range: Range<usize>) -> DeviceResult<DeviceSlice<'a>> {
        if range.start > range.end || range.end > self.bytes {
            return Err(DeviceError::InvalidRange(
                "device slice subrange out of bounds",
            ));
        }
        let ptr = NonNull::new(self.ptr.as_ptr().wrapping_add(range.start))
            .ok_or(DeviceError::InvalidRange("device slice subrange null"))?;
        Ok(DeviceSlice {
            device: self.device,
            ptr,
            bytes: range.end - range.start,
            _life: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_slice_bounds_sub_and_overflow() {
        let dev = DeviceId::cuda(0);
        let base = NonNull::new(0x1000 as *mut u8).unwrap();
        let slice = unsafe { DeviceSlice::from_raw(dev, base, 64) }.unwrap();
        assert_eq!(
            (
                slice.device(),
                slice.as_ptr(),
                slice.bytes(),
                slice.is_empty()
            ),
            (dev, base, 64, false)
        );

        let sub = slice.sub(16..48).unwrap();
        assert_eq!(sub.as_ptr().as_ptr() as usize, 0x1010);
        assert_eq!(sub.bytes(), 32);
        assert!(slice.sub(64..64).unwrap().is_empty());
        assert!(matches!(
            slice.sub(Range { start: 32, end: 16 }),
            Err(DeviceError::InvalidRange(_))
        ));
        assert!(matches!(
            slice.sub(0..65),
            Err(DeviceError::InvalidRange(_))
        ));

        let hi = NonNull::new(usize::MAX as *mut u8).unwrap();
        assert!(matches!(
            unsafe { DeviceSlice::from_raw(dev, hi, 2) },
            Err(DeviceError::InvalidRange(_))
        ));
    }
}
