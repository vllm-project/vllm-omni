// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::c_int;

use super::CudaRuntime;
use crate::platforms::{DeviceError, DeviceId, DeviceResult};

pub(super) struct DeviceScope<'a> {
    rt: &'a CudaRuntime,
    previous: Option<c_int>,
}

impl<'a> DeviceScope<'a> {
    pub(super) fn run<T>(
        rt: &'a CudaRuntime,
        device: DeviceId,
        allow_poisoned: bool,
        op: impl FnOnce() -> DeviceResult<T>,
    ) -> DeviceResult<T> {
        if !allow_poisoned {
            rt.ensure_healthy()?;
        }
        let target = rt.ordinal(device)?;
        let prev = rt.raw_current_device()?;
        let mut scope = Self {
            rt,
            previous: Some(prev),
        };
        let primary = rt.raw_set_device(target).and_then(|()| op());
        match (primary, scope.restore()) {
            (Ok(v), Ok(())) => Ok(v),
            (Ok(_), Err(s)) => Err(s),
            (Err(p), Ok(())) => Err(p),
            (Err(p), Err(s)) => Err(DeviceError::Cleanup {
                phase: "restore",
                primary: Box::new(p),
                secondary: Box::new(s),
            }),
        }
    }

    fn restore(&mut self) -> DeviceResult<()> {
        if let Some(prev) = self.previous.take()
            && let Err(err) = self.rt.raw_set_device(prev)
        {
            self.rt.poison();
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for DeviceScope<'_> {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}
