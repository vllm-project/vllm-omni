// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::{DeviceBackend, DeviceCaps, DeviceError, DeviceId, DeviceKind, DeviceResult};

#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl CpuBackend {
    pub const KIND: DeviceKind = DeviceKind::Cpu;
    pub const DIST_BACKEND: &'static str = "gloo";

    pub const fn new() -> Self {
        Self
    }
    pub const fn distributed_backend(&self) -> &'static str {
        Self::DIST_BACKEND
    }
    pub fn set_device(&self, device: DeviceId) -> DeviceResult<()> {
        if device == DeviceId::cpu(0) {
            Ok(())
        } else {
            Err(DeviceError::InvalidDevice { device, count: 1 })
        }
    }
    pub fn synchronize(&self) -> DeviceResult<()> {
        Ok(())
    }
    pub fn empty_cache(&self) {}
    pub fn record_device_event(&self) -> Option<()> {
        None
    }
}

impl DeviceBackend for CpuBackend {
    fn device_count(&self) -> u32 {
        0
    }
    fn current_device(&self) -> DeviceResult<DeviceId> {
        Ok(DeviceId::cpu(0))
    }
    fn caps(&self, device: DeviceId) -> DeviceResult<DeviceCaps> {
        self.set_device(device).map(|()| DeviceCaps::EMPTY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platforms::{Capability, select};

    #[test]
    fn cpu_backend_contract() {
        let cpu = CpuBackend::new();
        assert_eq!(CpuBackend::KIND, DeviceKind::Cpu);
        assert_eq!(cpu.distributed_backend(), "gloo");
        assert_eq!(cpu.device_count(), 0);
        assert_eq!(cpu.current_device().unwrap(), DeviceId::cpu(0));
        let caps = cpu.caps(DeviceId::cpu(0)).unwrap();
        assert!(caps.is_empty() && !caps.supports(Capability::Streams));
        assert!(!caps.supports(Capability::Events));
        cpu.set_device(DeviceId::cpu(0)).unwrap();
        cpu.synchronize().unwrap();
        cpu.empty_cache();
        assert!(cpu.record_device_event().is_none());
        assert!(cpu.set_device(DeviceId::cuda(0)).is_err());
        assert!(cpu.caps(DeviceId::cpu(1)).is_err());
        let sel = select(DeviceKind::Cpu).unwrap();
        assert_eq!(sel.device_count(), 0);
        assert_eq!(sel.current_device().unwrap(), DeviceId::cpu(0));
        #[cfg(not(target_os = "linux"))]
        assert!(matches!(
            select(DeviceKind::Cuda),
            Err(DeviceError::Unsupported {
                device: None,
                cap: None,
            })
        ));
    }
}
