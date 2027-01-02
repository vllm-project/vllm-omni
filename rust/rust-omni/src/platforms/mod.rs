// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::fmt;

pub mod cpu;
#[cfg(target_os = "linux")]
pub mod cuda;
#[cfg(target_os = "linux")]
pub(crate) mod dynlib;
pub mod memory;

pub type DeviceResult<T> = Result<T, DeviceError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    Cpu,
    Cuda,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceId {
    pub kind: DeviceKind,
    pub index: u32,
}

impl DeviceId {
    pub const fn cpu(index: u32) -> Self {
        Self {
            kind: DeviceKind::Cpu,
            index,
        }
    }
    pub const fn cuda(index: u32) -> Self {
        Self {
            kind: DeviceKind::Cuda,
            index,
        }
    }
}

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            DeviceKind::Cpu => write!(f, "cpu:{}", self.index),
            DeviceKind::Cuda => write!(f, "cuda:{}", self.index),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Capability {
    Streams = 1 << 0,
    Events = 1 << 1,
    D2d = 1 << 2,
    IpcMemory = 1 << 3,
    IpcEvent = 1 << 4,
    HostRegister = 1 << 5,
    ReadOnlyHost = 1 << 6,
    Graph = 1 << 7,
    Nccl = 1 << 8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeviceCaps(u32);

impl DeviceCaps {
    pub const EMPTY: Self = Self(0);
    pub const fn supports(self, cap: Capability) -> bool {
        (self.0 & (cap as u32)) != 0
    }
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
    #[cfg(target_os = "linux")]
    pub(crate) const fn with(self, cap: Capability) -> Self {
        Self(self.0 | (cap as u32))
    }
}

#[derive(Debug)]
pub enum DeviceError {
    Unsupported {
        device: Option<DeviceId>,
        cap: Option<Capability>,
    },
    Library {
        lib: String,
        symbol: Option<String>,
        detail: String,
    },
    InvalidDevice {
        device: DeviceId,
        count: u32,
    },
    InvalidRange(&'static str),
    InvalidHandle(&'static str),
    InvalidState(&'static str),
    ForeignRuntime,
    DeviceMismatch {
        expected: DeviceId,
        actual: DeviceId,
    },
    Cuda {
        op: &'static str,
        code: i32,
        last: Option<i32>,
    },
    Driver {
        op: &'static str,
        code: i32,
    },
    Nccl {
        op: &'static str,
        code: i32,
        rank: Option<usize>,
    },
    Partial {
        submitted: usize,
        cause: Box<DeviceError>,
    },
    Cleanup {
        phase: &'static str,
        primary: Box<DeviceError>,
        secondary: Box<DeviceError>,
    },
    Poisoned,
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { device, cap } => write!(f, "unsupported({device:?},{cap:?})"),
            Self::Library {
                lib,
                symbol,
                detail,
            } => write!(f, "{lib} {symbol:?}: {detail}"),
            Self::InvalidDevice { device, count } => write!(f, "{device}>={count}"),
            Self::InvalidRange(m) | Self::InvalidHandle(m) | Self::InvalidState(m) => {
                f.write_str(m)
            }
            Self::ForeignRuntime => f.write_str("foreign runtime"),
            Self::DeviceMismatch { expected, actual } => write!(f, "{expected}!={actual}"),
            Self::Cuda { op, code, last } => write!(f, "{op} cuda={code} last={last:?}"),
            Self::Driver { op, code } => write!(f, "{op} drv={code}"),
            Self::Nccl { op, code, rank } => write!(f, "{op} nccl={code} rank={rank:?}"),
            Self::Partial { submitted, cause } => write!(f, "partial({submitted}): {cause}"),
            Self::Cleanup {
                phase,
                primary,
                secondary,
            } => write!(f, "{primary}; {phase}: {secondary}"),
            Self::Poisoned => f.write_str("runtime poisoned"),
        }
    }
}

impl std::error::Error for DeviceError {}

pub trait DeviceBackend {
    fn device_count(&self) -> u32;
    fn current_device(&self) -> DeviceResult<DeviceId>;
    fn caps(&self, device: DeviceId) -> DeviceResult<DeviceCaps>;
}

pub fn select(kind: DeviceKind) -> DeviceResult<Box<dyn DeviceBackend>> {
    match kind {
        DeviceKind::Cpu => Ok(Box::new(cpu::CpuBackend::new())),
        #[cfg(target_os = "linux")]
        DeviceKind::Cuda => Ok(Box::new(cuda::CudaBackend::load()?)),
        #[cfg(not(target_os = "linux"))]
        DeviceKind::Cuda => Err(DeviceError::Unsupported {
            device: None,
            cap: None,
        }),
    }
}
