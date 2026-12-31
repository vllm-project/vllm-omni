// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Shared library for the vLLM-Omni Rust binaries.

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(all(feature = "connectors", target_os = "linux"))]
mod distributed {
    mod omni_connectors;
}

#[cfg(feature = "python-hooks")]
pub use rust_native::python_version;
