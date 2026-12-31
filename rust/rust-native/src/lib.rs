// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Optional Python integration for the Rust workspace.

#[cfg(feature = "connectors")]
pub mod connector;

#[cfg(feature = "python-hooks")]
pub fn python_version() -> (u8, u8) {
    pyo3::Python::attach(|py| {
        let version = py.version_info();
        (version.major, version.minor)
    })
}
