// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use pyo3::prelude::*;

mod codec;
mod duplex;
mod graph;
mod lifecycle;
mod outputs;
mod progress;
mod pump;
mod registry;
mod requests;
mod wire;

#[pymodule]
fn _omni_control(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("API_VERSION", 2u32)?;
    codec::register(m)?;
    graph::register(m)?;
    duplex::register(m)?;
    wire::register(m)?;
    lifecycle::register(m)?;
    requests::register(m)?;
    outputs::register(m)?;
    registry::register(m)?;
    progress::register(m)?;
    pump::register(m)?;
    Ok(())
}
