// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use pyo3::prelude::*;

mod codec;
mod duplex;
mod graph;
mod lifecycle;
mod wire;

#[pymodule]
fn _omni_control(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("API_VERSION", 1u32)?;
    codec::register(m)?;
    graph::register(m)?;
    duplex::register(m)?;
    wire::register(m)?;
    lifecycle::register(m)?;
    Ok(())
}
