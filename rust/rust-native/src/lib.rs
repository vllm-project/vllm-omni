// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

mod connector;

use pyo3::prelude::*;

#[pymodule]
fn _vllm_omni_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    connector::register_module(m)?;
    Ok(())
}
