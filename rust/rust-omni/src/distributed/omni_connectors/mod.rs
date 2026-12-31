// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

mod shm;

use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyInt};
use rust_native::connector::{read_bytes, write_bytes};
use std::fs::File;

pyo3::create_exception!(_omni_connector, ClaimedError, PyOSError);

#[pyfunction]
fn locked_write(name: &str, payload: &Bound<'_, PyBytes>) -> PyResult<()> {
    write_bytes(payload, |bytes| shm::locked_write(name, bytes))
}

#[pyfunction(signature = (name, size=None))]
fn locked_read<'py>(
    py: Python<'py>,
    name: &str,
    size: Option<&Bound<'_, PyInt>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (file, length) = py.detach(|| shm::locked_read(name))?;
    read_bytes(py, file, length, size)
}

#[pyfunction]
fn publish_atomic(directory: &str, name: &str, payload: &Bound<'_, PyBytes>) -> PyResult<()> {
    write_bytes(payload, |bytes| shm::publish_atomic(directory, name, bytes))
}

#[pyfunction]
fn consume_atomic<'py>(
    py: Python<'py>,
    directory: &str,
    name: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let claimed = py.detach(|| shm::claim_atomic(directory, name))?;
    read_claimed(py, claimed)
}

fn read_claimed(py: Python<'_>, (file, length): (File, usize)) -> PyResult<Bound<'_, PyBytes>> {
    read_bytes(py, file, length, None).map_err(|cause| {
        let err = ClaimedError::new_err("failed to read a claimed SHM segment");
        err.set_cause(py, Some(cause));
        err
    })
}

#[pymodule]
fn _omni_connector(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ABI_VERSION", 3)?;
    rust_native::connector::register(m)?;
    m.add("ClaimedError", m.py().get_type::<ClaimedError>())?;
    m.add_function(wrap_pyfunction!(locked_write, m)?)?;
    m.add_function(wrap_pyfunction!(locked_read, m)?)?;
    m.add_function(wrap_pyfunction!(publish_atomic, m)?)?;
    m.add_function(wrap_pyfunction!(consume_atomic, m)?)
}
