// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::io::{self, Read};

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyBytesMethods, PyInt, PySlice, PySliceMethods};

pub fn write_bytes(
    payload: &Bound<'_, PyBytes>,
    write: impl FnOnce(&[u8]) -> io::Result<()> + Send,
) -> PyResult<()> {
    let bytes = payload.as_bytes();
    Ok(payload.py().detach(move || write(bytes))?)
}

pub fn read_bytes<'py>(
    py: Python<'py>,
    mut reader: impl Read + Send,
    length: usize,
    size: Option<&Bound<'_, PyInt>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let length = match size {
        Some(stop) => {
            py.get_type::<PySlice>()
                .call1((stop,))?
                .cast_into::<PySlice>()?
                .indices(length.try_into()?)?
                .slicelength
        }
        None => length,
    };
    PyBytes::new_with(py, length, |buffer| {
        Ok(py.detach(move || reader.read_exact(buffer))?)
    })
}
