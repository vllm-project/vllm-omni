// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ops::Range;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt, PyList};

fn body_start(frame: &[u8]) -> PyResult<usize> {
    let prefix = frame
        .first_chunk::<4>()
        .ok_or_else(|| PyValueError::new_err("truncated KV header"))?;
    4usize
        .checked_add(u32::from_be_bytes(*prefix) as usize)
        .filter(|&start| start <= frame.len())
        .ok_or_else(|| PyValueError::new_err("invalid KV header length"))
}

fn integer(value: Bound<'_, PyAny>) -> PyResult<usize> {
    value.cast_exact::<PyInt>()?.extract()
}

fn span(info: &Bound<'_, PyAny>, position: &mut usize) -> PyResult<Range<usize>> {
    let start = integer(info.get_item("o")?)?;
    let size = integer(info.get_item("b")?)?;
    if start != *position {
        return Err(PyValueError::new_err("invalid KV tensor offset"));
    }
    *position = start
        .checked_add(size)
        .ok_or_else(|| PyValueError::new_err("KV tensor span overflow"))?;
    Ok(start..*position)
}

#[pyfunction]
fn kv_pack<'py>(
    py: Python<'py>,
    prefix: &[u8],
    descriptors: &Bound<'py, PyList>,
    chunks: &Bound<'py, PyList>,
) -> PyResult<Bound<'py, PyBytes>> {
    if body_start(prefix)? != prefix.len() {
        return Err(PyValueError::new_err("invalid KV prefix"));
    }
    let mut position = 0;
    let mut parts = Vec::with_capacity(chunks.len());
    for info in descriptors.iter() {
        if info.contains("x")? {
            continue;
        }
        let range = span(&info, &mut position)?;
        let chunk = chunks.get_item(parts.len())?;
        let host = chunk.call_method0("cpu")?.call_method0("numpy")?;
        let data = PyBuffer::<u8>::get(&host)?;
        if data.len_bytes() != range.len() {
            return Err(PyValueError::new_err("KV chunk length mismatch"));
        }
        parts.push((data, range));
    }
    if parts.len() != chunks.len() {
        return Err(PyValueError::new_err("unexpected KV chunk count"));
    }
    let size = prefix
        .len()
        .checked_add(position)
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("KV payload too large"))?;
    PyBytes::new_with(py, size, |output| {
        let (header, body) = output.split_at_mut(prefix.len());
        header.copy_from_slice(prefix);
        for (data, range) in parts {
            data.copy_to_slice(py, &mut body[range])?;
        }
        Ok(())
    })
}

#[pyfunction]
fn kv_unpack<'py>(
    frame: &[u8],
    header: &Bound<'py, PyDict>,
    dtypes: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = header.py();
    let body = &frame[body_start(frame)?..];
    let layers = integer(header.as_any().get_item("nl")?)?;
    let descriptors = header.as_any().get_item("td")?.cast_into::<PyList>()?;
    if layers.checked_mul(2) != Some(descriptors.len()) {
        return Err(PyValueError::new_err("invalid KV layer count"));
    }
    let mut seen = vec![false; descriptors.len()];
    let mut position = 0;
    let mut plan = Vec::with_capacity(descriptors.len());
    for info in descriptors.iter() {
        let name: String = info.get_item("n")?.extract()?;
        let (side, suffix) = if let Some(s) = name.strip_prefix("key_cache_") {
            (0, s)
        } else if let Some(s) = name.strip_prefix("value_cache_") {
            (1, s)
        } else {
            return Err(PyValueError::new_err("invalid KV cache name"));
        };
        let index = match info.cast::<PyDict>()?.get_item("i")? {
            Some(value) => integer(value)?,
            None => suffix
                .parse::<usize>()
                .map_err(|_| PyValueError::new_err("invalid KV layer index"))?,
        };
        if index >= layers || std::mem::replace(&mut seen[side * layers + index], true) {
            return Err(PyValueError::new_err("invalid or duplicate KV layer"));
        }
        if info.contains("x")? {
            if !info.get_item("x")?.extract::<bool>()? {
                return Err(PyValueError::new_err("invalid KV placeholder"));
            }
            continue;
        }
        let range = span(&info, &mut position)?;
        let bytes = body
            .get(range)
            .ok_or_else(|| PyValueError::new_err("truncated KV tensor"))?;
        let name = info.get_item("d")?.extract::<String>()?;
        let dtype = dtypes
            .get_item(&name)?
            .ok_or_else(|| PyValueError::new_err("unsupported KV dtype"))?;
        let shape = info
            .get_item("s")?
            .cast_into::<PyList>()?
            .iter()
            .map(integer)
            .collect::<PyResult<Vec<_>>>()?;
        let width = dtype.getattr("itemsize")?.extract::<usize>()?;
        if shape.iter().try_fold(width, |n, &d| n.checked_mul(d)) != Some(bytes.len()) {
            return Err(PyValueError::new_err("KV shape and byte length disagree"));
        }
        plan.push((side, index, name, shape, bytes));
    }
    if position != body.len() {
        return Err(PyValueError::new_err("trailing KV data"));
    }
    let caches = [
        PyList::new(py, (0..layers).map(|_| py.None()))?,
        PyList::new(py, (0..layers).map(|_| py.None()))?,
    ];
    for (side, index, dtype, shape, bytes) in plan {
        caches[side].set_item(index, super::restore_tensor(py, &dtype, &shape, bytes)?)?;
    }
    let blocks = PyDict::new(py);
    blocks.set_item("key_cache", &caches[0])?;
    blocks.set_item("value_cache", &caches[1])?;
    let result = PyDict::new(py);
    result.set_item("request_id", header.as_any().get_item("rid")?)?;
    result.set_item("block_ids", header.as_any().get_item("bids")?)?;
    result.set_item("metadata", header.as_any().get_item("meta")?)?;
    result.set_item("layer_blocks", blocks)?;
    Ok(result)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(kv_pack, module)?)?;
    module.add_function(wrap_pyfunction!(kv_unpack, module)?)?;
    Ok(())
}
