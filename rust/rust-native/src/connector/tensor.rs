// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyByteArray, PyBytes, PyDict, PyMemoryView, PyTuple};

#[pyfunction]
pub(super) fn encode_tensor<'py>(tensor: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let py = tensor.py();
    let torch = py.import("torch")?;
    if tensor.getattr("is_quantized")?.is_truthy()? {
        return Err(PyValueError::new_err("unsupported tensor dtype"));
    }
    let mut flat = tensor
        .call_method0("detach")?
        .call_method0("cpu")?
        .call_method0("resolve_conj")?
        .call_method0("resolve_neg")?
        .call_method0("contiguous")?
        .call_method1("reshape", (-1,))?;
    if flat.call_method1("stride", (0,))?.extract::<i64>()? != 1 {
        let kwargs = [("memory_format", torch.getattr("contiguous_format")?)].into_py_dict(py)?;
        flat = flat.call_method("clone", (), Some(&kwargs))?;
    }
    let data = flat
        .call_method1("view", (torch.getattr("uint8")?,))?
        .call_method0("numpy")?;
    let out = PyDict::new(py);
    out.set_item("__tensor__", true)?;
    out.set_item(
        "dtype",
        tensor
            .getattr("dtype")?
            .str()?
            .to_str()?
            .trim_start_matches("torch."),
    )?;
    out.set_item("shape", tensor.getattr("shape")?.extract::<Vec<usize>>()?)?;
    out.set_item("data", PyMemoryView::from(&data)?)?;
    Ok(out)
}

#[pyfunction]
pub(super) fn decode_tensor<'py>(record: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    let py = record.py();
    let shape = record.as_any().get_item("shape")?.extract::<Vec<usize>>()?;
    let dtype = record.as_any().get_item("dtype")?;
    let mut data = record.as_any().get_item("data")?;
    if data.is_instance_of::<PyMemoryView>() || data.is_instance_of::<PyByteArray>() {
        data = py.get_type::<PyBytes>().call1((data,))?;
    }
    restore_tensor(
        py,
        dtype.extract()?,
        &shape,
        data.cast::<PyBytes>()?.as_bytes(),
    )
}

pub fn restore_tensor<'py>(
    py: Python<'py>,
    dtype: &str,
    shape: &[usize],
    data: &[u8],
) -> PyResult<Bound<'py, PyAny>> {
    let torch = py.import("torch")?;
    let name = dtype.strip_prefix("torch.").unwrap_or(dtype);
    let kind = torch.getattr(name)?;
    if !kind.is_instance(&torch.getattr("dtype")?)? || kind.str()?.to_str()?.starts_with("torch.q")
    {
        return Err(PyValueError::new_err("unsupported tensor dtype"));
    }
    let width = kind.getattr("itemsize")?.extract::<usize>()?;
    let bytes = shape
        .iter()
        .try_fold(width, |n, &dim| n.checked_mul(dim.max(1)))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("tensor shape overflow"))?;
    let expected = if shape.contains(&0) { 0 } else { bytes };
    if data.len() != expected {
        return Err(PyValueError::new_err(
            "tensor shape and byte length disagree",
        ));
    }
    let dims = PyTuple::new(py, shape)?;
    let kwargs = [("dtype", kind)].into_py_dict(py)?;
    if data.is_empty() {
        kwargs.set_item("device", "cpu")?;
        return torch.call_method("empty", (dims,), Some(&kwargs));
    }
    let storage = PyByteArray::new_with(py, data.len(), |dst| {
        dst.copy_from_slice(data);
        Ok(())
    })?;
    torch
        .call_method("frombuffer", (storage,), Some(&kwargs))?
        .call_method1("reshape", (dims,))
}
