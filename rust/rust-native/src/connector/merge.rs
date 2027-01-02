// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList, PySet};

const DECODE: &str = "decode";
const START: &str = "decode_token_start";
const END: &str = "decode_token_end";

struct Merge<'py> {
    tensor: Bound<'py, PyAny>,
    cat: Bound<'py, PyAny>,
    overrides: Bound<'py, PySet>,
}

impl<'py> Merge<'py> {
    fn new(incoming: &Bound<'py, PyDict>) -> PyResult<Self> {
        let py = incoming.py();
        let torch = py.import("torch")?;
        let overrides = PySet::empty(py)?;
        if let Some(meta) = incoming.get_item("meta")?
            && let Some(keys) = meta.cast::<PyDict>()?.get_item("override_keys")?
        {
            for item in keys.try_iter()? {
                let key = item?;
                if let Ok(pair) = key.cast::<PyList>() {
                    overrides.add(pair.to_tuple())?;
                } else {
                    overrides.add(key)?;
                }
            }
        }
        Ok(Self {
            tensor: torch.getattr("Tensor")?,
            cat: torch.getattr("cat")?,
            overrides,
        })
    }

    fn combine(
        &self,
        old: Option<Bound<'py, PyAny>>,
        value: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Some(old) = old {
            if value.is_instance(&self.tensor)? && old.is_instance(&self.tensor)? {
                return self.cat.call1(((old, value),));
            }
            if value.is_instance_of::<PyList>() && old.is_instance_of::<PyList>() {
                return old.add(value);
            }
        }
        Ok(value)
    }

    fn span(
        &self,
        fields: &Bound<'py, PyDict>,
    ) -> PyResult<Option<(Bound<'py, PyAny>, i128, i128)>> {
        let (Some(t), Some(start), Some(end)) = (
            fields.get_item(DECODE)?,
            fields.get_item(START)?,
            fields.get_item(END)?,
        ) else {
            return Ok(None);
        };
        if !t.is_instance(&self.tensor)?
            || !start.is_instance_of::<PyInt>()
            || !end.is_instance_of::<PyInt>()
        {
            return Ok(None);
        }
        let (start, end) = (start.extract::<i128>()?, end.extract::<i128>()?);
        if start < 0
            || end < start
            || end - start != t.getattr("shape")?.get_item(0)?.extract::<i128>()?
        {
            return Ok(None);
        }
        Ok(Some((t, start, end)))
    }

    fn merge_span(
        &self,
        out: &Bound<'py, PyDict>,
        incoming: &Bound<'py, PyDict>,
    ) -> PyResult<bool> {
        let (Some((old, start, end)), Some((new, lo, hi))) =
            (self.span(out)?, self.span(incoming)?)
        else {
            return Ok(false);
        };
        let new = new.call_method1("to", (&old,))?;
        let overlap = end - lo;
        if overlap < 0 {
            return Ok(false);
        }
        let combined = if overlap == 0 && start == end {
            new
        } else if overlap > 0 && hi <= end {
            return Ok(true);
        } else {
            let tail = if overlap > 0 {
                new.call_method1("narrow", (0, overlap, hi - end))?
            } else {
                new
            };
            self.cat.call1(((old, tail),))?
        };
        out.set_item(DECODE, combined)?;
        out.set_item(START, start)?;
        out.set_item(END, hi)?;
        Ok(true)
    }

    fn fields(
        &self,
        key: &Bound<'py, PyAny>,
        old: Option<Bound<'py, PyAny>>,
        incoming: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (out, had_fields) = match old.and_then(|v| v.cast_into::<PyDict>().ok()) {
            Some(fields) => (fields.copy()?, true),
            None => (PyDict::new(incoming.py()), false),
        };
        let span = had_fields
            && key.eq("embed")?
            && incoming.contains(DECODE)?
            && !self.overrides.contains((key, DECODE))?
            && self.merge_span(&out, incoming)?;
        let meta = key.eq("meta")?;
        for (qual, value) in incoming {
            if span && (qual.eq(DECODE)? || qual.eq(START)? || qual.eq(END)?) {
                continue;
            }
            let next = if meta || self.overrides.contains((key, &qual))? {
                value
            } else {
                self.combine(out.get_item(&qual)?, value)?
            };
            out.set_item(qual, next)?;
        }
        Ok(out)
    }
}

#[pyfunction(signature = (origin, incoming))]
pub(super) fn merge_payload<'py>(
    origin: Option<&Bound<'py, PyDict>>,
    incoming: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let Some(origin) = origin else {
        return incoming.copy();
    };
    let merge = Merge::new(incoming)?;
    let out = origin.copy()?;
    for (key, value) in incoming {
        let old = origin.get_item(&key)?;
        let next = if let Ok(fields) = value.cast::<PyDict>() {
            merge.fields(&key, old, fields)?.into_any()
        } else if merge.overrides.contains(&key)? {
            value
        } else {
            merge.combine(old, value)?
        };
        out.set_item(key, next)?;
    }
    Ok(out)
}
