// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use omni_wire_schema::legacy_json::{
    HostConvert, HostField, HostLookup, HOST_REPLICA_EVENT, HOST_REPLICA_INFO, HOST_REPLICA_LIST,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PyString};

struct Host<'py> {
    status: Bound<'py, PyAny>,
    info: Option<Bound<'py, PyAny>>,
    now: Option<Bound<'py, PyAny>>,
}

fn lookup<'py>(
    payload: &Bound<'py, PyAny>,
    f: &HostField,
    host: &Host<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = payload.py();
    match f.lookup {
        HostLookup::Item => payload.get_item(f.name),
        HostLookup::Get => payload.call_method1("get", (f.name,)),
        HostLookup::GetOrEmptyList => payload.call_method1("get", (f.name, PyList::empty(py))),
        HostLookup::GetOrNow => {
            let get = payload.getattr("get")?;
            let now = host
                .now
                .as_ref()
                .ok_or_else(|| PyTypeError::new_err("missing clock"))?;
            get.call1((f.name, now.call0()?))
        }
    }
}

fn convert<'py>(
    value: Bound<'py, PyAny>,
    f: &HostField,
    host: &Host<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    match f.convert {
        HostConvert::Keep => Ok(value),
        HostConvert::Str => py.get_type::<PyString>().call1((value,)),
        HostConvert::Int => py.get_type::<PyInt>().call1((value,)),
        HostConvert::Float => py.get_type::<PyFloat>().call1((value,)),
        HostConvert::Status => host.status.call1((value,)),
        HostConvert::ReplicaInfos => {
            let info = host
                .info
                .as_ref()
                .ok_or_else(|| PyTypeError::new_err("missing replica type"))?;
            let out = PyList::empty(py);
            for rep in value.try_iter()? {
                out.append(build(&rep?, &HOST_REPLICA_INFO, info, host)?)?;
            }
            Ok(out.into_any())
        }
    }
}

fn build<'py>(
    payload: &Bound<'py, PyAny>,
    fields: &[HostField],
    cls: &Bound<'py, PyAny>,
    host: &Host<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(payload.py());
    for f in fields {
        kwargs.set_item(f.name, convert(lookup(payload, f, host)?, f, host)?)?;
    }
    cls.call((), Some(&kwargs))
}

fn is_dataclass(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    obj.get_type().hasattr("__dataclass_fields__")
}

fn project<'py>(obj: &Bound<'py, PyAny>, fields: &[HostField]) -> PyResult<Bound<'py, PyDict>> {
    if !is_dataclass(obj)? {
        return Err(PyTypeError::new_err(
            "asdict() should be called on dataclass instances",
        ));
    }
    let out = PyDict::new(obj.py());
    for f in fields {
        let value = obj.getattr(f.name)?;
        if f.convert == HostConvert::ReplicaInfos {
            let reps = PyList::empty(obj.py());
            for rep in value.try_iter()? {
                let rep = rep?;
                if is_dataclass(&rep)? {
                    reps.append(project(&rep, &HOST_REPLICA_INFO)?)?;
                } else {
                    reps.append(rep)?;
                }
            }
            out.set_item(f.name, reps)?;
        } else {
            out.set_item(f.name, value)?;
        }
    }
    Ok(out)
}

/// Build a `ReplicaList` from a JSON-decoded hub payload.
#[pyfunction]
fn replica_list_from_payload<'py>(
    payload: &Bound<'py, PyAny>,
    list_cls: &Bound<'py, PyAny>,
    info_cls: Bound<'py, PyAny>,
    status_cls: Bound<'py, PyAny>,
    now: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let host = Host {
        status: status_cls,
        info: Some(info_cls),
        now: Some(now),
    };
    build(payload, &HOST_REPLICA_LIST, list_cls, &host)
}

/// Build a `ReplicaEvent` from a JSON-decoded coordinator payload.
#[pyfunction]
fn replica_event_from_payload<'py>(
    payload: &Bound<'py, PyAny>,
    event_cls: &Bound<'py, PyAny>,
    status_cls: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let host = Host {
        status: status_cls,
        info: None,
        now: None,
    };
    build(payload, &HOST_REPLICA_EVENT, event_cls, &host)
}

/// Project a `ReplicaList` into the dict published to hubs.
#[pyfunction]
fn replica_list_to_payload<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    project(obj, &HOST_REPLICA_LIST)
}

/// Project a `ReplicaEvent` into the dict sent to the coordinator.
#[pyfunction]
fn replica_event_to_payload<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    project(obj, &HOST_REPLICA_EVENT)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(replica_list_from_payload, m)?)?;
    m.add_function(wrap_pyfunction!(replica_event_from_payload, m)?)?;
    m.add_function(wrap_pyfunction!(replica_list_to_payload, m)?)?;
    m.add_function(wrap_pyfunction!(replica_event_to_payload, m)?)?;
    Ok(())
}
