// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Python bindings for the experimental wire envelope and SHM descriptors.

use omni_wire_schema::wire::{
    pack_shape, pack_shm_name, CancelReason, ControlEvent, DType, OnDemandShmHandle, PixelLayout,
    PoolBounds, ProtoVersion, SessionKey, ShmTensorHandle, SlotHeaderSnapshot, SlotState,
    TensorRef, WireEnvelope, WireError as CoreError, HMAC_TAG_LEN, MAX_INLINE_BYTES, MAX_NDIM,
    MAX_PARAMS_BYTES, MAX_PAYLOAD_BYTES, MAX_REFS, MAX_REQ_ID_BYTES, ON_DEMAND_HANDLE_LEN,
    SESSION_KEY_LEN, SHM_HANDLE_LEN, SHM_NAME_LEN, SLOT_HEADER_LEN, WIRE_MAGIC,
};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyTuple};
use std::borrow::Cow;

pyo3::create_exception!(_omni_control, WireError, pyo3::exceptions::PyValueError);
pyo3::create_exception!(_omni_control, WireAuthenticationError, WireError);

fn to_py(e: CoreError) -> PyErr {
    match e {
        CoreError::Authentication => WireAuthenticationError::new_err(e.to_string()),
        other => WireError::new_err(other.to_string()),
    }
}

fn bad(msg: String) -> PyErr {
    WireError::new_err(msg)
}

fn session_key(key: &[u8]) -> PyResult<SessionKey> {
    SessionKey::from_bytes(key).map_err(to_py)
}

fn dtype(name: &str) -> PyResult<DType> {
    DType::from_name(name).ok_or_else(|| bad(format!("unknown dtype {name:?}")))
}

fn state_name(state: SlotState) -> &'static str {
    match state {
        SlotState::Free => "free",
        SlotState::Writing => "writing",
        SlotState::Published => "published",
        SlotState::Stalled => "stalled",
    }
}

fn state_from_name(name: &str) -> PyResult<SlotState> {
    [
        SlotState::Free,
        SlotState::Writing,
        SlotState::Published,
        SlotState::Stalled,
    ]
    .into_iter()
    .find(|s| state_name(*s) == name)
    .ok_or_else(|| bad(format!("unknown slot state {name:?}")))
}

fn layout_name(layout: PixelLayout) -> &'static str {
    match layout {
        PixelLayout::None => "none",
        PixelLayout::Rgb24 => "rgb24",
        PixelLayout::Yuv420p => "yuv420p",
    }
}

fn layout_from_name(name: &str) -> PyResult<PixelLayout> {
    [PixelLayout::None, PixelLayout::Rgb24, PixelLayout::Yuv420p]
        .into_iter()
        .find(|l| layout_name(*l) == name)
        .ok_or_else(|| bad(format!("unknown pixel layout {name:?}")))
}

fn shape_tuple<'py>(py: Python<'py>, dims: &[u64]) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, dims)
}

fn check_limit(field: &'static str, len: usize, limit: usize) -> PyResult<()> {
    if len > limit {
        return Err(to_py(CoreError::Limit {
            field,
            value: len as u64,
            limit: limit as u64,
        }));
    }
    Ok(())
}

fn byte_len(value: &Bound<'_, PyAny>) -> Option<usize> {
    if let Ok(b) = value.cast::<PyBytes>() {
        Some(b.as_bytes().len())
    } else if let Ok(b) = value.cast::<PyByteArray>() {
        Some(b.len())
    } else {
        None
    }
}

fn pack_dims(shape: &Bound<'_, PyAny>) -> PyResult<([u64; MAX_NDIM], u8)> {
    check_limit("ndim", shape.len()?, MAX_NDIM)?;
    let dims: Vec<u64> = shape.extract()?;
    pack_shape(&dims).map_err(to_py)
}

/// Returns the schema hash for protocol version 1 or 2.
#[pyfunction]
fn wire_schema_hash(proto_ver: u16) -> PyResult<u64> {
    Ok(ProtoVersion::from_u16(proto_ver)
        .map_err(to_py)?
        .schema_hash())
}

/// Validates and signs a 96-byte pool handle.
#[pyfunction]
#[pyo3(signature = (key, *, offset, nbytes, monotonic_id, shape, dtype, pool_id, generation, slot_id, pool_size, slot_count))]
#[allow(clippy::too_many_arguments)]
fn wire_sign_shm_handle<'py>(
    py: Python<'py>,
    key: Cow<'_, [u8]>,
    offset: u64,
    nbytes: u64,
    monotonic_id: u64,
    shape: &Bound<'_, PyAny>,
    dtype: &str,
    pool_id: u16,
    generation: u16,
    slot_id: u16,
    pool_size: u64,
    slot_count: u16,
) -> PyResult<Bound<'py, PyBytes>> {
    let key = session_key(&key)?;
    let (shape, ndim) = pack_dims(shape)?;
    let mut handle = ShmTensorHandle {
        offset,
        nbytes,
        monotonic_id,
        shape,
        hmac_tag: [0; HMAC_TAG_LEN],
        pool_id,
        generation,
        slot_id,
        dtype: self::dtype(dtype)?,
        ndim,
    };
    let bounds = PoolBounds {
        pool_id,
        generation,
        pool_size,
        slot_count,
    };
    handle.sign(&key, &bounds).map_err(to_py)?;
    Ok(PyBytes::new(py, &handle.encode()))
}

/// Verifies a 96-byte pool handle and returns its fields.
#[pyfunction]
#[pyo3(signature = (key, data, *, pool_id, generation, pool_size, slot_count))]
fn wire_verify_shm_handle<'py>(
    py: Python<'py>,
    key: Cow<'_, [u8]>,
    data: Cow<'_, [u8]>,
    pool_id: u16,
    generation: u16,
    pool_size: u64,
    slot_count: u16,
) -> PyResult<Bound<'py, PyDict>> {
    let key = session_key(&key)?;
    let handle = ShmTensorHandle::decode(&data).map_err(to_py)?;
    let bounds = PoolBounds {
        pool_id,
        generation,
        pool_size,
        slot_count,
    };
    handle.verify(&key, &bounds).map_err(to_py)?;
    let out = PyDict::new(py);
    out.set_item("offset", handle.offset)?;
    out.set_item("nbytes", handle.nbytes)?;
    out.set_item("monotonic_id", handle.monotonic_id)?;
    out.set_item("shape", shape_tuple(py, handle.dims())?)?;
    out.set_item("dtype", handle.dtype.name())?;
    out.set_item("pool_id", handle.pool_id)?;
    out.set_item("generation", handle.generation)?;
    out.set_item("slot_id", handle.slot_id)?;
    Ok(out)
}

/// Validates and signs a 112-byte overflow segment descriptor.
#[pyfunction]
#[pyo3(signature = (key, *, shm_name, nbytes, monotonic_id, shape, dtype, max_nbytes))]
#[allow(clippy::too_many_arguments)]
fn wire_sign_on_demand_handle<'py>(
    py: Python<'py>,
    key: Cow<'_, [u8]>,
    shm_name: &str,
    nbytes: u64,
    monotonic_id: u64,
    shape: &Bound<'_, PyAny>,
    dtype: &str,
    max_nbytes: u64,
) -> PyResult<Bound<'py, PyBytes>> {
    let key = session_key(&key)?;
    let (shape, ndim) = pack_dims(shape)?;
    let mut handle = OnDemandShmHandle {
        shm_name: pack_shm_name(shm_name).map_err(to_py)?,
        nbytes,
        monotonic_id,
        shape,
        dtype: self::dtype(dtype)?,
        ndim,
        hmac_tag: [0; HMAC_TAG_LEN],
    };
    handle.sign(&key, max_nbytes).map_err(to_py)?;
    Ok(PyBytes::new(py, &handle.encode()))
}

/// Verifies a 112-byte overflow descriptor and returns its fields.
#[pyfunction]
#[pyo3(signature = (key, data, *, max_nbytes))]
fn wire_verify_on_demand_handle<'py>(
    py: Python<'py>,
    key: Cow<'_, [u8]>,
    data: Cow<'_, [u8]>,
    max_nbytes: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let key = session_key(&key)?;
    let handle = OnDemandShmHandle::decode(&data).map_err(to_py)?;
    handle.verify(&key, max_nbytes).map_err(to_py)?;
    let out = PyDict::new(py);
    out.set_item("shm_name", handle.name().map_err(to_py)?)?;
    out.set_item("nbytes", handle.nbytes)?;
    out.set_item("monotonic_id", handle.monotonic_id)?;
    out.set_item("shape", shape_tuple(py, handle.dims())?)?;
    out.set_item("dtype", handle.dtype.name())?;
    Ok(out)
}

fn require_keys(event: &Bound<'_, PyDict>, kind: &str, keys: &[&str]) -> PyResult<()> {
    for (k, _) in event.iter() {
        let name: &str = k
            .extract()
            .map_err(|_| bad("event keys must be strings".to_owned()))?;
        if name != "kind" && !keys.contains(&name) {
            return Err(bad(format!("unexpected key {name:?} for {kind} event")));
        }
    }
    for k in keys {
        if !event.contains(*k)? {
            return Err(bad(format!("missing key {k:?} for {kind} event")));
        }
    }
    Ok(())
}

fn item<'py>(event: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    event
        .get_item(key)?
        .ok_or_else(|| bad(format!("missing key {key:?}")))
}

fn bytes_item(
    event: &Bound<'_, PyDict>,
    key: &str,
    field: &'static str,
    limit: usize,
) -> PyResult<Vec<u8>> {
    let value = item(event, key)?;
    let len = byte_len(&value).ok_or_else(|| bad(format!("{key:?} must be bytes")))?;
    check_limit(field, len, limit)?;
    let data: Cow<'_, [u8]> = value.extract()?;
    Ok(data.into_owned())
}

fn refs_item(event: &Bound<'_, PyDict>) -> PyResult<Vec<TensorRef>> {
    let value = item(event, "refs")?;
    let list = value
        .cast::<PyList>()
        .map_err(|_| bad("\"refs\" must be a list of handle bytes".to_owned()))?;
    check_limit("refs", list.len(), MAX_REFS)?;
    let mut refs = Vec::with_capacity(list.len());
    for r in list.iter() {
        let len = byte_len(&r).ok_or_else(|| bad("each ref must be handle bytes".to_owned()))?;
        if len != SHM_HANDLE_LEN && len != ON_DEMAND_HANDLE_LEN {
            return Err(to_py(CoreError::Invalid {
                field: "tensor ref",
                reason: "handle must be 96 or 112 bytes",
            }));
        }
        let raw: Cow<'_, [u8]> = r.extract()?;
        refs.push(TensorRef::decode_raw(&raw).map_err(to_py)?);
    }
    Ok(refs)
}

fn parse_event(event: &Bound<'_, PyDict>) -> PyResult<ControlEvent> {
    let kind: String = item(event, "kind")?
        .extract()
        .map_err(|_| bad("\"kind\" must be a string".to_owned()))?;
    match kind.as_str() {
        "submit" => {
            require_keys(event, &kind, &["params", "refs"])?;
            Ok(ControlEvent::Submit {
                params: bytes_item(event, "params", "params bytes", MAX_PARAMS_BYTES)?,
                refs: refs_item(event)?,
            })
        }
        "cancel" => {
            require_keys(event, &kind, &["reason"])?;
            let name: String = item(event, "reason")?.extract()?;
            let reason = CancelReason::from_name(&name)
                .ok_or_else(|| bad(format!("unknown cancel reason {name:?}")))?;
            Ok(ControlEvent::Cancel { reason })
        }
        "chunk" => {
            require_keys(event, &kind, &["seq", "last", "inline", "refs"])?;
            Ok(ControlEvent::Chunk {
                seq: item(event, "seq")?.extract()?,
                last: item(event, "last")?.extract()?,
                inline: bytes_item(event, "inline", "inline bytes", MAX_INLINE_BYTES)?,
                refs: refs_item(event)?,
            })
        }
        "ack" => {
            require_keys(event, &kind, &["next_seq"])?;
            Ok(ControlEvent::Ack {
                next_seq: item(event, "next_seq")?.extract()?,
            })
        }
        "resume" => {
            require_keys(event, &kind, &["prev_epoch", "next_seq"])?;
            Ok(ControlEvent::Resume {
                prev_epoch: item(event, "prev_epoch")?.extract()?,
                next_seq: item(event, "next_seq")?.extract()?,
            })
        }
        other => Err(bad(format!("unknown event kind {other:?}"))),
    }
}

fn refs_list<'py>(py: Python<'py>, refs: &[TensorRef]) -> PyResult<Bound<'py, PyList>> {
    PyList::new(py, refs.iter().map(|r| PyBytes::new(py, &r.encode_raw())))
}

fn event_dict<'py>(py: Python<'py>, event: &ControlEvent) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("kind", event.kind())?;
    match event {
        ControlEvent::Submit { params, refs } => {
            out.set_item("params", PyBytes::new(py, params))?;
            out.set_item("refs", refs_list(py, refs)?)?;
        }
        ControlEvent::Cancel { reason } => out.set_item("reason", reason.name())?,
        ControlEvent::Chunk {
            seq,
            last,
            inline,
            refs,
        } => {
            out.set_item("seq", seq)?;
            out.set_item("last", last)?;
            out.set_item("inline", PyBytes::new(py, inline))?;
            out.set_item("refs", refs_list(py, refs)?)?;
        }
        ControlEvent::Ack { next_seq } => out.set_item("next_seq", next_seq)?,
        ControlEvent::Resume {
            prev_epoch,
            next_seq,
        } => {
            out.set_item("prev_epoch", prev_epoch)?;
            out.set_item("next_seq", next_seq)?;
        }
    }
    Ok(out)
}

/// Encodes one envelope frame. Handle refs are raw 96- or 112-byte descriptors.
#[pyfunction]
#[pyo3(signature = (req_id, stage_id, epoch, event, *, proto_ver = ProtoVersion::CURRENT.as_u16()))]
fn wire_encode_envelope<'py>(
    py: Python<'py>,
    req_id: &str,
    stage_id: u32,
    epoch: u64,
    event: &Bound<'py, PyDict>,
    proto_ver: u16,
) -> PyResult<Bound<'py, PyBytes>> {
    let proto_ver = ProtoVersion::from_u16(proto_ver).map_err(to_py)?;
    check_limit("req_id bytes", req_id.len(), MAX_REQ_ID_BYTES)?;
    let envelope = WireEnvelope {
        proto_ver,
        req_id: req_id.to_owned(),
        stage_id,
        epoch,
        event: parse_event(event)?,
    };
    Ok(PyBytes::new(py, &envelope.encode().map_err(to_py)?))
}

/// Decodes one envelope frame. Returned refs are unverified handle bytes.
#[pyfunction]
fn wire_decode_envelope<'py>(py: Python<'py>, data: Cow<'_, [u8]>) -> PyResult<Bound<'py, PyDict>> {
    let envelope = WireEnvelope::decode(&data).map_err(to_py)?;
    let out = PyDict::new(py);
    out.set_item("proto_ver", envelope.proto_ver.as_u16())?;
    out.set_item("req_id", &envelope.req_id)?;
    out.set_item("stage_id", envelope.stage_id)?;
    out.set_item("epoch", envelope.epoch)?;
    out.set_item("event", event_dict(py, &envelope.event)?)?;
    Ok(out)
}

/// Encodes a copy of the 64-byte slot header.
#[pyfunction]
#[pyo3(signature = (*, state, reader_count, expected_readers, pixel_layout, slot_monotonic_id))]
fn wire_encode_slot_header<'py>(
    py: Python<'py>,
    state: &str,
    reader_count: u32,
    expected_readers: u32,
    pixel_layout: &str,
    slot_monotonic_id: u64,
) -> PyResult<Bound<'py, PyBytes>> {
    let snapshot = SlotHeaderSnapshot {
        state: state_from_name(state)?,
        reader_count,
        expected_readers,
        flags: layout_from_name(pixel_layout)?,
        slot_monotonic_id,
    };
    Ok(PyBytes::new(py, &snapshot.encode()))
}

/// Decodes a copy of the 64-byte slot header.
#[pyfunction]
fn wire_decode_slot_header<'py>(
    py: Python<'py>,
    data: Cow<'_, [u8]>,
) -> PyResult<Bound<'py, PyDict>> {
    let snapshot = SlotHeaderSnapshot::decode(&data).map_err(to_py)?;
    let out = PyDict::new(py);
    out.set_item("state", state_name(snapshot.state))?;
    out.set_item("reader_count", snapshot.reader_count)?;
    out.set_item("expected_readers", snapshot.expected_readers)?;
    out.set_item("pixel_layout", layout_name(snapshot.flags))?;
    out.set_item("slot_monotonic_id", snapshot.slot_monotonic_id)?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("WireError", py.get_type::<WireError>())?;
    m.add(
        "WireAuthenticationError",
        py.get_type::<WireAuthenticationError>(),
    )?;
    m.add("WIRE_MAGIC", WIRE_MAGIC)?;
    m.add("WIRE_PROTO_VERSION", ProtoVersion::CURRENT.as_u16())?;
    m.add(
        "WIRE_PREVIOUS_PROTO_VERSION",
        ProtoVersion::PREVIOUS.as_u16(),
    )?;
    m.add("WIRE_SHM_HANDLE_LEN", SHM_HANDLE_LEN)?;
    m.add("WIRE_ON_DEMAND_HANDLE_LEN", ON_DEMAND_HANDLE_LEN)?;
    m.add("WIRE_SLOT_HEADER_LEN", SLOT_HEADER_LEN)?;
    m.add("WIRE_SHM_NAME_LEN", SHM_NAME_LEN)?;
    m.add("WIRE_SESSION_KEY_LEN", SESSION_KEY_LEN)?;
    m.add("WIRE_MAX_NDIM", MAX_NDIM)?;
    m.add("WIRE_MAX_REQ_ID_BYTES", MAX_REQ_ID_BYTES)?;
    m.add("WIRE_MAX_PARAMS_BYTES", MAX_PARAMS_BYTES)?;
    m.add("WIRE_MAX_INLINE_BYTES", MAX_INLINE_BYTES)?;
    m.add("WIRE_MAX_REFS", MAX_REFS)?;
    m.add("WIRE_MAX_PAYLOAD_BYTES", MAX_PAYLOAD_BYTES)?;
    m.add(
        "WIRE_DTYPES",
        PyTuple::new(py, DType::ALL.iter().map(|d| d.name()))?,
    )?;
    m.add_function(wrap_pyfunction!(wire_schema_hash, m)?)?;
    m.add_function(wrap_pyfunction!(wire_sign_shm_handle, m)?)?;
    m.add_function(wrap_pyfunction!(wire_verify_shm_handle, m)?)?;
    m.add_function(wrap_pyfunction!(wire_sign_on_demand_handle, m)?)?;
    m.add_function(wrap_pyfunction!(wire_verify_on_demand_handle, m)?)?;
    m.add_function(wrap_pyfunction!(wire_encode_envelope, m)?)?;
    m.add_function(wrap_pyfunction!(wire_decode_envelope, m)?)?;
    m.add_function(wrap_pyfunction!(wire_encode_slot_header, m)?)?;
    m.add_function(wrap_pyfunction!(wire_decode_slot_header, m)?)?;
    Ok(())
}
