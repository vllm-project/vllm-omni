// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::handle::{OnDemandShmHandle, ShmTensorHandle, ON_DEMAND_HANDLE_LEN, SHM_HANDLE_LEN};
use super::{Reader, WireError};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

/// `b"OMNW"` read as a little-endian `u32`.
pub const WIRE_MAGIC: u32 = u32::from_le_bytes(*b"OMNW");
/// Bytes before the first variable field: magic, version, field count and schema hash.
pub const ENVELOPE_HEADER_LEN: usize = 16;
pub const MAX_REQ_ID_BYTES: usize = 256;
pub const MAX_PARAMS_BYTES: usize = 64 * 1024;
pub const MAX_INLINE_BYTES: usize = 64 * 1024;
pub const MAX_REFS: usize = 64;
pub const MAX_PAYLOAD_BYTES: usize = 128 * 1024;

const SCHEMA_V1: &str = "omni-wire/1;magic:u32;proto_ver:u16;field_count:u16;schema_hash:u64;\
req_id:str16;stage_id:u32;payload:bytes32;\
events:submit=1,cancel=2,chunk=3,ack=4;refs:shm96=1,ondemand112=2";
const SCHEMA_V2: &str = "omni-wire/2;magic:u32;proto_ver:u16;field_count:u16;schema_hash:u64;\
req_id:str16;stage_id:u32;epoch:u64;payload:bytes32;\
events:submit=1,cancel=2,chunk=3,ack=4,resume=5;refs:shm96=1,ondemand112=2";

const KIND_SUBMIT: u8 = 1;
const KIND_CANCEL: u8 = 2;
const KIND_CHUNK: u8 = 3;
const KIND_ACK: u8 = 4;
const KIND_RESUME: u8 = 5;
const REF_POOL: u8 = 1;
const REF_ON_DEMAND: u8 = 2;
const CHUNK_LAST: u8 = 0x01;

/// Accepted envelope versions. Decoders accept exactly the previous and current version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum ProtoVersion {
    /// Turn-based envelope without `epoch` or `Resume`.
    V1 = 1,
    /// Adds `epoch` and `Resume` for full-duplex sessions.
    V2 = 2,
}

impl ProtoVersion {
    pub const CURRENT: Self = Self::V2;
    pub const PREVIOUS: Self = Self::V1;

    pub fn from_u16(value: u16) -> Result<Self, WireError> {
        match value {
            1 => Ok(Self::V1),
            2 => Ok(Self::V2),
            other => Err(WireError::UnsupportedVersion(other)),
        }
    }

    pub fn as_u16(self) -> u16 {
        self as u16
    }

    /// Number of logical `WireEnvelope` fields, including the header fields.
    pub fn field_count(self) -> u16 {
        match self {
            Self::V1 => 7,
            Self::V2 => 8,
        }
    }

    /// Canonical schema descriptor hashed into `schema_hash`.
    pub fn schema_descriptor(self) -> &'static str {
        match self {
            Self::V1 => SCHEMA_V1,
            Self::V2 => SCHEMA_V2,
        }
    }

    /// First eight bytes of SHA-256 over the descriptor, read little-endian.
    pub fn schema_hash(self) -> u64 {
        static HASHES: [OnceLock<u64>; 2] = [OnceLock::new(), OnceLock::new()];
        *HASHES[usize::from(self.as_u16() - 1)].get_or_init(|| {
            let digest = Sha256::digest(self.schema_descriptor().as_bytes());
            u64::from_le_bytes(digest[..8].try_into().expect("digest has 32 bytes"))
        })
    }

    fn has_epoch(self) -> bool {
        self == Self::V2
    }
}

/// Why a request was cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CancelReason {
    Client = 1,
    Timeout = 2,
    Error = 3,
    /// A newer duplex turn replaced this one.
    Superseded = 4,
}

impl CancelReason {
    pub const ALL: &'static [CancelReason] =
        &[Self::Client, Self::Timeout, Self::Error, Self::Superseded];

    pub fn from_code(code: u8) -> Result<Self, WireError> {
        match code {
            1 => Ok(Self::Client),
            2 => Ok(Self::Timeout),
            3 => Ok(Self::Error),
            4 => Ok(Self::Superseded),
            _ => Err(WireError::UnknownCode {
                field: "cancel reason",
                value: code.into(),
            }),
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|r| r.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Client => "client",
            Self::Timeout => "timeout",
            Self::Error => "error",
            Self::Superseded => "superseded",
        }
    }
}

/// A tensor carried by reference. Tags are verified separately with the session key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorRef {
    Pool(ShmTensorHandle),
    OnDemand(OnDemandShmHandle),
}

impl TensorRef {
    pub fn validate_structure(&self) -> Result<(), WireError> {
        match self {
            Self::Pool(h) => h.validate_structure(),
            Self::OnDemand(h) => h.validate_structure(),
        }
    }

    /// Decodes a raw handle, selecting the kind by its fixed length.
    pub fn decode_raw(data: &[u8]) -> Result<Self, WireError> {
        match data.len() {
            SHM_HANDLE_LEN => ShmTensorHandle::decode(data).map(Self::Pool),
            ON_DEMAND_HANDLE_LEN => OnDemandShmHandle::decode(data).map(Self::OnDemand),
            _ => Err(WireError::Invalid {
                field: "tensor ref",
                reason: "handle must be 96 or 112 bytes",
            }),
        }
    }

    /// Returns the raw handle bytes without the reference tag.
    pub fn encode_raw(&self) -> Vec<u8> {
        match self {
            Self::Pool(h) => h.encode().to_vec(),
            Self::OnDemand(h) => h.encode().to_vec(),
        }
    }
}

/// Typed control event carried in the envelope payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlEvent {
    /// Submits work to a stage. `params` is opaque to the wire layer.
    Submit {
        params: Vec<u8>,
        refs: Vec<TensorRef>,
    },
    Cancel {
        reason: CancelReason,
    },
    /// One streamed output chunk. `seq` starts at zero within an epoch.
    Chunk {
        seq: u64,
        last: bool,
        inline: Vec<u8>,
        refs: Vec<TensorRef>,
    },
    /// Cumulative acknowledgement: every chunk below `next_seq` was received.
    Ack {
        next_seq: u64,
    },
    /// Continues a stream in the envelope epoch after `prev_epoch`, starting at `next_seq`.
    Resume {
        prev_epoch: u64,
        next_seq: u64,
    },
}

impl ControlEvent {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Submit { .. } => "submit",
            Self::Cancel { .. } => "cancel",
            Self::Chunk { .. } => "chunk",
            Self::Ack { .. } => "ack",
            Self::Resume { .. } => "resume",
        }
    }
}

/// The RFC `WireEnvelope`. Magic, field count and schema hash derive from `proto_ver`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireEnvelope {
    pub proto_ver: ProtoVersion,
    pub req_id: String,
    pub stage_id: u32,
    /// Always zero for [`ProtoVersion::V1`].
    pub epoch: u64,
    pub event: ControlEvent,
}

fn check_limit(field: &'static str, len: usize, limit: usize) -> Result<(), WireError> {
    if len > limit {
        return Err(WireError::Limit {
            field,
            value: len as u64,
            limit: limit as u64,
        });
    }
    Ok(())
}

fn check_refs(refs: &[TensorRef]) -> Result<(), WireError> {
    check_limit("refs", refs.len(), MAX_REFS)?;
    refs.iter().try_for_each(TensorRef::validate_structure)
}

impl WireEnvelope {
    /// Checks request ID, version-specific fields, limits and handle structure.
    pub fn validate(&self) -> Result<(), WireError> {
        check_limit("req_id bytes", self.req_id.len(), MAX_REQ_ID_BYTES)?;
        if self.req_id.trim().is_empty() {
            return Err(WireError::Invalid {
                field: "req_id",
                reason: "must contain a non-whitespace character",
            });
        }
        if !self.proto_ver.has_epoch() && self.epoch != 0 {
            return Err(WireError::Invalid {
                field: "epoch",
                reason: "protocol version 1 has no epoch",
            });
        }
        match &self.event {
            ControlEvent::Submit { params, refs } => {
                check_limit("params bytes", params.len(), MAX_PARAMS_BYTES)?;
                check_refs(refs)
            }
            ControlEvent::Chunk { inline, refs, .. } => {
                check_limit("inline bytes", inline.len(), MAX_INLINE_BYTES)?;
                check_refs(refs)
            }
            ControlEvent::Cancel { .. } | ControlEvent::Ack { .. } => Ok(()),
            ControlEvent::Resume { prev_epoch, .. } => {
                if !self.proto_ver.has_epoch() {
                    return Err(WireError::Invalid {
                        field: "event",
                        reason: "resume requires protocol version 2",
                    });
                }
                if *prev_epoch >= self.epoch {
                    return Err(WireError::Invalid {
                        field: "prev_epoch",
                        reason: "must be lower than the envelope epoch",
                    });
                }
                Ok(())
            }
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        self.validate()?;
        let payload = encode_event(&self.event);
        check_limit("payload bytes", payload.len(), MAX_PAYLOAD_BYTES)?;
        let mut out =
            Vec::with_capacity(ENVELOPE_HEADER_LEN + 18 + self.req_id.len() + payload.len());
        out.extend_from_slice(&WIRE_MAGIC.to_le_bytes());
        out.extend_from_slice(&self.proto_ver.as_u16().to_le_bytes());
        out.extend_from_slice(&self.proto_ver.field_count().to_le_bytes());
        out.extend_from_slice(&self.proto_ver.schema_hash().to_le_bytes());
        out.extend_from_slice(&(self.req_id.len() as u16).to_le_bytes());
        out.extend_from_slice(self.req_id.as_bytes());
        out.extend_from_slice(&self.stage_id.to_le_bytes());
        if self.proto_ver.has_epoch() {
            out.extend_from_slice(&self.epoch.to_le_bytes());
        }
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Decodes one complete frame. Trailing bytes and any unknown code are rejected.
    pub fn decode(data: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(data, "envelope");
        let magic = r.u32()?;
        if magic != WIRE_MAGIC {
            return Err(WireError::BadMagic(magic));
        }
        let proto_ver = ProtoVersion::from_u16(r.u16()?)?;
        let field_count = r.u16()?;
        if field_count != proto_ver.field_count() {
            return Err(WireError::FieldCount {
                version: proto_ver.as_u16(),
                expected: proto_ver.field_count(),
                actual: field_count,
            });
        }
        let schema_hash = r.u64()?;
        if schema_hash != proto_ver.schema_hash() {
            return Err(WireError::SchemaHash {
                version: proto_ver.as_u16(),
                expected: proto_ver.schema_hash(),
                actual: schema_hash,
            });
        }
        let req_len = usize::from(r.u16()?);
        check_limit("req_id bytes", req_len, MAX_REQ_ID_BYTES)?;
        let req_id = std::str::from_utf8(r.take(req_len)?)
            .map_err(|_| WireError::Invalid {
                field: "req_id",
                reason: "not valid UTF-8",
            })?
            .to_owned();
        let stage_id = r.u32()?;
        let epoch = if proto_ver.has_epoch() { r.u64()? } else { 0 };
        let payload_len = r.u32()? as usize;
        check_limit("payload bytes", payload_len, MAX_PAYLOAD_BYTES)?;
        let payload = r.take(payload_len)?;
        r.finish()?;
        let envelope = Self {
            proto_ver,
            req_id,
            stage_id,
            epoch,
            event: decode_event(payload, proto_ver)?,
        };
        envelope.validate()?;
        Ok(envelope)
    }
}

fn put_refs(out: &mut Vec<u8>, refs: &[TensorRef]) {
    out.extend_from_slice(&(refs.len() as u16).to_le_bytes());
    for r in refs {
        match r {
            TensorRef::Pool(h) => {
                out.push(REF_POOL);
                out.extend_from_slice(&h.encode());
            }
            TensorRef::OnDemand(h) => {
                out.push(REF_ON_DEMAND);
                out.extend_from_slice(&h.encode());
            }
        }
    }
}

fn put_bytes32(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
}

fn encode_event(event: &ControlEvent) -> Vec<u8> {
    let mut out = Vec::new();
    match event {
        ControlEvent::Submit { params, refs } => {
            out.push(KIND_SUBMIT);
            put_bytes32(&mut out, params);
            put_refs(&mut out, refs);
        }
        ControlEvent::Cancel { reason } => {
            out.push(KIND_CANCEL);
            out.push(*reason as u8);
        }
        ControlEvent::Chunk {
            seq,
            last,
            inline,
            refs,
        } => {
            out.push(KIND_CHUNK);
            out.extend_from_slice(&seq.to_le_bytes());
            out.push(if *last { CHUNK_LAST } else { 0 });
            put_bytes32(&mut out, inline);
            put_refs(&mut out, refs);
        }
        ControlEvent::Ack { next_seq } => {
            out.push(KIND_ACK);
            out.extend_from_slice(&next_seq.to_le_bytes());
        }
        ControlEvent::Resume {
            prev_epoch,
            next_seq,
        } => {
            out.push(KIND_RESUME);
            out.extend_from_slice(&prev_epoch.to_le_bytes());
            out.extend_from_slice(&next_seq.to_le_bytes());
        }
    }
    out
}

fn take_bytes32(
    r: &mut Reader<'_>,
    field: &'static str,
    limit: usize,
) -> Result<Vec<u8>, WireError> {
    let len = r.u32()? as usize;
    check_limit(field, len, limit)?;
    Ok(r.take(len)?.to_vec())
}

fn take_refs(r: &mut Reader<'_>) -> Result<Vec<TensorRef>, WireError> {
    let count = usize::from(r.u16()?);
    check_limit("refs", count, MAX_REFS)?;
    let mut refs = Vec::with_capacity(count);
    for _ in 0..count {
        refs.push(match r.u8()? {
            REF_POOL => TensorRef::Pool(ShmTensorHandle::decode(r.take(SHM_HANDLE_LEN)?)?),
            REF_ON_DEMAND => {
                TensorRef::OnDemand(OnDemandShmHandle::decode(r.take(ON_DEMAND_HANDLE_LEN)?)?)
            }
            tag => {
                return Err(WireError::UnknownCode {
                    field: "tensor ref tag",
                    value: tag.into(),
                })
            }
        });
    }
    Ok(refs)
}

fn decode_event(payload: &[u8], proto_ver: ProtoVersion) -> Result<ControlEvent, WireError> {
    let mut r = Reader::new(payload, "payload");
    let event = match r.u8()? {
        KIND_SUBMIT => ControlEvent::Submit {
            params: take_bytes32(&mut r, "params bytes", MAX_PARAMS_BYTES)?,
            refs: take_refs(&mut r)?,
        },
        KIND_CANCEL => ControlEvent::Cancel {
            reason: CancelReason::from_code(r.u8()?)?,
        },
        KIND_CHUNK => {
            let seq = r.u64()?;
            let flags = r.u8()?;
            if flags & !CHUNK_LAST != 0 {
                return Err(WireError::Invalid {
                    field: "chunk flags",
                    reason: "reserved bits must be zero",
                });
            }
            ControlEvent::Chunk {
                seq,
                last: flags & CHUNK_LAST != 0,
                inline: take_bytes32(&mut r, "inline bytes", MAX_INLINE_BYTES)?,
                refs: take_refs(&mut r)?,
            }
        }
        KIND_ACK => ControlEvent::Ack { next_seq: r.u64()? },
        KIND_RESUME if proto_ver.has_epoch() => ControlEvent::Resume {
            prev_epoch: r.u64()?,
            next_seq: r.u64()?,
        },
        kind => {
            return Err(WireError::UnknownCode {
                field: "event kind",
                value: kind.into(),
            })
        }
    };
    r.finish()?;
    Ok(event)
}
