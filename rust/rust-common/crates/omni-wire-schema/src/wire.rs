// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Experimental binary control envelope and shared-memory descriptors.
//!
//! The layouts follow the RFC #12344 public layout. Encodings that the RFC
//! leaves open are fixed in `rust/docs/wire.md`. This format is experimental,
//! is not used by the production transport and is not upstream compatible.

mod auth;
mod envelope;
mod handle;
mod slot;

pub use auth::{SessionKey, HMAC_TAG_LEN, SESSION_KEY_LEN};
pub use envelope::{
    CancelReason, ControlEvent, ProtoVersion, TensorRef, WireEnvelope, ENVELOPE_HEADER_LEN,
    MAX_INLINE_BYTES, MAX_PARAMS_BYTES, MAX_PAYLOAD_BYTES, MAX_REFS, MAX_REQ_ID_BYTES, WIRE_MAGIC,
};
pub use handle::{
    pack_shape, pack_shm_name, DType, OnDemandShmHandle, PoolBounds, ShmTensorHandle, MAX_NDIM,
    ON_DEMAND_HANDLE_LEN, SHM_HANDLE_LEN, SHM_NAME_LEN,
};
pub use slot::{PixelLayout, SlotHeaderSnapshot, SlotState, SLOT_HEADER_LEN};

/// Rejection reasons for wire frames, handles and slot headers.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WireError {
    #[error("{what} must be {expected} bytes, got {actual}")]
    Length {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("truncated {what}: {needed} more bytes required")]
    Truncated { what: &'static str, needed: usize },
    #[error("{what} has {count} trailing bytes")]
    Trailing { what: &'static str, count: usize },
    #[error("bad magic {0:#010x}")]
    BadMagic(u32),
    #[error("unsupported protocol version {0}")]
    UnsupportedVersion(u16),
    #[error("protocol version {version} requires {expected} fields, got {actual}")]
    FieldCount {
        version: u16,
        expected: u16,
        actual: u16,
    },
    #[error("schema hash {actual:#018x} does not match version {version} ({expected:#018x})")]
    SchemaHash {
        version: u16,
        expected: u64,
        actual: u64,
    },
    #[error("unknown {field} code {value}")]
    UnknownCode { field: &'static str, value: u64 },
    #[error("invalid {field}: {reason}")]
    Invalid {
        field: &'static str,
        reason: &'static str,
    },
    #[error("{field} {value} exceeds limit {limit}")]
    Limit {
        field: &'static str,
        value: u64,
        limit: u64,
    },
    #[error("arithmetic overflow computing {0}")]
    Overflow(&'static str),
    #[error("{field} is {actual}, expected {expected}")]
    Mismatch {
        field: &'static str,
        expected: u64,
        actual: u64,
    },
    #[error("authentication tag mismatch")]
    Authentication,
}

pub(crate) struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    what: &'static str,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(buf: &'a [u8], what: &'static str) -> Self {
        Self { buf, pos: 0, what }
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], WireError> {
        let remaining = self.buf.len() - self.pos;
        if n > remaining {
            return Err(WireError::Truncated {
                what: self.what,
                needed: n - remaining,
            });
        }
        let out = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    pub(crate) fn array<const N: usize>(&mut self) -> Result<[u8; N], WireError> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    pub(crate) fn u8(&mut self) -> Result<u8, WireError> {
        Ok(self.array::<1>()?[0])
    }

    pub(crate) fn u16(&mut self) -> Result<u16, WireError> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    pub(crate) fn u32(&mut self) -> Result<u32, WireError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub(crate) fn u64(&mut self) -> Result<u64, WireError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    pub(crate) fn finish(self) -> Result<(), WireError> {
        match self.buf.len() - self.pos {
            0 => Ok(()),
            count => Err(WireError::Trailing {
                what: self.what,
                count,
            }),
        }
    }
}

pub(crate) fn exact_len(what: &'static str, data: &[u8], expected: usize) -> Result<(), WireError> {
    if data.len() == expected {
        Ok(())
    } else {
        Err(WireError::Length {
            what,
            expected,
            actual: data.len(),
        })
    }
}
