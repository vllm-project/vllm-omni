// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

pub mod kv_sg;
pub mod lease;
pub mod rdma;
pub mod remote_slab;
pub mod shm;

use std::fmt;

pub const DESCRIPTOR_BYTES: usize = 64;
pub const DESCRIPTOR_MAGIC: [u8; 4] = *b"OMTR";
pub const DESCRIPTOR_VERSION: u8 = 1;
pub const MAX_READERS: usize = 8;
pub const WILDCARD_READER: u16 = 0xFFFF;
pub const MAX_GENERATION: u64 = (1u64 << 48) - 1;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferKind {
    Shm = 1,
    Ipc = 2,
    Rdma = 3,
}

impl TransferKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Shm),
            2 => Some(Self::Ipc),
            3 => Some(Self::Rdma),
            _ => None,
        }
    }
}

/// Fixed 64-byte little-endian descriptor shared across L1/L2/L3 backends.
/// Layout: magic[4], version u8, kind u8, flags u16, pool_id[16], generation u64,
/// slot u32, reader u16, codec u16, payload_offset u64, payload_bytes u64,
/// metadata_bytes u32, extension_bytes u32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferDescriptor {
    pub kind: TransferKind,
    pub flags: u16,
    pub pool_id: [u8; 16],
    pub generation: u64,
    pub slot: u32,
    pub reader: u16,
    pub codec: u16,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub metadata_bytes: u32,
    pub extension_bytes: u32,
}

impl TransferDescriptor {
    pub fn encode(&self) -> [u8; DESCRIPTOR_BYTES] {
        let mut b = [0u8; DESCRIPTOR_BYTES];
        b[0..4].copy_from_slice(&DESCRIPTOR_MAGIC);
        b[4] = DESCRIPTOR_VERSION;
        b[5] = self.kind as u8;
        b[6..8].copy_from_slice(&self.flags.to_le_bytes());
        b[8..24].copy_from_slice(&self.pool_id);
        b[24..32].copy_from_slice(&self.generation.to_le_bytes());
        b[32..36].copy_from_slice(&self.slot.to_le_bytes());
        b[36..38].copy_from_slice(&self.reader.to_le_bytes());
        b[38..40].copy_from_slice(&self.codec.to_le_bytes());
        b[40..48].copy_from_slice(&self.payload_offset.to_le_bytes());
        b[48..56].copy_from_slice(&self.payload_bytes.to_le_bytes());
        b[56..60].copy_from_slice(&self.metadata_bytes.to_le_bytes());
        b[60..64].copy_from_slice(&self.extension_bytes.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> Result<Self, ConnectorError> {
        if b.len() < DESCRIPTOR_BYTES || b[0..4] != DESCRIPTOR_MAGIC || b[4] != DESCRIPTOR_VERSION {
            return Err(ConnectorError::InvalidDescriptor("bad header or length"));
        }
        let kind = TransferKind::from_u8(b[5])
            .ok_or(ConnectorError::InvalidDescriptor("unknown kind"))?;
        let generation = u64::from_le_bytes(b[24..32].try_into().unwrap());
        if generation == 0 || generation > MAX_GENERATION {
            return Err(ConnectorError::InvalidDescriptor("generation out of range"));
        }
        let extension_bytes = u32::from_le_bytes(b[60..64].try_into().unwrap());
        if b.len() != DESCRIPTOR_BYTES + extension_bytes as usize {
            return Err(ConnectorError::InvalidDescriptor("length mismatch"));
        }
        let mut pool_id = [0u8; 16];
        pool_id.copy_from_slice(&b[8..24]);
        Ok(Self {
            kind,
            flags: u16::from_le_bytes(b[6..8].try_into().unwrap()),
            pool_id,
            generation,
            slot: u32::from_le_bytes(b[32..36].try_into().unwrap()),
            reader: u16::from_le_bytes(b[36..38].try_into().unwrap()),
            codec: u16::from_le_bytes(b[38..40].try_into().unwrap()),
            payload_offset: u64::from_le_bytes(b[40..48].try_into().unwrap()),
            payload_bytes: u64::from_le_bytes(b[48..56].try_into().unwrap()),
            metadata_bytes: u32::from_le_bytes(b[56..60].try_into().unwrap()),
            extension_bytes,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectorError {
    PoolFull,
    PayloadTooLarge { size: usize, capacity: usize },
    MetadataTooLarge { size: usize, capacity: usize },
    InvalidDescriptor(&'static str),
    InvalidArgument(&'static str),
    PoolClosed,
    GenerationExhausted,
    IpcPoisoned,
    Io(i32),
}

impl fmt::Display for ConnectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PoolFull => write!(f, "SHM pool has no free slots"),
            Self::PayloadTooLarge { size, capacity } => {
                write!(f, "payload {size}B exceeds slot capacity {capacity}B")
            }
            Self::MetadataTooLarge { size, capacity } => {
                write!(f, "key+meta {size}B exceeds slot metadata capacity {capacity}B")
            }
            Self::InvalidDescriptor(m) => write!(f, "invalid transfer descriptor: {m}"),
            Self::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
            Self::PoolClosed => write!(f, "SHM pool is closed"),
            Self::GenerationExhausted => write!(f, "SHM pool generation counter exhausted"),
            Self::IpcPoisoned => write!(f, "SHM pool IPC epoch is poisoned"),
            Self::Io(e) => write!(f, "OS I/O error errno={e}"),
        }
    }
}

impl std::error::Error for ConnectorError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_roundtrip_and_validation() {
        let desc = TransferDescriptor {
            kind: TransferKind::Shm,
            flags: 3,
            pool_id: [0xAB; 16],
            generation: 42,
            slot: 7,
            reader: 2,
            codec: 2,
            payload_offset: 4096,
            payload_bytes: 1 << 20,
            metadata_bytes: 128,
            extension_bytes: 0,
        };
        let enc = desc.encode();
        assert_eq!(TransferDescriptor::decode(&enc).unwrap(), desc);
        let mut bad = enc;
        bad[0] = b'X';
        assert!(TransferDescriptor::decode(&bad).is_err());
        let mut bad_gen = enc;
        bad_gen[24..32].copy_from_slice(&0u64.to_le_bytes());
        assert!(TransferDescriptor::decode(&bad_gen).is_err());
    }
}
