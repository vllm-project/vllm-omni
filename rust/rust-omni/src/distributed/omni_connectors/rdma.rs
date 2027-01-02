// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::{ConnectorError, TransferDescriptor, TransferKind, DESCRIPTOR_BYTES, MAX_GENERATION};

pub const RDMA_EXT_VERSION: u8 = 1;
pub const RDMA_EXT_HEADER_BYTES: usize = 24;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdmaExtension {
    pub version: u8,
    pub flags: u8,
    pub reserved: u16,
    pub remote_addr: u64,
    pub remote_len: u64,
    pub endpoint: Vec<u8>,
    pub rkey: Vec<u8>,
}

pub fn encode_rdma_frame(desc: &TransferDescriptor, ext: &RdmaExtension) -> Result<Vec<u8>, ConnectorError> {
    if desc.kind != TransferKind::Rdma { return Err(ConnectorError::InvalidDescriptor("descriptor kind must be Rdma")); }
    if desc.generation == 0 || desc.generation > MAX_GENERATION { return Err(ConnectorError::InvalidDescriptor("generation out of range")); }
    if ext.version != RDMA_EXT_VERSION || ext.reserved != 0 { return Err(ConnectorError::InvalidDescriptor("invalid rdma extension header")); }
    let ep_len = u16::try_from(ext.endpoint.len()).map_err(|_| ConnectorError::InvalidArgument("endpoint too long"))?;
    let rk_len = u16::try_from(ext.rkey.len()).map_err(|_| ConnectorError::InvalidArgument("rkey too long"))?;
    let ext_len = RDMA_EXT_HEADER_BYTES.checked_add(ext.endpoint.len()).and_then(|n| n.checked_add(ext.rkey.len()))
        .ok_or(ConnectorError::InvalidArgument("rdma extension length overflow"))?;
    let ext_bytes = u32::try_from(ext_len).map_err(|_| ConnectorError::InvalidArgument("rdma extension too long"))?;
    let total_len = DESCRIPTOR_BYTES.checked_add(ext_len).ok_or(ConnectorError::InvalidArgument("rdma frame length overflow"))?;

    let mut hdr = *desc;
    hdr.extension_bytes = ext_bytes;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&hdr.encode());
    out.extend_from_slice(&[ext.version, ext.flags]);
    out.extend_from_slice(&ep_len.to_le_bytes());
    out.extend_from_slice(&rk_len.to_le_bytes());
    out.extend_from_slice(&ext.reserved.to_le_bytes());
    out.extend_from_slice(&ext.remote_addr.to_le_bytes());
    out.extend_from_slice(&ext.remote_len.to_le_bytes());
    out.extend_from_slice(&ext.endpoint);
    out.extend_from_slice(&ext.rkey);
    Ok(out)
}

pub fn decode_rdma_frame(bytes: &[u8]) -> Result<(TransferDescriptor, RdmaExtension), ConnectorError> {
    let desc = TransferDescriptor::decode(bytes)?;
    if desc.kind != TransferKind::Rdma { return Err(ConnectorError::InvalidDescriptor("descriptor kind must be Rdma")); }
    let expected = DESCRIPTOR_BYTES.checked_add(desc.extension_bytes as usize).ok_or(ConnectorError::InvalidDescriptor("extension length overflow"))?;
    if bytes.len() != expected { return Err(ConnectorError::InvalidDescriptor("rdma frame length mismatch")); }
    let ext = &bytes[DESCRIPTOR_BYTES..];
    if ext.len() < RDMA_EXT_HEADER_BYTES { return Err(ConnectorError::InvalidDescriptor("rdma extension truncated")); }
    let (version, flags) = (ext[0], ext[1]);
    let ep_len = u16::from_le_bytes([ext[2], ext[3]]) as usize;
    let rk_len = u16::from_le_bytes([ext[4], ext[5]]) as usize;
    let reserved = u16::from_le_bytes([ext[6], ext[7]]);
    if version != RDMA_EXT_VERSION || reserved != 0 { return Err(ConnectorError::InvalidDescriptor("invalid rdma extension header")); }
    let remote_addr = u64::from_le_bytes(ext[8..16].try_into().unwrap());
    let remote_len = u64::from_le_bytes(ext[16..24].try_into().unwrap());
    let ep_end = RDMA_EXT_HEADER_BYTES.checked_add(ep_len).ok_or(ConnectorError::InvalidDescriptor("endpoint length overflow"))?;
    let total_ext = ep_end.checked_add(rk_len).ok_or(ConnectorError::InvalidDescriptor("rkey length overflow"))?;
    if total_ext != ext.len() { return Err(ConnectorError::InvalidDescriptor("rdma extension payload length mismatch")); }
    Ok((desc, RdmaExtension {
        version, flags, reserved, remote_addr, remote_len,
        endpoint: ext[RDMA_EXT_HEADER_BYTES..ep_end].to_vec(),
        rkey: ext[ep_end..total_ext].to_vec(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::omni_connectors::WILDCARD_READER;

    #[test]
    fn roundtrip_and_malformed_rejection() {
        let desc = TransferDescriptor {
            kind: TransferKind::Rdma, flags: 5, pool_id: [0x5A; 16], generation: 7, slot: 3,
            reader: WILDCARD_READER, codec: 1, payload_offset: 8192, payload_bytes: 4096, metadata_bytes: 0, extension_bytes: 0,
        };
        let ext = RdmaExtension {
            version: RDMA_EXT_VERSION, flags: 2, reserved: 0, remote_addr: 0, remote_len: 4096,
            endpoint: b"127.0.0.1:50051".to_vec(), rkey: b"rk0".to_vec(),
        };
        let frame = encode_rdma_frame(&desc, &ext).unwrap();
        let (d2, e2) = decode_rdma_frame(&frame).unwrap();
        let mut expected_desc = desc;
        expected_desc.extension_bytes = (RDMA_EXT_HEADER_BYTES + 18) as u32;
        assert_eq!((d2, e2.clone(), e2.remote_addr), (expected_desc, ext.clone(), 0));

        for cut in [63, DESCRIPTOR_BYTES + 8, frame.len() - 1] { assert!(decode_rdma_frame(&frame[..cut]).is_err()); }
        let mut trailing = frame.clone();
        trailing.push(0xFF);
        assert!(decode_rdma_frame(&trailing).is_err());
        for (idx, val) in [(DESCRIPTOR_BYTES, 2u8), (DESCRIPTOR_BYTES + 6, 1u8), (5, TransferKind::Shm as u8)] {
            let mut bad = frame.clone();
            bad[idx] = val;
            assert!(decode_rdma_frame(&bad).is_err());
        }
        let mut overflow = frame.clone();
        overflow[DESCRIPTOR_BYTES + 2..DESCRIPTOR_BYTES + 6].copy_from_slice(&[0xFF; 4]);
        assert!(decode_rdma_frame(&overflow).is_err());
        let mut bad_ext_hdr = frame;
        bad_ext_hdr[60..64].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_rdma_frame(&bad_ext_hdr).is_err());

        let mut shm_desc = desc;
        shm_desc.kind = TransferKind::Shm;
        assert!(encode_rdma_frame(&shm_desc, &ext).is_err());
        let mut bad_ext = ext;
        bad_ext.reserved = 1;
        assert!(encode_rdma_frame(&desc, &bad_ext).is_err());
    }
}
