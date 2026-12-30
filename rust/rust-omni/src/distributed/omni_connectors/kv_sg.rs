// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Safe little-endian binary KV scatter-gather manifest wire format.

use std::collections::HashSet;

use super::ConnectorError;

pub const KV_SG_MAGIC: [u8; 4] = *b"KVSG";
pub const KV_SG_VERSION: u8 = 1;
pub const KV_SG_FLAG_SHM: u8 = 0;
pub const KV_SG_FLAG_IPC: u8 = 1;
pub const KV_SG_ALIGN: u64 = 64;
pub const KV_SG_MAX_NDIM: usize = 8;
pub const KV_SG_HEADER_BYTES: usize = 28;
pub const KV_SG_ENTRY_FIXED_BYTES: usize = 24;
pub const KV_SG_KIND_KEY: u8 = 0;
pub const KV_SG_KIND_VALUE: u8 = 1;
pub const KV_SG_KIND_EXTRA: u8 = 2;

pub fn dtype_itemsize(dtype_id: u8) -> Option<u64> {
    match dtype_id {
        1..=3 | 11 | 12 => Some(1),
        4 | 7 | 8 => Some(2),
        5 | 9 => Some(4),
        6 | 10 => Some(8),
        _ => None,
    }
}

pub fn checked_tensor_nbytes(dims: &[u64], dtype_id: u8) -> Result<u64, ConnectorError> {
    if dims.len() > KV_SG_MAX_NDIM {
        return Err(ConnectorError::InvalidDescriptor("kv_sg ndim exceeds maximum"));
    }
    let itemsize = dtype_itemsize(dtype_id)
        .ok_or(ConnectorError::InvalidDescriptor("kv_sg unsupported dtype_id"))?;
    let mut numel = 1u64;
    for &d in dims {
        numel = numel
            .checked_mul(d)
            .ok_or(ConnectorError::InvalidDescriptor("kv_sg element count overflow"))?;
    }
    numel
        .checked_mul(itemsize)
        .ok_or(ConnectorError::InvalidDescriptor("kv_sg byte size overflow"))
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> Result<u64, ConnectorError> {
    let rem = v % align;
    if rem == 0 {
        Ok(v)
    } else {
        v.checked_add(align - rem)
            .ok_or(ConnectorError::InvalidDescriptor("kv_sg offset alignment overflow"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvSgEntry {
    pub offset: u64,
    pub nbytes: u64,
    pub layer_idx: u32,
    pub kind: u8,
    pub dtype_id: u8,
    pub dims: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvSgManifest {
    pub flags: u8,
    pub num_layers: u32,
    pub total_payload_bytes: u64,
    pub entries: Vec<KvSgEntry>,
    pub side_meta: Vec<u8>,
}

impl KvSgManifest {
    pub fn build(
        num_layers: u32,
        flags: u8,
        raw_entries: &[(u32, u8, u8, Vec<u64>)],
        side_meta: Vec<u8>,
    ) -> Result<Self, ConnectorError> {
        if flags > KV_SG_FLAG_IPC {
            return Err(ConnectorError::InvalidArgument("kv_sg invalid flags"));
        }
        let mut cursor = 0u64;
        let mut entries = Vec::with_capacity(raw_entries.len());
        let mut seen: HashSet<(u32, u8)> = HashSet::with_capacity(raw_entries.len());
        for (layer_idx, kind, dtype_id, dims) in raw_entries {
            if *kind > KV_SG_KIND_EXTRA {
                return Err(ConnectorError::InvalidArgument("kv_sg invalid entry kind"));
            }
            if *kind <= KV_SG_KIND_VALUE && *layer_idx >= num_layers {
                return Err(ConnectorError::InvalidArgument("kv_sg layer_idx out of range"));
            }
            if !seen.insert((*layer_idx, *kind)) {
                return Err(ConnectorError::InvalidArgument("kv_sg duplicate (layer_idx, kind)"));
            }
            let nbytes = checked_tensor_nbytes(dims, *dtype_id)
                .map_err(|_| ConnectorError::InvalidArgument("kv_sg invalid tensor shape or dtype"))?;
            let offset = align_up_u64(cursor, KV_SG_ALIGN)
                .map_err(|_| ConnectorError::InvalidArgument("kv_sg payload offset overflow"))?;
            cursor = offset
                .checked_add(nbytes)
                .ok_or(ConnectorError::InvalidArgument("kv_sg total payload overflow"))?;
            entries.push(KvSgEntry {
                offset,
                nbytes,
                layer_idx: *layer_idx,
                kind: *kind,
                dtype_id: *dtype_id,
                dims: dims.clone(),
            });
        }
        Ok(Self {
            flags,
            num_layers,
            total_payload_bytes: cursor,
            entries,
            side_meta,
        })
    }

    pub fn validate(&self, expected_payload_bytes: Option<u64>) -> Result<(), ConnectorError> {
        if self.flags > KV_SG_FLAG_IPC {
            return Err(ConnectorError::InvalidDescriptor("kv_sg invalid flags"));
        }
        if self.entries.len() > u32::MAX as usize || self.side_meta.len() > u32::MAX as usize {
            return Err(ConnectorError::InvalidDescriptor("kv_sg manifest length exceeds u32"));
        }
        if let Some(expected) = expected_payload_bytes {
            if self.total_payload_bytes != expected {
                return Err(ConnectorError::InvalidDescriptor("kv_sg payload length mismatch"));
            }
        }
        let mut cursor = 0u64;
        let mut seen: HashSet<(u32, u8)> = HashSet::with_capacity(self.entries.len());
        for entry in &self.entries {
            if entry.kind > KV_SG_KIND_EXTRA {
                return Err(ConnectorError::InvalidDescriptor("kv_sg invalid entry kind"));
            }
            if entry.kind <= KV_SG_KIND_VALUE && entry.layer_idx >= self.num_layers {
                return Err(ConnectorError::InvalidDescriptor("kv_sg layer_idx out of range"));
            }
            if !seen.insert((entry.layer_idx, entry.kind)) {
                return Err(ConnectorError::InvalidDescriptor("kv_sg duplicate (layer_idx, kind)"));
            }
            let expected_nbytes = checked_tensor_nbytes(&entry.dims, entry.dtype_id)?;
            if entry.nbytes != expected_nbytes {
                return Err(ConnectorError::InvalidDescriptor("kv_sg entry nbytes mismatch"));
            }
            if entry.offset % KV_SG_ALIGN != 0 {
                return Err(ConnectorError::InvalidDescriptor("kv_sg unaligned entry offset"));
            }
            if entry.offset < cursor {
                return Err(ConnectorError::InvalidDescriptor("kv_sg overlapping entry offset"));
            }
            let end = entry
                .offset
                .checked_add(entry.nbytes)
                .ok_or(ConnectorError::InvalidDescriptor("kv_sg entry span overflow"))?;
            if end > self.total_payload_bytes {
                return Err(ConnectorError::InvalidDescriptor("kv_sg entry exceeds total payload"));
            }
            cursor = end;
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, ConnectorError> {
        self.validate(None)?;
        let entries_bytes: usize = self
            .entries
            .iter()
            .try_fold(0usize, |acc, e| {
                acc.checked_add(KV_SG_ENTRY_FIXED_BYTES)
                    .and_then(|v| v.checked_add(e.dims.len() * 8))
            })
            .ok_or(ConnectorError::InvalidArgument("kv_sg encoded size overflow"))?;
        let total = KV_SG_HEADER_BYTES
            .checked_add(entries_bytes)
            .and_then(|v| v.checked_add(self.side_meta.len()))
            .ok_or(ConnectorError::InvalidArgument("kv_sg encoded size overflow"))?;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&KV_SG_MAGIC);
        out.push(KV_SG_VERSION);
        out.push(self.flags);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.num_layers.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.side_meta.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.total_payload_bytes.to_le_bytes());
        for entry in &self.entries {
            out.extend_from_slice(&entry.offset.to_le_bytes());
            out.extend_from_slice(&entry.nbytes.to_le_bytes());
            out.extend_from_slice(&entry.layer_idx.to_le_bytes());
            out.push(entry.kind);
            out.push(entry.dtype_id);
            out.push(entry.dims.len() as u8);
            out.push(0u8);
            for &dim in &entry.dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
        }
        out.extend_from_slice(&self.side_meta);
        Ok(out)
    }

    pub fn decode(bytes: &[u8], expected_payload_bytes: Option<u64>) -> Result<Self, ConnectorError> {
        if bytes.len() < KV_SG_HEADER_BYTES {
            return Err(ConnectorError::InvalidDescriptor("kv_sg truncated header"));
        }
        if bytes[0..4] != KV_SG_MAGIC {
            return Err(ConnectorError::InvalidDescriptor("kv_sg bad magic"));
        }
        if bytes[4] != KV_SG_VERSION {
            return Err(ConnectorError::InvalidDescriptor("kv_sg unsupported version"));
        }
        let flags = bytes[5];
        if flags > KV_SG_FLAG_IPC {
            return Err(ConnectorError::InvalidDescriptor("kv_sg invalid flags"));
        }
        let reserved = u16::from_le_bytes([bytes[6], bytes[7]]);
        if reserved != 0 {
            return Err(ConnectorError::InvalidDescriptor("kv_sg non-zero header reserved"));
        }
        let num_layers = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let entry_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let side_meta_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let total_payload_bytes = u64::from_le_bytes([
            bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
        ]);
        let min_entries = entry_count
            .checked_mul(KV_SG_ENTRY_FIXED_BYTES)
            .and_then(|v| v.checked_add(KV_SG_HEADER_BYTES))
            .and_then(|v| v.checked_add(side_meta_len))
            .ok_or(ConnectorError::InvalidDescriptor("kv_sg header length overflow"))?;
        if bytes.len() < min_entries {
            return Err(ConnectorError::InvalidDescriptor("kv_sg truncated body"));
        }
        let mut pos = KV_SG_HEADER_BYTES;
        let mut entries = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            let end_hdr = pos
                .checked_add(KV_SG_ENTRY_FIXED_BYTES)
                .ok_or(ConnectorError::InvalidDescriptor("kv_sg entry offset overflow"))?;
            if end_hdr > bytes.len() {
                return Err(ConnectorError::InvalidDescriptor("kv_sg truncated entry header"));
            }
            let offset = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
            let nbytes = u64::from_le_bytes(bytes[pos + 8..pos + 16].try_into().unwrap());
            let layer_idx = u32::from_le_bytes(bytes[pos + 16..pos + 20].try_into().unwrap());
            let kind = bytes[pos + 20];
            let dtype_id = bytes[pos + 21];
            let ndim = bytes[pos + 22] as usize;
            let entry_reserved = bytes[pos + 23];
            if entry_reserved != 0 {
                return Err(ConnectorError::InvalidDescriptor("kv_sg non-zero entry reserved"));
            }
            if ndim > KV_SG_MAX_NDIM {
                return Err(ConnectorError::InvalidDescriptor("kv_sg ndim exceeds maximum"));
            }
            pos = end_hdr;
            let dims_bytes = ndim * 8;
            let end_dims = pos
                .checked_add(dims_bytes)
                .ok_or(ConnectorError::InvalidDescriptor("kv_sg dims offset overflow"))?;
            if end_dims > bytes.len() {
                return Err(ConnectorError::InvalidDescriptor("kv_sg truncated entry dims"));
            }
            let mut dims = Vec::with_capacity(ndim);
            for i in 0..ndim {
                let s = pos + i * 8;
                dims.push(u64::from_le_bytes(bytes[s..s + 8].try_into().unwrap()));
            }
            pos = end_dims;
            entries.push(KvSgEntry {
                offset,
                nbytes,
                layer_idx,
                kind,
                dtype_id,
                dims,
            });
        }
        let end_meta = pos
            .checked_add(side_meta_len)
            .ok_or(ConnectorError::InvalidDescriptor("kv_sg side_meta overflow"))?;
        if end_meta != bytes.len() {
            return Err(ConnectorError::InvalidDescriptor("kv_sg length mismatch or trailing bytes"));
        }
        let manifest = Self {
            flags,
            num_layers,
            total_payload_bytes,
            entries,
            side_meta: bytes[pos..end_meta].to_vec(),
        };
        manifest.validate(expected_payload_bytes)?;
        Ok(manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_with_none_layers_extras_and_zero_elem() {
        let raw = vec![
            (0, KV_SG_KIND_KEY, 8, vec![16, 4, 64]),
            (0, KV_SG_KIND_VALUE, 7, vec![16, 4, 64]),
            (2, KV_SG_KIND_KEY, 3, vec![0, 4, 64]),
            (2, KV_SG_KIND_VALUE, 9, vec![]),
            (0, KV_SG_KIND_EXTRA, 11, vec![32]),
            (1, KV_SG_KIND_EXTRA, 12, vec![17]),
        ];
        let side = b"side-meta-blob".to_vec();
        let manifest = KvSgManifest::build(4, KV_SG_FLAG_IPC, &raw, side.clone()).unwrap();
        assert_eq!(manifest.entries[0].offset, 0);
        assert_eq!(manifest.entries[0].nbytes, 8192);
        assert_eq!(manifest.entries[1].offset, 8192);
        assert_eq!(manifest.entries[1].nbytes, 8192);
        assert_eq!(manifest.entries[2].offset, 16384);
        assert_eq!(manifest.entries[2].nbytes, 0);
        assert_eq!(manifest.entries[3].offset, 16384);
        assert_eq!(manifest.entries[3].nbytes, 4);
        assert_eq!(manifest.entries[4].offset, 16448);
        assert_eq!(manifest.entries[4].nbytes, 32);
        assert_eq!(manifest.entries[5].offset, 16512);
        assert_eq!(manifest.entries[5].nbytes, 17);
        assert_eq!(manifest.total_payload_bytes, 16529);

        let encoded = manifest.encode().unwrap();
        let decoded = KvSgManifest::decode(&encoded, Some(manifest.total_payload_bytes)).unwrap();
        assert_eq!(decoded, manifest);
        assert_eq!(decoded.side_meta, side);
        assert!(KvSgManifest::decode(&encoded, Some(manifest.total_payload_bytes + 1)).is_err());

        let empty_m = KvSgManifest::build(0, KV_SG_FLAG_SHM, &[], vec![]).unwrap();
        assert_eq!(empty_m.total_payload_bytes, 0);
        let empty_enc = empty_m.encode().unwrap();
        assert_eq!(KvSgManifest::decode(&empty_enc, Some(0)).unwrap(), empty_m);
    }

    #[test]
    fn reject_malformed_overflow_unaligned_overlap_and_duplicates() {
        let base = KvSgManifest::build(
            2,
            KV_SG_FLAG_SHM,
            &[(0, KV_SG_KIND_KEY, 9, vec![4, 4]), (0, KV_SG_KIND_VALUE, 9, vec![4, 4])],
            b"ok".to_vec(),
        )
        .unwrap();
        let enc = base.encode().unwrap();

        let mut bad_magic = enc.clone();
        bad_magic[0] = b'X';
        assert!(KvSgManifest::decode(&bad_magic, None).is_err());

        let mut bad_ver = enc.clone();
        bad_ver[4] = 2;
        assert!(KvSgManifest::decode(&bad_ver, None).is_err());

        let mut bad_flags = enc.clone();
        bad_flags[5] = 2;
        assert!(KvSgManifest::decode(&bad_flags, None).is_err());

        let mut bad_res = enc.clone();
        bad_res[6] = 1;
        assert!(KvSgManifest::decode(&bad_res, None).is_err());

        let mut bad_entry_res = enc.clone();
        bad_entry_res[KV_SG_HEADER_BYTES + 23] = 1;
        assert!(KvSgManifest::decode(&bad_entry_res, None).is_err());

        let mut bad_kind = enc.clone();
        bad_kind[KV_SG_HEADER_BYTES + 20] = 3;
        assert!(KvSgManifest::decode(&bad_kind, None).is_err());

        let mut bad_dtype = enc.clone();
        bad_dtype[KV_SG_HEADER_BYTES + 21] = 99;
        assert!(KvSgManifest::decode(&bad_dtype, None).is_err());

        let mut bad_ndim = enc.clone();
        bad_ndim[KV_SG_HEADER_BYTES + 22] = 9;
        assert!(KvSgManifest::decode(&bad_ndim, None).is_err());

        let mut unaligned = enc.clone();
        unaligned[KV_SG_HEADER_BYTES..KV_SG_HEADER_BYTES + 8].copy_from_slice(&8u64.to_le_bytes());
        assert!(KvSgManifest::decode(&unaligned, None).is_err());

        let second_entry = KV_SG_HEADER_BYTES + KV_SG_ENTRY_FIXED_BYTES + 16;
        let mut overlap = enc.clone();
        overlap[second_entry..second_entry + 8].copy_from_slice(&0u64.to_le_bytes());
        assert!(KvSgManifest::decode(&overlap, None).is_err());

        let mut dup = enc.clone();
        dup[second_entry + 20] = KV_SG_KIND_KEY;
        assert!(KvSgManifest::decode(&dup, None).is_err());

        let mut oob_layer = enc.clone();
        oob_layer[KV_SG_HEADER_BYTES + 16..KV_SG_HEADER_BYTES + 20]
            .copy_from_slice(&2u32.to_le_bytes());
        assert!(KvSgManifest::decode(&oob_layer, None).is_err());

        let mut trunc = enc.clone();
        trunc.pop();
        assert!(KvSgManifest::decode(&trunc, None).is_err());

        let mut trailing = enc.clone();
        trailing.push(0);
        assert!(KvSgManifest::decode(&trailing, None).is_err());

        assert!(KvSgManifest::decode(&enc[..10], None).is_err());

        assert!(KvSgManifest::build(
            1,
            KV_SG_FLAG_SHM,
            &[(0, KV_SG_KIND_KEY, 9, vec![u64::MAX, 2])],
            vec![],
        )
        .is_err());

        assert!(KvSgManifest::build(
            1,
            KV_SG_FLAG_SHM,
            &[(0, KV_SG_KIND_KEY, 9, vec![1; 9])],
            vec![],
        )
        .is_err());

        assert!(KvSgManifest::build(
            2,
            KV_SG_FLAG_SHM,
            &[(0, KV_SG_KIND_KEY, 9, vec![4]), (0, KV_SG_KIND_KEY, 9, vec![4])],
            vec![],
        )
        .is_err());

        assert!(KvSgManifest::build(
            2,
            KV_SG_FLAG_SHM,
            &[(0, KV_SG_KIND_EXTRA, 9, vec![4]), (0, KV_SG_KIND_EXTRA, 9, vec![4])],
            vec![],
        )
        .is_err());

        let mut dup_extra = KvSgManifest::build(
            1,
            KV_SG_FLAG_SHM,
            &[(0, KV_SG_KIND_EXTRA, 9, vec![4]), (1, KV_SG_KIND_EXTRA, 9, vec![4])],
            vec![],
        )
        .unwrap()
        .encode()
        .unwrap();
        let second_extra = KV_SG_HEADER_BYTES + KV_SG_ENTRY_FIXED_BYTES + 8;
        dup_extra[second_extra + 16..second_extra + 20].copy_from_slice(&0u32.to_le_bytes());
        assert!(KvSgManifest::decode(&dup_extra, None).is_err());

        let mut huge_count = enc.clone();
        huge_count[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(KvSgManifest::decode(&huge_count, None).is_err());
    }
}
