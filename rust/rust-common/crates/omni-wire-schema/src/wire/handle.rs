// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::auth::{SessionKey, HMAC_TAG_LEN};
use super::{exact_len, Reader, WireError};

/// Encoded size of [`ShmTensorHandle`].
pub const SHM_HANDLE_LEN: usize = 96;
/// Encoded size of [`OnDemandShmHandle`].
pub const ON_DEMAND_HANDLE_LEN: usize = 112;
/// Fixed width of the NUL-padded POSIX shared-memory name.
pub const SHM_NAME_LEN: usize = 30;
/// Maximum tensor rank carried by a handle.
pub const MAX_NDIM: usize = 6;

const SHM_HANDLE_LABEL: &[u8] = b"omni-wire/shm-handle/1";
const ON_DEMAND_LABEL: &[u8] = b"omni-wire/on-demand-handle/1";

macro_rules! dtypes {
    ($($variant:ident = $code:literal, $name:literal, $size:literal;)+) => {
        /// Element type code. Codes are experimental and start at 1 so zeroed memory is rejected.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum DType {
            $($variant = $code,)+
        }

        impl DType {
            /// Every supported element type in code order.
            pub const ALL: &'static [DType] = &[$(DType::$variant,)+];

            pub fn from_code(code: u8) -> Result<Self, WireError> {
                match code {
                    $($code => Ok(DType::$variant),)+
                    _ => Err(WireError::UnknownCode { field: "dtype", value: code.into() }),
                }
            }

            /// Looks up a PyTorch dtype name without the `torch.` prefix.
            pub fn from_name(name: &str) -> Option<Self> {
                match name {
                    $($name => Some(DType::$variant),)+
                    _ => None,
                }
            }

            pub fn name(self) -> &'static str {
                match self {
                    $(DType::$variant => $name,)+
                }
            }

            pub fn itemsize(self) -> u64 {
                match self {
                    $(DType::$variant => $size,)+
                }
            }

            pub fn code(self) -> u8 {
                self as u8
            }
        }
    };
}

dtypes! {
    Bool = 1, "bool", 1;
    UInt8 = 2, "uint8", 1;
    Int8 = 3, "int8", 1;
    Int16 = 4, "int16", 2;
    Int32 = 5, "int32", 4;
    Int64 = 6, "int64", 8;
    Float16 = 7, "float16", 2;
    BFloat16 = 8, "bfloat16", 2;
    Float32 = 9, "float32", 4;
    Float64 = 10, "float64", 8;
    Complex64 = 11, "complex64", 8;
    Complex128 = 12, "complex128", 16;
    Float8E4M3Fn = 13, "float8_e4m3fn", 1;
    Float8E5M2 = 14, "float8_e5m2", 1;
    UInt16 = 15, "uint16", 2;
    UInt32 = 16, "uint32", 4;
    UInt64 = 17, "uint64", 8;
}

/// Pool facts agreed at handshake, used to bound a [`ShmTensorHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolBounds {
    pub pool_id: u16,
    pub generation: u16,
    pub pool_size: u64,
    pub slot_count: u16,
}

/// Packs `dims` into the fixed shape array, zero-filling unused dimensions.
pub fn pack_shape(dims: &[u64]) -> Result<([u64; MAX_NDIM], u8), WireError> {
    if dims.len() > MAX_NDIM {
        return Err(WireError::Limit {
            field: "ndim",
            value: dims.len() as u64,
            limit: MAX_NDIM as u64,
        });
    }
    let mut shape = [0u64; MAX_NDIM];
    shape[..dims.len()].copy_from_slice(dims);
    Ok((shape, dims.len() as u8))
}

fn check_tensor(
    shape: &[u64; MAX_NDIM],
    ndim: u8,
    dtype: DType,
    nbytes: u64,
    monotonic_id: u64,
) -> Result<(), WireError> {
    let rank = usize::from(ndim);
    if rank > MAX_NDIM {
        return Err(WireError::Limit {
            field: "ndim",
            value: ndim.into(),
            limit: MAX_NDIM as u64,
        });
    }
    if shape[rank..].iter().any(|&d| d != 0) {
        return Err(WireError::Invalid {
            field: "shape",
            reason: "dimensions beyond ndim must be zero",
        });
    }
    if monotonic_id == 0 {
        return Err(WireError::Invalid {
            field: "monotonic_id",
            reason: "zero is reserved for never-published slots",
        });
    }
    let expected = shape[..rank]
        .iter()
        .try_fold(dtype.itemsize(), |acc, &d| acc.checked_mul(d))
        .ok_or(WireError::Overflow("tensor byte length"))?;
    if expected != nbytes {
        return Err(WireError::Mismatch {
            field: "nbytes",
            expected,
            actual: nbytes,
        });
    }
    Ok(())
}

fn read_shape(r: &mut Reader<'_>) -> Result<[u64; MAX_NDIM], WireError> {
    let mut shape = [0u64; MAX_NDIM];
    for d in &mut shape {
        *d = r.u64()?;
    }
    Ok(shape)
}

fn write_shape(out: &mut [u8], shape: &[u64; MAX_NDIM]) {
    for (i, d) in shape.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&d.to_le_bytes());
    }
}

/// The 96-byte fixed handle for a tensor in a writer-partitioned pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShmTensorHandle {
    pub offset: u64,
    pub nbytes: u64,
    pub monotonic_id: u64,
    pub shape: [u64; MAX_NDIM],
    pub hmac_tag: [u8; HMAC_TAG_LEN],
    pub pool_id: u16,
    pub generation: u16,
    pub slot_id: u16,
    pub dtype: DType,
    pub ndim: u8,
}

impl ShmTensorHandle {
    /// Returns the used dimensions.
    pub fn dims(&self) -> &[u64] {
        &self.shape[..usize::from(self.ndim).min(MAX_NDIM)]
    }

    /// Checks rank, zero padding, monotonic ID and `nbytes == numel * itemsize`.
    pub fn validate_structure(&self) -> Result<(), WireError> {
        check_tensor(
            &self.shape,
            self.ndim,
            self.dtype,
            self.nbytes,
            self.monotonic_id,
        )
    }

    /// Checks pool identity, generation, slot index and `offset + nbytes <= pool_size`.
    pub fn check_bounds(&self, bounds: &PoolBounds) -> Result<(), WireError> {
        if self.pool_id != bounds.pool_id {
            return Err(WireError::Mismatch {
                field: "pool_id",
                expected: bounds.pool_id.into(),
                actual: self.pool_id.into(),
            });
        }
        if self.generation != bounds.generation {
            return Err(WireError::Mismatch {
                field: "generation",
                expected: bounds.generation.into(),
                actual: self.generation.into(),
            });
        }
        if self.slot_id >= bounds.slot_count {
            return Err(WireError::Limit {
                field: "slot_id",
                value: self.slot_id.into(),
                limit: u64::from(bounds.slot_count).saturating_sub(1),
            });
        }
        let end = self
            .offset
            .checked_add(self.nbytes)
            .ok_or(WireError::Overflow("offset + nbytes"))?;
        if end > bounds.pool_size {
            return Err(WireError::Limit {
                field: "offset + nbytes",
                value: end,
                limit: bounds.pool_size,
            });
        }
        Ok(())
    }

    /// Validates the handle against `bounds` and sets its tag.
    pub fn sign(&mut self, key: &SessionKey, bounds: &PoolBounds) -> Result<(), WireError> {
        self.validate_structure()?;
        self.check_bounds(bounds)?;
        let bytes = self.encode();
        self.hmac_tag = key.tag(SHM_HANDLE_LABEL, &[&bytes[..72], &bytes[88..]]);
        Ok(())
    }

    /// Verifies structure, then the tag in constant time, then pool bounds.
    pub fn verify(&self, key: &SessionKey, bounds: &PoolBounds) -> Result<(), WireError> {
        self.validate_structure()?;
        let bytes = self.encode();
        key.verify(
            SHM_HANDLE_LABEL,
            &[&bytes[..72], &bytes[88..]],
            &self.hmac_tag,
        )?;
        self.check_bounds(bounds)
    }

    pub fn encode(&self) -> [u8; SHM_HANDLE_LEN] {
        let mut out = [0u8; SHM_HANDLE_LEN];
        out[0..8].copy_from_slice(&self.offset.to_le_bytes());
        out[8..16].copy_from_slice(&self.nbytes.to_le_bytes());
        out[16..24].copy_from_slice(&self.monotonic_id.to_le_bytes());
        write_shape(&mut out[24..72], &self.shape);
        out[72..88].copy_from_slice(&self.hmac_tag);
        out[88..90].copy_from_slice(&self.pool_id.to_le_bytes());
        out[90..92].copy_from_slice(&self.generation.to_le_bytes());
        out[92..94].copy_from_slice(&self.slot_id.to_le_bytes());
        out[94] = self.dtype.code();
        out[95] = self.ndim;
        out
    }

    /// Decodes and structurally validates a handle. The tag is not checked.
    pub fn decode(data: &[u8]) -> Result<Self, WireError> {
        exact_len("shm tensor handle", data, SHM_HANDLE_LEN)?;
        let mut r = Reader::new(data, "shm tensor handle");
        let offset = r.u64()?;
        let nbytes = r.u64()?;
        let monotonic_id = r.u64()?;
        let shape = read_shape(&mut r)?;
        let hmac_tag = r.array()?;
        let pool_id = r.u16()?;
        let generation = r.u16()?;
        let slot_id = r.u16()?;
        let dtype = DType::from_code(r.u8()?)?;
        let ndim = r.u8()?;
        r.finish()?;
        let handle = Self {
            offset,
            nbytes,
            monotonic_id,
            shape,
            hmac_tag,
            pool_id,
            generation,
            slot_id,
            dtype,
            ndim,
        };
        handle.validate_structure()?;
        Ok(handle)
    }
}

/// Packs a POSIX shared-memory name into the NUL-padded 30-byte field.
///
/// The name is `/` followed by 1 to 29 bytes of `[A-Za-z0-9._-]`. Callers
/// supply the name without padding, so any NUL byte is rejected.
pub fn pack_shm_name(name: &str) -> Result<[u8; SHM_NAME_LEN], WireError> {
    let mut out = [0u8; SHM_NAME_LEN];
    if name.len() > SHM_NAME_LEN {
        return Err(WireError::Limit {
            field: "shm_name length",
            value: name.len() as u64,
            limit: SHM_NAME_LEN as u64,
        });
    }
    if name.as_bytes().contains(&0) {
        return Err(WireError::Invalid {
            field: "shm_name",
            reason: "must not contain NUL",
        });
    }
    out[..name.len()].copy_from_slice(name.as_bytes());
    check_shm_name(&out)?;
    Ok(out)
}

fn check_shm_name(raw: &[u8; SHM_NAME_LEN]) -> Result<&str, WireError> {
    let len = raw.iter().position(|&b| b == 0).unwrap_or(SHM_NAME_LEN);
    if raw[len..].iter().any(|&b| b != 0) {
        return Err(WireError::Invalid {
            field: "shm_name",
            reason: "bytes after the terminator must be zero",
        });
    }
    let name = &raw[..len];
    if name.len() < 2 || name[0] != b'/' {
        return Err(WireError::Invalid {
            field: "shm_name",
            reason: "must be '/' followed by at least one character",
        });
    }
    if !name[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(WireError::Invalid {
            field: "shm_name",
            reason: "only [A-Za-z0-9._-] may follow the leading '/'",
        });
    }
    Ok(std::str::from_utf8(name).expect("validated ASCII"))
}

/// The 112-byte descriptor for a tensor placed in its own overflow segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnDemandShmHandle {
    pub shm_name: [u8; SHM_NAME_LEN],
    pub nbytes: u64,
    pub monotonic_id: u64,
    pub shape: [u64; MAX_NDIM],
    pub dtype: DType,
    pub ndim: u8,
    pub hmac_tag: [u8; HMAC_TAG_LEN],
}

impl OnDemandShmHandle {
    /// Returns the segment name without NUL padding.
    pub fn name(&self) -> Result<&str, WireError> {
        check_shm_name(&self.shm_name)
    }

    pub fn dims(&self) -> &[u64] {
        &self.shape[..usize::from(self.ndim).min(MAX_NDIM)]
    }

    /// Checks the name, rank, zero padding, monotonic ID and a non-empty exact byte length.
    pub fn validate_structure(&self) -> Result<(), WireError> {
        check_shm_name(&self.shm_name)?;
        check_tensor(
            &self.shape,
            self.ndim,
            self.dtype,
            self.nbytes,
            self.monotonic_id,
        )?;
        if self.nbytes == 0 {
            return Err(WireError::Invalid {
                field: "nbytes",
                reason: "an overflow segment cannot be empty",
            });
        }
        Ok(())
    }

    fn check_limit(&self, max_nbytes: u64) -> Result<(), WireError> {
        if self.nbytes > max_nbytes {
            return Err(WireError::Limit {
                field: "nbytes",
                value: self.nbytes,
                limit: max_nbytes,
            });
        }
        Ok(())
    }

    /// Validates the descriptor against `max_nbytes` and sets its tag.
    pub fn sign(&mut self, key: &SessionKey, max_nbytes: u64) -> Result<(), WireError> {
        self.validate_structure()?;
        self.check_limit(max_nbytes)?;
        let bytes = self.encode();
        self.hmac_tag = key.tag(ON_DEMAND_LABEL, &[&bytes[..96]]);
        Ok(())
    }

    /// Verifies structure, then the tag in constant time, then the size limit.
    pub fn verify(&self, key: &SessionKey, max_nbytes: u64) -> Result<(), WireError> {
        self.validate_structure()?;
        let bytes = self.encode();
        key.verify(ON_DEMAND_LABEL, &[&bytes[..96]], &self.hmac_tag)?;
        self.check_limit(max_nbytes)
    }

    pub fn encode(&self) -> [u8; ON_DEMAND_HANDLE_LEN] {
        let mut out = [0u8; ON_DEMAND_HANDLE_LEN];
        out[0..30].copy_from_slice(&self.shm_name);
        out[30..38].copy_from_slice(&self.nbytes.to_le_bytes());
        out[38..46].copy_from_slice(&self.monotonic_id.to_le_bytes());
        write_shape(&mut out[46..94], &self.shape);
        out[94] = self.dtype.code();
        out[95] = self.ndim;
        out[96..112].copy_from_slice(&self.hmac_tag);
        out
    }

    /// Decodes and structurally validates a descriptor. The tag is not checked.
    pub fn decode(data: &[u8]) -> Result<Self, WireError> {
        exact_len("on-demand handle", data, ON_DEMAND_HANDLE_LEN)?;
        let mut r = Reader::new(data, "on-demand handle");
        let shm_name = r.array()?;
        let nbytes = r.u64()?;
        let monotonic_id = r.u64()?;
        let shape = read_shape(&mut r)?;
        let dtype = DType::from_code(r.u8()?)?;
        let ndim = r.u8()?;
        let hmac_tag = r.array()?;
        r.finish()?;
        let handle = Self {
            shm_name,
            nbytes,
            monotonic_id,
            shape,
            dtype,
            ndim,
            hmac_tag,
        };
        handle.validate_structure()?;
        Ok(handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> SessionKey {
        SessionKey::from_bytes(&(0u8..32).collect::<Vec<_>>()).unwrap()
    }

    fn bounds() -> PoolBounds {
        PoolBounds {
            pool_id: 7,
            generation: 3,
            pool_size: 1 << 20,
            slot_count: 16,
        }
    }

    fn pool_handle() -> ShmTensorHandle {
        let (shape, ndim) = pack_shape(&[2, 3, 4]).unwrap();
        ShmTensorHandle {
            offset: 4096,
            nbytes: 48,
            monotonic_id: 0x0102_0304_0506_0708,
            shape,
            hmac_tag: [0; HMAC_TAG_LEN],
            pool_id: 7,
            generation: 3,
            slot_id: 5,
            dtype: DType::BFloat16,
            ndim,
        }
    }

    #[test]
    fn wire_dtype_codes_round_trip() {
        for &d in DType::ALL {
            assert_eq!(DType::from_code(d.code()).unwrap(), d);
            assert_eq!(DType::from_name(d.name()), Some(d));
        }
        assert!(DType::from_code(0).is_err());
        assert!(DType::from_code(18).is_err());
    }

    #[test]
    fn wire_pool_handle_signs_and_rejects_tampering() {
        let mut h = pool_handle();
        h.sign(&key(), &bounds()).unwrap();
        let bytes = h.encode();
        let decoded = ShmTensorHandle::decode(&bytes).unwrap();
        decoded.verify(&key(), &bounds()).unwrap();
        for i in (0..72).chain(88..94) {
            let mut bad = bytes;
            bad[i] ^= 0x01;
            if let Ok(t) = ShmTensorHandle::decode(&bad) {
                assert!(t.verify(&key(), &bounds()).is_err(), "byte {i}");
            }
        }
        let mut bad_tag = decoded.clone();
        bad_tag.hmac_tag[15] ^= 0x80;
        assert_eq!(
            bad_tag.verify(&key(), &bounds()),
            Err(WireError::Authentication)
        );
        let other = SessionKey::from_bytes(&[9u8; 32]).unwrap();
        assert_eq!(
            decoded.verify(&other, &bounds()),
            Err(WireError::Authentication)
        );
    }

    #[test]
    fn wire_pool_handle_bounds_generation_and_overflow() {
        let mut h = pool_handle();
        h.offset = (1 << 20) - 47;
        assert!(matches!(
            h.sign(&key(), &bounds()),
            Err(WireError::Limit { .. })
        ));
        h.offset = u64::MAX - 10;
        assert_eq!(
            h.sign(&key(), &bounds()),
            Err(WireError::Overflow("offset + nbytes"))
        );
        h.offset = (1 << 20) - 48;
        h.sign(&key(), &bounds()).unwrap();
        let rotated = PoolBounds {
            generation: 4,
            ..bounds()
        };
        assert!(matches!(
            h.verify(&key(), &rotated),
            Err(WireError::Mismatch {
                field: "generation",
                ..
            })
        ));
        let mut slot = pool_handle();
        slot.slot_id = 16;
        assert!(matches!(
            slot.sign(&key(), &bounds()),
            Err(WireError::Limit {
                field: "slot_id",
                ..
            })
        ));
    }

    #[test]
    fn wire_handle_structure_is_strict() {
        let mut h = pool_handle();
        h.nbytes = 47;
        assert!(matches!(
            h.validate_structure(),
            Err(WireError::Mismatch {
                field: "nbytes",
                ..
            })
        ));
        let mut h = pool_handle();
        h.shape[4] = 1;
        assert!(h.validate_structure().is_err());
        let mut h = pool_handle();
        h.monotonic_id = 0;
        assert!(h.validate_structure().is_err());
        let mut h = pool_handle();
        h.ndim = 7;
        assert!(h.validate_structure().is_err());
        let (shape, ndim) = pack_shape(&[u64::MAX, 2]).unwrap();
        let h = ShmTensorHandle {
            shape,
            ndim,
            ..pool_handle()
        };
        assert_eq!(
            h.validate_structure(),
            Err(WireError::Overflow("tensor byte length"))
        );
        assert!(pack_shape(&[1; 7]).is_err());
        let mut bytes = pool_handle().encode();
        bytes[94] = 0;
        assert!(ShmTensorHandle::decode(&bytes).is_err());
        assert!(ShmTensorHandle::decode(&bytes[..95]).is_err());
    }

    #[test]
    fn wire_on_demand_names_and_limits() {
        for bad in ["", "/", "noslash", "/a/b", "/a b", "/\u{e9}"] {
            assert!(pack_shm_name(bad).is_err(), "{bad:?}");
        }
        let longest = format!("/{}", "x".repeat(29));
        assert!(pack_shm_name(&longest).is_ok());
        assert!(pack_shm_name(&format!("{longest}y")).is_err());
        let nul = WireError::Invalid {
            field: "shm_name",
            reason: "must not contain NUL",
        };
        let trailing = format!("/{}\0", "x".repeat(28));
        for bad in [
            "\0",
            "/\0",
            "/abc\0",
            "/abc\0\0",
            "/a\0b",
            "\0/abc",
            trailing.as_str(),
        ] {
            assert_eq!(pack_shm_name(bad), Err(nul.clone()), "{bad:?}");
        }
        let packed = pack_shm_name("/abc").unwrap();
        assert_eq!(&packed[..4], b"/abc");
        assert!(packed[4..].iter().all(|&b| b == 0));
        assert_eq!(check_shm_name(&packed), Ok("/abc"));
        let (shape, ndim) = pack_shape(&[1, 16000]).unwrap();
        let mut h = OnDemandShmHandle {
            shm_name: pack_shm_name("/omni_od_7_42").unwrap(),
            nbytes: 64000,
            monotonic_id: 42,
            shape,
            dtype: DType::Float32,
            ndim,
            hmac_tag: [0; HMAC_TAG_LEN],
        };
        assert!(matches!(
            h.sign(&key(), 63999),
            Err(WireError::Limit { .. })
        ));
        h.sign(&key(), 64000).unwrap();
        let decoded = OnDemandShmHandle::decode(&h.encode()).unwrap();
        decoded.verify(&key(), 64000).unwrap();
        assert_eq!(decoded.name().unwrap(), "/omni_od_7_42");
        let mut padded = h.encode();
        padded[20] = b'z';
        assert!(OnDemandShmHandle::decode(&padded).is_err());
        let (shape, ndim) = pack_shape(&[0]).unwrap();
        let empty = OnDemandShmHandle {
            shape,
            ndim,
            nbytes: 0,
            ..h
        };
        assert!(empty.validate_structure().is_err());
    }
}
