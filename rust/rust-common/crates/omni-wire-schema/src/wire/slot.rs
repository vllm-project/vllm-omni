// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::{exact_len, Reader, WireError};

/// Encoded and in-memory size of a slot header.
pub const SLOT_HEADER_LEN: usize = 64;

const PIXEL_LAYOUT_MASK: u32 = 0xff;

/// Slot lifecycle state stored in the first header word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SlotState {
    Free = 0,
    Writing = 1,
    Published = 2,
    Stalled = 3,
}

impl SlotState {
    pub fn from_code(code: u32) -> Result<Self, WireError> {
        match code {
            0 => Ok(Self::Free),
            1 => Ok(Self::Writing),
            2 => Ok(Self::Published),
            3 => Ok(Self::Stalled),
            _ => Err(WireError::UnknownCode {
                field: "slot state",
                value: code.into(),
            }),
        }
    }
}

/// Pixel layout carried in the low byte of the slot flags. Other bits are reserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum PixelLayout {
    None = 0,
    Rgb24 = 1,
    Yuv420p = 2,
}

impl PixelLayout {
    /// Decodes flags, rejecting unknown layouts and reserved bits.
    pub fn from_flags(flags: u32) -> Result<Self, WireError> {
        if flags & !PIXEL_LAYOUT_MASK != 0 {
            return Err(WireError::Invalid {
                field: "slot flags",
                reason: "reserved bits must be zero",
            });
        }
        match flags {
            0 => Ok(Self::None),
            1 => Ok(Self::Rgb24),
            2 => Ok(Self::Yuv420p),
            _ => Err(WireError::UnknownCode {
                field: "pixel layout",
                value: flags.into(),
            }),
        }
    }

    pub fn flags(self) -> u32 {
        self as u32
    }
}

/// A plain copy of the 64-byte header, used for codecs and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotHeaderSnapshot {
    pub state: SlotState,
    pub reader_count: u32,
    pub expected_readers: u32,
    pub flags: PixelLayout,
    pub slot_monotonic_id: u64,
}

impl SlotHeaderSnapshot {
    pub fn encode(&self) -> [u8; SLOT_HEADER_LEN] {
        let mut out = [0u8; SLOT_HEADER_LEN];
        out[0..4].copy_from_slice(&(self.state as u32).to_le_bytes());
        out[4..8].copy_from_slice(&self.reader_count.to_le_bytes());
        out[8..12].copy_from_slice(&self.expected_readers.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.flags().to_le_bytes());
        out[16..24].copy_from_slice(&self.slot_monotonic_id.to_le_bytes());
        out
    }

    /// Decodes a header copy, requiring known codes and zero reserved bytes.
    pub fn decode(data: &[u8]) -> Result<Self, WireError> {
        exact_len("slot header", data, SLOT_HEADER_LEN)?;
        let mut r = Reader::new(data, "slot header");
        let state = SlotState::from_code(r.u32()?)?;
        let reader_count = r.u32()?;
        let expected_readers = r.u32()?;
        let flags = PixelLayout::from_flags(r.u32()?)?;
        let slot_monotonic_id = r.u64()?;
        if r.take(40)?.iter().any(|&b| b != 0) {
            return Err(WireError::Invalid {
                field: "slot header",
                reason: "reserved bytes must be zero",
            });
        }
        r.finish()?;
        Ok(Self {
            state,
            reader_count,
            expected_readers,
            flags,
            slot_monotonic_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_slot_header_codec_is_strict() {
        let snap = SlotHeaderSnapshot {
            state: SlotState::Published,
            reader_count: 1,
            expected_readers: 2,
            flags: PixelLayout::Rgb24,
            slot_monotonic_id: 0x1122_3344_5566_7788,
        };
        let bytes = snap.encode();
        assert_eq!(SlotHeaderSnapshot::decode(&bytes).unwrap(), snap);
        let mut bad = bytes;
        bad[63] = 1;
        assert!(SlotHeaderSnapshot::decode(&bad).is_err());
        let mut bad = bytes;
        bad[0] = 4;
        assert!(SlotHeaderSnapshot::decode(&bad).is_err());
        let mut bad = bytes;
        bad[13] = 1;
        assert!(SlotHeaderSnapshot::decode(&bad).is_err());
        assert!(SlotHeaderSnapshot::decode(&bytes[..63]).is_err());
    }
}
