// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

pub mod legacy_json;
mod object;
#[cfg(feature = "replay")]
pub mod replay;

/// Identifies the original coordinator frame, including JSON formatting.
#[cfg(feature = "snapshot-digest")]
pub fn snapshot_digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
