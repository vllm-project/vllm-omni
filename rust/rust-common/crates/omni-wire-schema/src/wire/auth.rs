// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::WireError;
use hmac::{Hmac, Mac};
use sha2::Sha256;

/// Length of the per-session HMAC-SHA256 key.
pub const SESSION_KEY_LEN: usize = 32;
/// Length of the left-truncated HMAC-SHA256 tag (HMAC-SHA256-128).
pub const HMAC_TAG_LEN: usize = 16;

/// A 32-byte session key delivered out of band.
///
/// The key is never derived, generated or read from the environment here.
/// `Debug` output is redacted.
#[derive(Clone)]
pub struct SessionKey([u8; SESSION_KEY_LEN]);

impl SessionKey {
    /// Accepts exactly 32 bytes and rejects the all-zero key.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        let key: [u8; SESSION_KEY_LEN] = bytes.try_into().map_err(|_| WireError::Length {
            what: "session key",
            expected: SESSION_KEY_LEN,
            actual: bytes.len(),
        })?;
        if key.iter().all(|&b| b == 0) {
            return Err(WireError::Invalid {
                field: "session key",
                reason: "all-zero key",
            });
        }
        Ok(Self(key))
    }

    fn mac(&self, label: &[u8], parts: &[&[u8]]) -> Hmac<Sha256> {
        let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(&self.0)
            .expect("HMAC-SHA256 accepts any key length");
        mac.update(label);
        for part in parts {
            mac.update(part);
        }
        mac
    }

    pub(crate) fn tag(&self, label: &[u8], parts: &[&[u8]]) -> [u8; HMAC_TAG_LEN] {
        let full = self.mac(label, parts).finalize().into_bytes();
        let mut out = [0u8; HMAC_TAG_LEN];
        out.copy_from_slice(&full[..HMAC_TAG_LEN]);
        out
    }

    pub(crate) fn verify(
        &self,
        label: &[u8],
        parts: &[&[u8]],
        tag: &[u8; HMAC_TAG_LEN],
    ) -> Result<(), WireError> {
        self.mac(label, parts)
            .verify_truncated_left(tag)
            .map_err(|_| WireError::Authentication)
    }
}

impl std::fmt::Debug for SessionKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SessionKey(<redacted>)")
    }
}
