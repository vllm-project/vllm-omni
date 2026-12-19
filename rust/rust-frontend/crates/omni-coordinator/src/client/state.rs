// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use omni_wire_schema::legacy_json::{self, ReplicaList};
use omni_wire_schema::replay::snapshot_digest;

pub const DEFAULT_MAX_AGE: Duration = Duration::from_secs(15);

#[derive(Debug, Clone)]
pub struct Snapshot {
    pub list: ReplicaList,
    pub raw: Arc<[u8]>,
    pub digest: String,
    pub received_at: Instant,
    pub seq: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameRejected {
    Multipart { frames: usize },
    Decode { reason: String },
}

impl fmt::Display for FrameRejected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FrameRejected::Multipart { frames } => {
                write!(f, "expected a single-frame message, got {frames} frames")
            }
            FrameRejected::Decode { reason } => write!(f, "invalid replica list: {reason}"),
        }
    }
}

impl std::error::Error for FrameRejected {}

#[derive(Debug, Clone, Copy)]
pub enum Freshness<'a> {
    Startup,
    Fresh(&'a Snapshot),
    Stale(&'a Snapshot),
    Invalidated(&'a Snapshot),
}

impl<'a> Freshness<'a> {
    pub fn label(&self) -> &'static str {
        match self {
            Freshness::Startup => "startup",
            Freshness::Fresh(_) => "fresh",
            Freshness::Stale(_) => "stale",
            Freshness::Invalidated(_) => "invalidated",
        }
    }

    pub fn routable(&self) -> Option<&'a Snapshot> {
        match self {
            Freshness::Fresh(s) => Some(s),
            _ => None,
        }
    }

    pub fn last(&self) -> Option<&'a Snapshot> {
        match self {
            Freshness::Startup => None,
            Freshness::Fresh(s) | Freshness::Stale(s) | Freshness::Invalidated(s) => Some(s),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SnapshotCache {
    max_age: Duration,
    latest: Option<Arc<Snapshot>>,
    invalidated: bool,
    accepted: u64,
    rejected: u64,
    invalidations: u64,
}

impl Default for SnapshotCache {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_AGE)
    }
}

impl SnapshotCache {
    pub fn new(max_age: Duration) -> Self {
        Self {
            max_age,
            latest: None,
            invalidated: false,
            accepted: 0,
            rejected: 0,
            invalidations: 0,
        }
    }

    pub fn max_age(&self) -> Duration {
        self.max_age
    }

    pub fn on_frame(&mut self, bytes: &[u8], now: Instant) -> Result<Arc<Snapshot>, FrameRejected> {
        match legacy_json::decode(bytes) {
            Ok(list) => Ok(self.accept(list, bytes, now)),
            Err(e) => {
                self.rejected += 1;
                Err(FrameRejected::Decode {
                    reason: e.to_string(),
                })
            }
        }
    }

    pub fn on_message<B: AsRef<[u8]>>(
        &mut self,
        frames: &[B],
        now: Instant,
    ) -> Result<Arc<Snapshot>, FrameRejected> {
        if frames.len() != 1 {
            self.rejected += 1;
            return Err(FrameRejected::Multipart {
                frames: frames.len(),
            });
        }
        self.on_frame(frames[0].as_ref(), now)
    }

    pub fn on_disconnect(&mut self) -> bool {
        if self.invalidated {
            return false;
        }
        self.invalidated = true;
        self.invalidations += 1;
        true
    }

    pub fn is_invalidated(&self) -> bool {
        self.invalidated
    }

    pub fn freshness(&self, now: Instant) -> Freshness<'_> {
        let Some(snap) = self.latest.as_deref() else {
            return Freshness::Startup;
        };
        if self.invalidated {
            return Freshness::Invalidated(snap);
        }
        if now.saturating_duration_since(snap.received_at) < self.max_age {
            Freshness::Fresh(snap)
        } else {
            Freshness::Stale(snap)
        }
    }

    pub fn routable(&self, now: Instant) -> Option<&Snapshot> {
        self.freshness(now).routable()
    }

    pub fn latest(&self) -> Option<&Arc<Snapshot>> {
        self.latest.as_ref()
    }

    pub fn accepted_count(&self) -> u64 {
        self.accepted
    }

    pub fn rejected_count(&self) -> u64 {
        self.rejected
    }

    pub fn invalidation_count(&self) -> u64 {
        self.invalidations
    }

    fn accept(&mut self, list: ReplicaList, bytes: &[u8], now: Instant) -> Arc<Snapshot> {
        self.accepted += 1;
        let snap = Arc::new(Snapshot {
            list,
            raw: Arc::from(bytes),
            digest: snapshot_digest(bytes),
            received_at: now,
            seq: self.accepted,
        });
        self.latest = Some(snap.clone());
        self.invalidated = false;
        snap
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_wire_schema::legacy_json::ReplicaStatus;

    const MAX_AGE: Duration = Duration::from_secs(10);

    fn up_frame() -> &'static [u8] {
        br#"{"replicas": [{"input_addr": "tcp://127.0.0.1:5001", "output_addr": "tcp://127.0.0.1:6001", "stage_id": 0, "status": "up", "queue_length": 0, "last_heartbeat": 1700000000.5, "registered_at": 1700000000.25}], "timestamp": 1700000001.0}"#
    }

    fn empty_frame() -> &'static [u8] {
        br#"{"replicas": [], "timestamp": 1700000002.0}"#
    }

    #[test]
    fn startup_is_distinct_from_valid_empty_list() {
        let t0 = Instant::now();
        let mut c = SnapshotCache::new(MAX_AGE);
        assert!(matches!(c.freshness(t0), Freshness::Startup));
        assert!(c.routable(t0).is_none());

        c.on_frame(empty_frame(), t0).unwrap();
        let f = c.freshness(t0);
        assert_eq!(f.label(), "fresh");
        let snap = f.routable().expect("valid empty list is routable");
        assert!(snap.list.replicas.is_empty());
    }

    #[test]
    fn freshness_follows_local_monotonic_time_only() {
        let t0 = Instant::now();
        let mut c = SnapshotCache::new(MAX_AGE);
        let snap = c.on_frame(up_frame(), t0).unwrap();
        assert_eq!(snap.list.replicas[0].status, ReplicaStatus::Up);
        assert_eq!(snap.seq, 1);

        assert_eq!(
            c.freshness(t0 + MAX_AGE - Duration::from_nanos(1)).label(),
            "fresh"
        );
        assert_eq!(c.freshness(t0 + MAX_AGE).label(), "stale");
        assert!(c.routable(t0 + MAX_AGE).is_none());
        assert_eq!(
            c.freshness(t0 + MAX_AGE).last().unwrap().digest,
            snap.digest,
            "stale view keeps last snapshot for diagnostics"
        );
        if let Some(early) = t0.checked_sub(Duration::from_secs(1)) {
            assert_eq!(c.freshness(early).label(), "fresh");
        }

        let t1 = t0 + Duration::from_secs(25);
        c.on_frame(up_frame(), t1).unwrap();
        assert_eq!(
            c.freshness(t1 + MAX_AGE - Duration::from_millis(1)).label(),
            "fresh"
        );
        assert_eq!(c.latest().unwrap().seq, 2);
    }

    #[test]
    fn invalid_frames_do_not_refresh_or_overwrite() {
        let t0 = Instant::now();
        let mut c = SnapshotCache::new(MAX_AGE);
        let good = c.on_frame(up_frame(), t0).unwrap();

        let bad: &[&[u8]] = &[
            b"",
            b"not json",
            b"\xff\xfe",
            br#"{"replicas": []}"#,
            br#"{"timestamp": 1.0}"#,
            br#"{"replicas": [], "timestamp": 1.0, "extra": 1}"#,
            br#"{"replicas": [{"input_addr": "a", "output_addr": "b", "stage_id": 0, "status": "bogus", "queue_length": 0, "last_heartbeat": 1.0, "registered_at": 1.0}], "timestamp": 1.0}"#,
            br#"{"replicas": [{"input_addr": "a", "output_addr": "b", "stage_id": -1, "status": "up", "queue_length": 0, "last_heartbeat": 1.0, "registered_at": 1.0}], "timestamp": 1.0}"#,
            br#"{"replicas": [{"input_addr": "a", "stage_id": 0, "status": "up", "queue_length": 0, "last_heartbeat": 1.0, "registered_at": 1.0}], "timestamp": 1.0}"#,
            br#"[]"#,
        ];
        let t_bad = t0 + MAX_AGE - Duration::from_millis(1);
        for (i, frame) in bad.iter().enumerate() {
            let err = c.on_frame(frame, t_bad).unwrap_err();
            assert!(
                matches!(err, FrameRejected::Decode { .. }),
                "case {i}: {err}"
            );
        }
        assert_eq!(c.rejected_count(), bad.len() as u64);
        assert_eq!(c.accepted_count(), 1);

        let f = c.freshness(t_bad);
        assert_eq!(f.routable().unwrap().digest, good.digest);
        assert_eq!(c.freshness(t0 + MAX_AGE).label(), "stale");
    }

    #[test]
    fn array_or_object_shapes_do_not_replace_or_refresh() {
        let t0 = Instant::now();
        let mut c = SnapshotCache::new(MAX_AGE);
        let good = c.on_frame(up_frame(), t0).unwrap();

        let row = r#"["tcp://127.0.0.1:5002", "tcp://127.0.0.1:6002", 0, "up", 0, 1.0, 1.0]"#;
        let with_status = |s: &str| {
            format!(
                r#"{{"replicas": [{{"input_addr": "tcp://127.0.0.1:5002", "output_addr": "tcp://127.0.0.1:6002", "stage_id": 0, "status": {s}, "queue_length": 0, "last_heartbeat": 1.0, "registered_at": 1.0}}], "timestamp": 1.0}}"#
            )
        };
        assert!(legacy_json::decode(with_status(r#""up""#).as_bytes()).is_ok());
        let bad = [
            r#"[[], 1.0]"#.to_string(),
            format!(r#"[[{row}], 1.0]"#),
            format!(r#"{{"replicas": [{row}], "timestamp": 1.0}}"#),
            with_status(r#"{"up": null}"#),
            with_status(r#"{"up": {}}"#),
            with_status(r#"{"down": null}"#),
            with_status(r#"["up"]"#),
        ];
        let t_bad = t0 + MAX_AGE - Duration::from_millis(1);
        for frame in &bad {
            let err = c.on_frame(frame.as_bytes(), t_bad).unwrap_err();
            assert!(
                matches!(err, FrameRejected::Decode { .. }),
                "{frame}: {err}"
            );
            assert!(Arc::ptr_eq(c.latest().unwrap(), &good), "{frame}");
        }
        assert_eq!(c.rejected_count(), bad.len() as u64);
        assert_eq!(c.accepted_count(), 1);
        let last = c.latest().unwrap();
        assert_eq!((last.seq, last.received_at), (1, t0));
        assert_eq!(&*last.raw, up_frame());
        assert_eq!(c.freshness(t_bad).routable().unwrap().digest, good.digest);
        assert_eq!(c.freshness(t0 + MAX_AGE).label(), "stale");
        assert!(c.routable(t0 + MAX_AGE).is_none());
    }

    #[test]
    fn multipart_messages_are_rejected() {
        let t0 = Instant::now();
        let mut c = SnapshotCache::new(MAX_AGE);
        let err = c.on_message(&[up_frame(), up_frame()], t0).unwrap_err();
        assert_eq!(err, FrameRejected::Multipart { frames: 2 });
        let none: [&[u8]; 0] = [];
        assert!(c.on_message(&none, t0).is_err());
        assert!(matches!(c.freshness(t0), Freshness::Startup));
        assert!(c.on_message(&[up_frame()], t0).is_ok());
    }

    #[test]
    fn disconnect_requires_fresh_full_snapshot() {
        let t0 = Instant::now();
        let mut c = SnapshotCache::new(MAX_AGE);
        c.on_frame(up_frame(), t0).unwrap();
        assert!(c.on_disconnect());
        let t1 = t0 + Duration::from_millis(1);
        assert_eq!(c.freshness(t1).label(), "invalidated");
        assert!(c.routable(t1).is_none());

        assert!(c.on_frame(b"{}", t1).is_err());
        assert_eq!(c.freshness(t1).label(), "invalidated");

        let s = c.on_frame(empty_frame(), t1).unwrap();
        assert_eq!(c.routable(t1).unwrap().digest, s.digest);
        assert_eq!(c.invalidation_count(), 1);
        assert!(!c.is_invalidated());
    }

    #[test]
    fn disconnect_invalidation_is_idempotent() {
        let t0 = Instant::now();
        let mut c = SnapshotCache::new(MAX_AGE);
        c.on_frame(up_frame(), t0).unwrap();

        assert!(c.on_disconnect());
        assert!(!c.on_disconnect());
        assert!(!c.on_disconnect());
        assert_eq!(c.invalidation_count(), 1);
        assert_eq!(c.freshness(t0).label(), "invalidated");

        assert!(c.on_frame(b"junk", t0).is_err());
        assert!(!c.on_disconnect());
        assert_eq!(c.invalidation_count(), 1);

        c.on_frame(empty_frame(), t0).unwrap();
        assert!(c.on_disconnect());
        assert_eq!(c.invalidation_count(), 2);
    }

    #[test]
    fn disconnect_before_any_snapshot_stays_startup() {
        let t0 = Instant::now();
        let mut c = SnapshotCache::new(MAX_AGE);
        assert!(c.on_disconnect());
        assert!(!c.on_disconnect());
        assert!(matches!(c.freshness(t0), Freshness::Startup));
        c.on_frame(empty_frame(), t0).unwrap();
        assert_eq!(c.freshness(t0).label(), "fresh");
    }

    #[test]
    fn digest_is_sha256_of_exact_bytes() {
        let t0 = Instant::now();
        let mut c = SnapshotCache::new(MAX_AGE);
        let a = c.on_frame(empty_frame(), t0).unwrap();
        assert_eq!(a.digest.len(), 64);
        assert_eq!(&*a.raw, empty_frame());
        let b = c
            .on_frame(br#"{"replicas":[],"timestamp":1700000002.0}"#, t0)
            .unwrap();
        assert_ne!(a.digest, b.digest);
        assert_eq!(a.digest, snapshot_digest(empty_frame()));
        assert_eq!(
            snapshot_digest(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn replay_is_deterministic() {
        let run = || {
            let t0 = Instant::now();
            let mut c = SnapshotCache::new(MAX_AGE);
            let mut out = Vec::new();
            let script: &[(u64, Option<&[u8]>)] = &[
                (0, Some(up_frame())),
                (5_000, Some(b"junk")),
                (9_000, None),
                (9_500, Some(empty_frame())),
                (30_000, Some(b"junk")),
            ];
            for &(ms, frame) in script {
                let now = t0 + Duration::from_millis(ms);
                match frame {
                    Some(f) => {
                        let _ = c.on_frame(f, now);
                    }
                    None => {
                        c.on_disconnect();
                    }
                }
                let f = c.freshness(now);
                out.push((f.label(), f.last().map(|s| s.digest.clone())));
            }
            out
        };
        let a = run();
        assert_eq!(a, run());
        let labels: Vec<_> = a.iter().map(|x| x.0).collect();
        assert_eq!(labels, ["fresh", "fresh", "invalidated", "fresh", "stale"]);
    }
}
