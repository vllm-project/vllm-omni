// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#![cfg(feature = "replay")]

use omni_wire_schema::{legacy_json, replay::TraceV1, snapshot_digest};

const FRAME: &str = r#"{"replicas": [{"input_addr": "tcp://a:1", "output_addr": "tcp://a:2", "stage_id": 0, "status": "up", "queue_length": 1, "last_heartbeat": 1.5, "registered_at": 1.0}], "timestamp": 2.0}"#;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

const TOKENS: &[&[u8]] = &[
    b"{", b"}", b"[", b"]", b"\"", b":", b",", b"null", b"-1", b"1e999", b"\\u", b"\xff", b"NaN",
    b"\"up\"", b"\0",
];

fn mutate(rng: &mut Rng, seed: &[u8]) -> Vec<u8> {
    let mut v = seed.to_vec();
    for _ in 0..=rng.below(4) {
        let p = rng.below(v.len() + 1);
        match rng.below(5) {
            0 if !v.is_empty() => {
                let i = rng.below(v.len());
                v[i] = rng.next() as u8;
            }
            1 => v.truncate(p),
            2 => {
                let t = TOKENS[rng.below(TOKENS.len())];
                v.splice(p..p, t.iter().copied());
            }
            3 if p < v.len() => {
                let e = p + rng.below(v.len() - p);
                v.drain(p..e);
            }
            _ => {
                let i = rng.below(v.len().max(1));
                let b = *v.get(i).unwrap_or(&b'x');
                v.insert(p, b);
            }
        }
    }
    v
}

#[test]
fn legacy_decode_never_panics() {
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let (mut ok, mut err) = (0, 0);
    for _ in 0..20_000 {
        let input = mutate(&mut rng, FRAME.as_bytes());
        match legacy_json::decode(&input) {
            Ok(l) => {
                ok += 1;
                assert_eq!(
                    legacy_json::decode(&legacy_json::encode(&l).unwrap()).unwrap(),
                    l
                );
            }
            Err(e) => {
                err += 1;
                let _ = e.to_string();
            }
        }
    }
    for len in 0..64 {
        let junk: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        assert!(legacy_json::decode(&junk).is_err() || len > 0);
    }
    let deep = format!("{}{}", "[".repeat(10_000), "]".repeat(10_000));
    assert!(legacy_json::decode(deep.as_bytes()).is_err());
    assert!(err > 0 && ok > 0, "ok={ok} err={err}");
}

#[test]
fn trace_from_bytes_never_panics() {
    let d = snapshot_digest(FRAME.as_bytes());
    let trace = serde_json::json!({
        "version": 1, "snapshots": { d.clone(): FRAME }, "cursors": {"0": 0},
        "steps": [{"time_ms": 1, "snapshot": d, "attached": [{"stage_id": 0, "input_addr": "tcp://a:1", "replica_id": 0}],
                   "event": {"kind": "start", "id": "r"}, "expected": [{"kind": "deferred", "id": "r", "stage": 0}]}]
    }).to_string();
    TraceV1::from_bytes(trace.as_bytes()).unwrap();
    let mut rng = Rng(42);
    for _ in 0..20_000 {
        let input = mutate(&mut rng, trace.as_bytes());
        if let Err(e) = TraceV1::from_bytes(&input) {
            let _ = e.to_string();
        }
    }
}
