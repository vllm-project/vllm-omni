// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use crate::legacy_json::{self, DecodeError};
use crate::object::object_only;
use serde::{de, Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fmt;

pub const TRACE_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct TraceV1 {
    pub version: u32,
    #[serde(deserialize_with = "strict_map")]
    pub snapshots: BTreeMap<String, String>,
    #[serde(deserialize_with = "strict_map")]
    pub cursors: BTreeMap<u32, usize>,
    pub steps: Vec<Step>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct Step {
    pub time_ms: u64,
    pub snapshot: String,
    pub attached: Vec<Attachment>,
    #[serde(deserialize_with = "flat_object")]
    pub event: serde_json::Value,
    #[serde(deserialize_with = "flat_objects")]
    pub expected: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct Attachment {
    pub stage_id: u32,
    pub input_addr: String,
    pub replica_id: u32,
}

object_only!(TraceV1, Step, Attachment);

#[derive(Debug, thiserror::Error)]
pub enum TraceError {
    #[error("trace is not valid UTF-8: {0}")]
    Utf8(#[from] std::str::Utf8Error),
    #[error("malformed trace: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported trace version {0} (expected {TRACE_VERSION})")]
    UnsupportedVersion(u32),
    #[error("snapshot key `{0}` is not a lowercase sha256 hex digest")]
    BadDigestKey(String),
    #[error("snapshot `{key}` digest mismatch: content hashes to {actual}")]
    DigestMismatch { key: String, actual: String },
    #[error("snapshot `{digest}` is invalid: {source}")]
    InvalidSnapshot { digest: String, source: DecodeError },
    #[error("step {step}: snapshot `{digest}` not found")]
    MissingSnapshot { step: usize, digest: String },
    #[error("step {step}: time_ms {time_ms} precedes previous {prev}")]
    TimeRegression {
        step: usize,
        prev: u64,
        time_ms: u64,
    },
    #[error("step {step}: duplicate attachment stage {stage_id} input `{input_addr}`")]
    DuplicateAttachment {
        step: usize,
        stage_id: u32,
        input_addr: String,
    },
    #[error("step {step}: conflicting attachment stage {stage_id} input `{input_addr}` replica {replica_id}")]
    ConflictingAttachment {
        step: usize,
        stage_id: u32,
        input_addr: String,
        replica_id: u32,
    },
    #[error("step {step}: event must be an object with string `kind` and non-blank `id`")]
    BadEvent { step: usize },
    #[error(
        "step {step}: expected[{index}] must be an object with string `kind` and non-blank `id`"
    )]
    BadExpected { step: usize, index: usize },
}

pub fn snapshot_digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

impl TraceV1 {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TraceError> {
        let trace: TraceV1 = serde_json::from_str(std::str::from_utf8(bytes)?)?;
        trace.validate()?;
        Ok(trace)
    }

    fn validate(&self) -> Result<(), TraceError> {
        if self.version != TRACE_VERSION {
            return Err(TraceError::UnsupportedVersion(self.version));
        }
        for (key, raw) in &self.snapshots {
            if key.len() != 64 || !key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                return Err(TraceError::BadDigestKey(key.clone()));
            }
            let actual = snapshot_digest(raw.as_bytes());
            if &actual != key {
                return Err(TraceError::DigestMismatch {
                    key: key.clone(),
                    actual,
                });
            }
            legacy_json::decode(raw.as_bytes()).map_err(|source| TraceError::InvalidSnapshot {
                digest: key.clone(),
                source,
            })?;
        }
        let mut prev = 0u64;
        for (step, s) in self.steps.iter().enumerate() {
            if !self.snapshots.contains_key(&s.snapshot) {
                return Err(TraceError::MissingSnapshot {
                    step,
                    digest: s.snapshot.clone(),
                });
            }
            if s.time_ms < prev {
                return Err(TraceError::TimeRegression {
                    step,
                    prev,
                    time_ms: s.time_ms,
                });
            }
            prev = s.time_ms;
            let mut by_addr: HashMap<(u32, &str), u32> = HashMap::new();
            let mut by_id: HashMap<(u32, u32), &str> = HashMap::new();
            for a in &s.attached {
                let conflict = || TraceError::ConflictingAttachment {
                    step,
                    stage_id: a.stage_id,
                    input_addr: a.input_addr.clone(),
                    replica_id: a.replica_id,
                };
                match by_addr.insert((a.stage_id, &a.input_addr), a.replica_id) {
                    Some(id) if id == a.replica_id => {
                        return Err(TraceError::DuplicateAttachment {
                            step,
                            stage_id: a.stage_id,
                            input_addr: a.input_addr.clone(),
                        })
                    }
                    Some(_) => return Err(conflict()),
                    None => {}
                }
                if by_id
                    .insert((a.stage_id, a.replica_id), &a.input_addr)
                    .is_some()
                {
                    return Err(conflict());
                }
            }
            if !is_envelope(&s.event) {
                return Err(TraceError::BadEvent { step });
            }
            if let Some(index) = s.expected.iter().position(|v| !is_envelope(v)) {
                return Err(TraceError::BadExpected { step, index });
            }
        }
        Ok(())
    }
}

fn is_envelope(v: &serde_json::Value) -> bool {
    v.as_object().is_some_and(|o| {
        o.get("kind")
            .and_then(|k| k.as_str())
            .is_some_and(|k| !k.is_empty())
            && o.get("id")
                .and_then(|i| i.as_str())
                .is_some_and(|i| !i.trim().is_empty())
    })
}

fn flat_object<'de, D: Deserializer<'de>>(d: D) -> Result<serde_json::Value, D::Error> {
    let map: BTreeMap<String, serde_json::Value> = strict_map(d)?;
    let nested = |v: &serde_json::Value| match v {
        serde_json::Value::Object(_) => true,
        serde_json::Value::Array(a) => a.iter().any(|x| x.is_object() || x.is_array()),
        _ => false,
    };
    if let Some(k) = map.iter().find_map(|(k, v)| nested(v).then_some(k)) {
        return Err(de::Error::custom(format_args!(
            "nested value in field {k:?}"
        )));
    }
    Ok(serde_json::Value::Object(map.into_iter().collect()))
}

fn flat_objects<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<serde_json::Value>, D::Error> {
    struct Flat(serde_json::Value);
    impl<'de> Deserialize<'de> for Flat {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            flat_object(d).map(Flat)
        }
    }
    Ok(Vec::<Flat>::deserialize(d)?
        .into_iter()
        .map(|f| f.0)
        .collect())
}

fn strict_map<'de, D, K, V>(d: D) -> Result<BTreeMap<K, V>, D::Error>
where
    D: Deserializer<'de>,
    K: Deserialize<'de> + Ord + fmt::Debug,
    V: Deserialize<'de>,
{
    struct V_<K, V>(std::marker::PhantomData<(K, V)>);
    impl<'de, K: Deserialize<'de> + Ord + fmt::Debug, V: Deserialize<'de>> de::Visitor<'de>
        for V_<K, V>
    {
        type Value = BTreeMap<K, V>;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a map without duplicate keys")
        }
        fn visit_map<A: de::MapAccess<'de>>(self, mut m: A) -> Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some((k, v)) = m.next_entry::<K, V>()? {
                if out.contains_key(&k) {
                    return Err(de::Error::custom(format_args!("duplicate key {k:?}")));
                }
                out.insert(k, v);
            }
            Ok(out)
        }
    }
    d.deserialize_map(V_(std::marker::PhantomData))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legacy_json::test_util::PY_FRAME;
    use serde_json::{json, Value};

    fn sample() -> Value {
        let d = snapshot_digest(PY_FRAME.as_bytes());
        json!({
            "version": 1,
            "snapshots": { d.clone(): PY_FRAME },
            "cursors": { "0": 0, "1": 3 },
            "steps": [
                { "time_ms": 0, "snapshot": d, "attached": [
                    {"stage_id": 0, "input_addr": "tcp://127.0.0.1:5000", "replica_id": 0},
                    {"stage_id": 1, "input_addr": "tcp://127.0.0.1:5000", "replica_id": 0}],
                  "event": {"kind": "start", "id": "r"},
                  "expected": [
                    {"kind": "route", "id": "r", "stage": 0, "candidates": ["tcp://127.0.0.1:5000"], "selected": "tcp://127.0.0.1:5000"},
                    {"kind": "submit", "id": "r", "stage": 0, "replica_id": 0}] },
                { "time_ms": 0, "snapshot": d, "attached": [],
                  "event": {"kind": "cancel", "id": "r", "rpc_id": null}, "expected": [] }
            ]
        })
    }

    fn check(v: &Value) -> Result<TraceV1, TraceError> {
        TraceV1::from_bytes(v.to_string().as_bytes())
    }

    #[test]
    fn valid_trace_roundtrips() {
        let t = check(&sample()).unwrap();
        assert_eq!(t.cursors[&1], 3);
        assert_eq!(t.steps[0].attached[0].input_addr, "tcp://127.0.0.1:5000");
        assert_eq!(t.steps[1].event["kind"], "cancel");
        let again = TraceV1::from_bytes(&serde_json::to_vec(&t).unwrap()).unwrap();
        assert_eq!(again, t);
    }

    #[test]
    fn invalid_traces_are_rejected() {
        let d = snapshot_digest(PY_FRAME.as_bytes());
        let other = r#"{"replicas": [], "timestamp": 0.0}"#;
        let od = snapshot_digest(other.as_bytes());
        type Case = (Box<dyn Fn(&mut Value)>, fn(&TraceError) -> bool);
        let cases: Vec<Case> = vec![
            (Box::new(|v| v["version"] = 2.into()), |e| {
                matches!(e, TraceError::UnsupportedVersion(2))
            }),
            (Box::new(|v| v["extra"] = 1.into()), |e| {
                matches!(e, TraceError::Json(_))
            }),
            (Box::new(|v| v["steps"][0]["extra"] = 1.into()), |e| {
                matches!(e, TraceError::Json(_))
            }),
            (
                Box::new(|v| {
                    v.as_object_mut().unwrap().remove("cursors");
                }),
                |e| matches!(e, TraceError::Json(_)),
            ),
            (Box::new(|v| v["cursors"] = json!({"x": 1})), |e| {
                matches!(e, TraceError::Json(_))
            }),
            (Box::new(|v| v["steps"][0]["time_ms"] = (-1).into()), |e| {
                matches!(e, TraceError::Json(_))
            }),
            (
                Box::new(move |v| v["snapshots"] = json!({ d.to_uppercase(): PY_FRAME })),
                |e| matches!(e, TraceError::BadDigestKey(_)),
            ),
            (
                Box::new(move |v| v["snapshots"][&od] = format!("{other} ").into()),
                |e| matches!(e, TraceError::DigestMismatch { .. }),
            ),
            (
                Box::new(|v| {
                    let bad = r#"{"replicas": [], "timestamp": 0.0, "x": 1}"#;
                    v["snapshots"][snapshot_digest(bad.as_bytes())] = bad.into();
                }),
                |e| matches!(e, TraceError::InvalidSnapshot { source, .. } if source.is_schema_drift()),
            ),
            (
                Box::new(|v| {
                    let r = r#"{"input_addr": "a", "output_addr": "o", "stage_id": 0, "status": "up", "queue_length": 0, "last_heartbeat": 0.0, "registered_at": 0.0}"#;
                    let bad = format!(r#"{{"replicas": [{r}, {r}], "timestamp": 0.0}}"#);
                    v["snapshots"][snapshot_digest(bad.as_bytes())] = bad.as_str().into();
                }),
                |e| {
                    matches!(
                        e,
                        TraceError::InvalidSnapshot {
                            source: DecodeError::DuplicateReplica {
                                index: 1,
                                stage_id: 0,
                                ..
                            },
                            ..
                        }
                    )
                },
            ),
            (Box::new(|v| v["steps"][1]["snapshot"] = "00".into()), |e| {
                matches!(e, TraceError::MissingSnapshot { step: 1, .. })
            }),
            (Box::new(|v| v["steps"][0]["time_ms"] = 5.into()), |e| {
                matches!(
                    e,
                    TraceError::TimeRegression {
                        step: 1,
                        prev: 5,
                        time_ms: 0
                    }
                )
            }),
            (
                Box::new(|v| {
                    v["steps"][1]["attached"] = json!([
                {"stage_id": 0, "input_addr": "a", "replica_id": 1}, {"stage_id": 0, "input_addr": "a", "replica_id": 1}])
                }),
                |e| matches!(e, TraceError::DuplicateAttachment { step: 1, .. }),
            ),
            (
                Box::new(|v| {
                    v["steps"][1]["attached"] = json!([
                {"stage_id": 0, "input_addr": "a", "replica_id": 1}, {"stage_id": 0, "input_addr": "a", "replica_id": 2}])
                }),
                |e| matches!(e, TraceError::ConflictingAttachment { step: 1, .. }),
            ),
            (
                Box::new(|v| {
                    v["steps"][1]["attached"] = json!([
                {"stage_id": 0, "input_addr": "a", "replica_id": 1}, {"stage_id": 0, "input_addr": "b", "replica_id": 1}])
                }),
                |e| matches!(e, TraceError::ConflictingAttachment { step: 1, .. }),
            ),
            (
                Box::new(|v| v["steps"][0]["event"] = json!({"id": "r"})),
                |e| matches!(e, TraceError::BadEvent { step: 0 }),
            ),
            (Box::new(|v| v["steps"][0]["event"] = json!("start")), |e| {
                matches!(e, TraceError::Json(_))
            }),
            (
                Box::new(|v| v["steps"][0]["expected"][1] = json!({"kind": "submit"})),
                |e| matches!(e, TraceError::BadExpected { step: 0, index: 1 }),
            ),
            (
                Box::new(|v| v["steps"][0]["event"]["id"] = "".into()),
                |e| matches!(e, TraceError::BadEvent { step: 0 }),
            ),
            (
                Box::new(|v| v["steps"][1]["event"]["id"] = " \t".into()),
                |e| matches!(e, TraceError::BadEvent { step: 1 }),
            ),
            (
                Box::new(|v| v["steps"][0]["expected"][0]["id"] = " ".into()),
                |e| matches!(e, TraceError::BadExpected { step: 0, index: 0 }),
            ),
            (
                Box::new(|v| v["steps"][1]["event"]["rpc_id"] = json!({"a": 1})),
                |e| matches!(e, TraceError::Json(_)),
            ),
            (
                Box::new(|v| v["steps"][0]["expected"][0]["candidates"] = json!([{"a": 1}])),
                |e| matches!(e, TraceError::Json(_)),
            ),
            (
                Box::new(|v| v["steps"][0]["expected"][0] = json!([])),
                |e| matches!(e, TraceError::Json(_)),
            ),
        ];
        for (i, (mutate, ok)) in cases.into_iter().enumerate() {
            let mut v = sample();
            mutate(&mut v);
            let e = check(&v).unwrap_err();
            assert!(ok(&e), "case {i}: {e}");
        }
        let mut v = sample();
        v["steps"][1]["attached"] = json!([
            {"stage_id": 0, "input_addr": "a", "replica_id": 1}, {"stage_id": 1, "input_addr": "a", "replica_id": 1},
            {"stage_id": 0, "input_addr": "b", "replica_id": 2}]);
        check(&v).unwrap();
    }

    #[test]
    fn digest_covers_raw_bytes_not_reencoding() {
        let t = check(&sample()).unwrap();
        let (key, raw) = t.snapshots.iter().next().unwrap();
        assert_eq!(raw, PY_FRAME);
        assert_eq!(key, &snapshot_digest(PY_FRAME.as_bytes()));
        let reenc = legacy_json::encode(&legacy_json::decode(raw.as_bytes()).unwrap()).unwrap();
        assert_eq!(
            legacy_json::decode(&reenc).unwrap(),
            legacy_json::decode(raw.as_bytes()).unwrap()
        );
        assert_ne!(snapshot_digest(&reenc), *key);
        let mut v = sample();
        v["snapshots"][key] = String::from_utf8(reenc).unwrap().into();
        assert!(matches!(check(&v), Err(TraceError::DigestMismatch { .. })));
    }

    #[test]
    fn duplicate_map_keys_rejected() {
        let d = snapshot_digest(PY_FRAME.as_bytes());
        let snap = serde_json::to_string(PY_FRAME).unwrap();
        let dup_snap = format!(
            r#"{{"version":1,"snapshots":{{"{d}":{snap},"{d}":{snap}}},"cursors":{{}},"steps":[]}}"#
        );
        assert!(matches!(
            TraceV1::from_bytes(dup_snap.as_bytes()),
            Err(TraceError::Json(_))
        ));
        let dup_cur = r#"{"version":1,"snapshots":{},"cursors":{"0":1,"0":2},"steps":[]}"#;
        assert!(matches!(
            TraceV1::from_bytes(dup_cur.as_bytes()),
            Err(TraceError::Json(_))
        ));
        TraceV1::from_bytes(br#"{"version":1,"snapshots":{},"cursors":{},"steps":[]}"#).unwrap();
    }

    #[test]
    fn non_object_values_rejected() {
        let d = snapshot_digest(PY_FRAME.as_bytes());
        fn arr(v: &Value) -> Value {
            let order: &[&str] = if v.get("version").is_some() {
                &["version", "snapshots", "cursors", "steps"]
            } else {
                &["time_ms", "snapshot", "attached", "event", "expected"]
            };
            order.iter().map(|k| v[k].clone()).collect()
        }
        let set = |f: fn(&mut Value)| {
            let mut v = sample();
            f(&mut v);
            v
        };
        let mut cases = vec![
            arr(&sample()),
            json!([1, {}, {}, []]),
            json!(null),
            set(|v| v["steps"][0] = arr(&v["steps"][0])),
            set(|v| v["steps"][0] = json!(null)),
            set(|v| v["steps"][0]["attached"][0] = json!([0, "tcp://127.0.0.1:5000", 0])),
            set(|v| v["steps"][0]["attached"][0] = json!(null)),
            set(|v| v["steps"][0]["attached"] = json!(null)),
            set(|v| v["steps"][0]["event"] = json!(null)),
            set(|v| v["steps"][0]["expected"][0] = json!(null)),
            set(|v| v["snapshots"] = json!(null)),
            set(|v| v["cursors"] = json!([[0, 1]])),
        ];
        for k in ["", " 1", "+1", "01", "-0", "1 ", "0x1", "4294967296"] {
            cases.push(set(|v| v["cursors"] = json!({})));
            cases.last_mut().unwrap()["cursors"][k] = 1.into();
        }
        cases.push(set(|v| v["snapshots"] = json!([])));
        let mut v = sample();
        v["snapshots"][&d] = Value::Null;
        cases.push(v);
        for c in cases {
            let e = check(&c).unwrap_err();
            assert!(matches!(e, TraceError::Json(_)), "{c}: {e}");
        }
    }

    #[test]
    fn duplicate_step_object_keys_rejected() {
        let v = sample();
        let base = v.to_string();
        let ev = v["steps"][0]["event"].to_string();
        let ex = v["steps"][0]["expected"][1].to_string();
        assert!(base.contains(&ev) && base.contains(&ex));
        TraceV1::from_bytes(base.as_bytes()).unwrap();
        let prepend = |obj: &str, field: &str| format!("{{{field},{}", &obj[1..]);
        for (from, field) in [
            (&ev, r#""id":"x""#),
            (&ev, r#""kind":"cancel""#),
            (&ev, r#""id":"r""#),
            (&ex, r#""replica_id":1"#),
            (&ex, r#""stage":1"#),
        ] {
            let to = prepend(from, field);
            let dup = base.replacen(from.as_str(), &to, 1);
            assert_ne!(dup, base);
            let e = TraceV1::from_bytes(dup.as_bytes()).unwrap_err();
            assert!(
                matches!(&e, TraceError::Json(j) if j.to_string().contains("duplicate key")),
                "{to}: {e}"
            );
        }
    }
}
