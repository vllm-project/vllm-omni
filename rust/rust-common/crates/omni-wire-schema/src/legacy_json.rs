// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use crate::object::object_only;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReplicaStatus {
    Up,
    Down,
    Error,
}

impl<'de> Deserialize<'de> for ReplicaStatus {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct StatusStr;
        impl serde::de::Visitor<'_> for StatusStr {
            type Value = ReplicaStatus;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str(r#"one of the strings "up", "down" or "error""#)
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<ReplicaStatus, E> {
                match v {
                    "up" => Ok(ReplicaStatus::Up),
                    "down" => Ok(ReplicaStatus::Down),
                    "error" => Ok(ReplicaStatus::Error),
                    _ => Err(E::unknown_variant(v, &["up", "down", "error"])),
                }
            }
        }
        d.deserialize_str(StatusStr)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct ReplicaInfo {
    pub input_addr: String,
    pub output_addr: String,
    pub stage_id: u32,
    pub status: ReplicaStatus,
    pub queue_length: u64,
    pub last_heartbeat: f64,
    pub registered_at: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct ReplicaList {
    pub replicas: Vec<ReplicaInfo>,
    pub timestamp: f64,
}

object_only!(ReplicaInfo, ReplicaList);

#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    #[error("frame is not valid UTF-8: {0}")]
    Utf8(#[from] std::str::Utf8Error),
    #[error("malformed JSON: {0}")]
    Syntax(serde_json::Error),
    #[error("schema drift: {0}")]
    Schema(serde_json::Error),
    #[error("duplicate replica at replicas[{index}]: stage {stage_id} input `{input_addr}`")]
    DuplicateReplica {
        index: usize,
        stage_id: u32,
        input_addr: String,
    },
}

impl DecodeError {
    pub fn is_schema_drift(&self) -> bool {
        matches!(self, DecodeError::Schema(_))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum EncodeError {
    #[error("non-finite float in field `{0}`")]
    NonFinite(String),
    #[error("serialization failed: {0}")]
    Json(#[from] serde_json::Error),
}

pub fn decode(bytes: &[u8]) -> Result<ReplicaList, DecodeError> {
    let text = std::str::from_utf8(bytes)?;
    let list: ReplicaList = serde_json::from_str(text).map_err(|e| match e.classify() {
        serde_json::error::Category::Data => DecodeError::Schema(e),
        _ => DecodeError::Syntax(e),
    })?;
    let mut seen = HashSet::with_capacity(list.replicas.len());
    for (index, r) in list.replicas.iter().enumerate() {
        if !seen.insert((r.stage_id, r.input_addr.as_str())) {
            return Err(DecodeError::DuplicateReplica {
                index,
                stage_id: r.stage_id,
                input_addr: r.input_addr.clone(),
            });
        }
    }
    Ok(list)
}

pub fn encode(list: &ReplicaList) -> Result<Vec<u8>, EncodeError> {
    let finite = |v: f64, f: String| {
        if v.is_finite() {
            Ok(())
        } else {
            Err(EncodeError::NonFinite(f))
        }
    };
    finite(list.timestamp, "timestamp".into())?;
    for (i, r) in list.replicas.iter().enumerate() {
        finite(r.last_heartbeat, format!("replicas[{i}].last_heartbeat"))?;
        finite(r.registered_at, format!("replicas[{i}].registered_at"))?;
    }
    Ok(serde_json::to_vec(list)?)
}

/// How a host-language adapter reads one field from a decoded payload mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostLookup {
    /// `payload[name]`.
    Item,
    /// `payload.get(name)`.
    Get,
    /// `payload.get(name, [])`.
    GetOrEmptyList,
    /// `payload.get(name, now())`, with `now()` always evaluated.
    GetOrNow,
}

/// Conversion a host-language adapter applies to a looked-up field value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostConvert {
    Keep,
    Str,
    Int,
    Float,
    /// The host's `ReplicaStatus` constructor.
    Status,
    /// Each element becomes a replica built from [`HOST_REPLICA_INFO`].
    ReplicaInfos,
}

/// One field of the tolerant host-language view of the legacy schema.
///
/// Field order is both the decode evaluation order and the encoded key order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostField {
    pub name: &'static str,
    pub lookup: HostLookup,
    pub convert: HostConvert,
}

const fn host(name: &'static str, lookup: HostLookup, convert: HostConvert) -> HostField {
    HostField {
        name,
        lookup,
        convert,
    }
}

/// `ReplicaInfo` as published by the coordinator and decoded by hubs.
pub const HOST_REPLICA_INFO: [HostField; 7] = [
    host("input_addr", HostLookup::Item, HostConvert::Keep),
    host("output_addr", HostLookup::Item, HostConvert::Keep),
    host("stage_id", HostLookup::Item, HostConvert::Int),
    host("status", HostLookup::Item, HostConvert::Status),
    host("queue_length", HostLookup::Item, HostConvert::Int),
    host("last_heartbeat", HostLookup::Item, HostConvert::Float),
    host("registered_at", HostLookup::Item, HostConvert::Float),
];

/// `ReplicaList` as published by the coordinator and decoded by hubs.
pub const HOST_REPLICA_LIST: [HostField; 2] = [
    host(
        "replicas",
        HostLookup::GetOrEmptyList,
        HostConvert::ReplicaInfos,
    ),
    host("timestamp", HostLookup::GetOrNow, HostConvert::Float),
];

/// `ReplicaEvent` as sent by stage clients and decoded by the coordinator.
pub const HOST_REPLICA_EVENT: [HostField; 6] = [
    host("input_addr", HostLookup::Item, HostConvert::Str),
    host("output_addr", HostLookup::Item, HostConvert::Str),
    host("stage_id", HostLookup::Item, HostConvert::Int),
    host("event_type", HostLookup::Item, HostConvert::Str),
    host("status", HostLookup::Get, HostConvert::Status),
    host("queue_length", HostLookup::Get, HostConvert::Keep),
];

#[cfg(test)]
pub(crate) mod test_util {
    pub(crate) const PY_FRAME: &str = r#"{"replicas": [{"input_addr": "tcp://127.0.0.1:5000", "output_addr": "tcp://127.0.0.1:5001", "stage_id": 0, "status": "up", "queue_length": 2, "last_heartbeat": 1734567890.123456, "registered_at": 1734567800.5}, {"input_addr": "tcp://h\u00e9:1", "output_addr": "x", "stage_id": 1, "status": "error", "queue_length": 0, "last_heartbeat": 1e+16, "registered_at": 1e-05}], "timestamp": 1734567891.0}"#;
}

#[cfg(test)]
mod tests {
    use super::test_util::PY_FRAME;
    use super::*;

    fn assert_semantic_eq(a: &ReplicaList, b: &ReplicaList) {
        assert_eq!(a, b);
        assert_eq!(a.timestamp.to_bits(), b.timestamp.to_bits());
        for (x, y) in a.replicas.iter().zip(&b.replicas) {
            assert_eq!(x.last_heartbeat.to_bits(), y.last_heartbeat.to_bits());
            assert_eq!(x.registered_at.to_bits(), y.registered_at.to_bits());
        }
    }

    fn assert_reencode_agrees(raw: &[u8]) -> ReplicaList {
        let l = decode(raw).unwrap();
        let out = encode(&l).unwrap();
        assert_semantic_eq(&decode(&out).unwrap(), &l);
        let v_raw: serde_json::Value = serde_json::from_slice(raw).unwrap();
        let v_out: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v_raw, v_out);
        l
    }

    fn rep(stage_id: u32, input_addr: &str) -> ReplicaInfo {
        ReplicaInfo {
            input_addr: input_addr.into(),
            output_addr: "o".into(),
            stage_id,
            status: ReplicaStatus::Up,
            queue_length: 0,
            last_heartbeat: 0.0,
            registered_at: 0.0,
        }
    }

    #[test]
    fn decode_python_frame_and_reencode_semantically() {
        let l = assert_reencode_agrees(PY_FRAME.as_bytes());
        assert_eq!(l.replicas.len(), 2);
        let r = &l.replicas[0];
        assert_eq!(
            (r.stage_id, r.status, r.queue_length),
            (0, ReplicaStatus::Up, 2)
        );
        assert_eq!(r.last_heartbeat, 1734567890.123456);
        assert_eq!(r.registered_at, 1734567800.5);
        assert_eq!(l.replicas[1].input_addr, "tcp://hé:1");
        assert_eq!(l.replicas[1].status, ReplicaStatus::Error);
        assert_eq!(l.replicas[1].last_heartbeat, 1e16);
        assert_eq!(l.replicas[1].registered_at, 1e-5);
        assert_eq!(l.timestamp, 1734567891.0);
        assert_ne!(encode(&l).unwrap(), PY_FRAME.as_bytes());
    }

    #[test]
    fn floats_roundtrip_exactly() {
        for t in [
            "2.1367106979533398e-33",
            "0.1",
            "-0.0",
            "5e-324",
            "1.7976931348623157e+308",
            "1734567890.123456",
            "1e+16",
            "1e-05",
            "123456789.125",
            "2.2250738585072014e-308",
        ] {
            let raw = format!(r#"{{"replicas": [], "timestamp": {t}}}"#);
            let l = assert_reencode_agrees(raw.as_bytes());
            assert_eq!(
                l.timestamp.to_bits(),
                t.parse::<f64>().unwrap().to_bits(),
                "{t}"
            );
        }
        let mut x = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..10_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = f64::from_bits(x);
            if v.is_finite() {
                let l = ReplicaList {
                    replicas: vec![],
                    timestamp: v,
                };
                assert_semantic_eq(&decode(&encode(&l).unwrap()).unwrap(), &l);
            }
        }
    }

    #[test]
    fn empty_list_is_valid() {
        let l = assert_reencode_agrees(br#"{"replicas": [], "timestamp": 0.0}"#);
        assert!(l.replicas.is_empty());
    }

    #[test]
    fn duplicate_replica_is_rejected() {
        let mk = |replicas| {
            encode(&ReplicaList {
                replicas,
                timestamp: 0.0,
            })
            .unwrap()
        };
        decode(&mk(vec![rep(0, "a"), rep(1, "a"), rep(0, "b")])).unwrap();
        let mut down = rep(1, "a");
        down.status = ReplicaStatus::Down;
        let e = decode(&mk(vec![rep(0, "a"), rep(1, "a"), down])).unwrap_err();
        assert!(
            matches!(&e, DecodeError::DuplicateReplica { index: 2, stage_id: 1, input_addr } if input_addr == "a"),
            "{e}"
        );
        assert!(!e.is_schema_drift());
        let raw = r#"{"replicas": [
            {"input_addr": "h\u00e9", "output_addr": "o", "stage_id": 0, "status": "up", "queue_length": 0, "last_heartbeat": 0.0, "registered_at": 0.0},
            {"input_addr": "hé", "output_addr": "p", "stage_id": 0, "status": "down", "queue_length": 1, "last_heartbeat": 1.0, "registered_at": 1.0}],
            "timestamp": 0.0}"#;
        assert!(matches!(
            decode(raw.as_bytes()),
            Err(DecodeError::DuplicateReplica {
                index: 1,
                stage_id: 0,
                ..
            })
        ));
    }

    #[test]
    fn schema_drift_is_rejected() {
        let base: serde_json::Value = serde_json::from_str(PY_FRAME).unwrap();
        let mut cases: Vec<serde_json::Value> = Vec::new();
        for f in [
            "input_addr",
            "output_addr",
            "stage_id",
            "status",
            "queue_length",
            "last_heartbeat",
            "registered_at",
        ] {
            let mut v = base.clone();
            v["replicas"][0].as_object_mut().unwrap().remove(f);
            cases.push(v);
        }
        for (path, val) in [
            ("stage_id", serde_json::json!("0")),
            ("stage_id", serde_json::json!(-1)),
            ("stage_id", serde_json::json!(4294967296u64)),
            ("stage_id", serde_json::json!(0.5)),
            ("queue_length", serde_json::json!(-3)),
            ("status", serde_json::json!("UP")),
            ("status", serde_json::json!("unknown")),
            ("input_addr", serde_json::json!(null)),
            ("last_heartbeat", serde_json::json!("1.0")),
            ("extra", serde_json::json!(1)),
        ] {
            let mut v = base.clone();
            v["replicas"][0][path] = val;
            cases.push(v);
        }
        let mut v = base.clone();
        v.as_object_mut().unwrap().remove("timestamp");
        cases.push(v);
        let mut v = base.clone();
        v.as_object_mut().unwrap().remove("replicas");
        cases.push(v);
        let mut v = base.clone();
        v["version"] = 1.into();
        cases.push(v);
        cases.push(serde_json::json!([]));
        cases.push(serde_json::json!(null));
        for c in cases {
            let e = decode(c.to_string().as_bytes()).unwrap_err();
            assert!(e.is_schema_drift(), "{c}: {e}");
        }
        let dup = br#"{"replicas": [], "timestamp": 0.0, "timestamp": 1.0}"#;
        assert!(decode(dup).unwrap_err().is_schema_drift());
    }

    #[test]
    fn non_object_frames_are_rejected() {
        let r = r#"["a", "b", 0, "up", 1, 2.0, 3.0]"#;
        for bad in [
            r#"[[], 1]"#.to_string(),
            r#"[[], 1.0, "extra"]"#.into(),
            format!(r#"[[{r}], 2.0]"#),
            format!(r#"{{"replicas": [{r}], "timestamp": 2.0}}"#),
            r#"{"replicas": [null], "timestamp": 2.0}"#.into(),
            r#"{"replicas": [[]], "timestamp": 2.0}"#.into(),
            r#"{"replicas": null, "timestamp": 2.0}"#.into(),
            r#""{}""#.into(),
            "1".into(),
        ] {
            let e = decode(bad.as_bytes()).unwrap_err();
            assert!(e.is_schema_drift(), "{bad}: {e}");
        }
        assert!(serde_json::from_str::<ReplicaInfo>(r).is_err());
        let obj = r#"{"input_addr": "a", "output_addr": "b", "stage_id": 0, "status": "up", "queue_length": 1, "last_heartbeat": 2.0, "registered_at": 3.0}"#;
        assert_eq!(
            serde_json::from_str::<ReplicaInfo>(obj)
                .unwrap()
                .output_addr,
            "b"
        );
    }

    #[test]
    fn status_accepts_only_exact_strings() {
        let base: serde_json::Value = serde_json::from_str(PY_FRAME).unwrap();
        for bad in [
            serde_json::json!({"up": null}),
            serde_json::json!({"up": {}}),
            serde_json::json!({"up": []}),
            serde_json::json!({"down": null}),
            serde_json::json!({"error": null}),
            serde_json::json!({}),
            serde_json::json!(["up"]),
            serde_json::json!([]),
            serde_json::json!(null),
            serde_json::json!(0),
            serde_json::json!(true),
            serde_json::json!("Up"),
            serde_json::json!(" up"),
            serde_json::json!(""),
        ] {
            assert!(
                serde_json::from_value::<ReplicaStatus>(bad.clone()).is_err(),
                "{bad}"
            );
            assert!(
                serde_json::from_str::<ReplicaStatus>(&bad.to_string()).is_err(),
                "{bad}"
            );
            let mut v = base.clone();
            v["replicas"][0]["status"] = bad.clone();
            let e = decode(v.to_string().as_bytes()).unwrap_err();
            assert!(e.is_schema_drift(), "{bad}: {e}");
        }
        for (s, want) in [
            ("up", ReplicaStatus::Up),
            ("down", ReplicaStatus::Down),
            ("error", ReplicaStatus::Error),
        ] {
            let json = format!("\"{s}\"");
            assert_eq!(serde_json::from_str::<ReplicaStatus>(&json).unwrap(), want);
            assert_eq!(serde_json::to_string(&want).unwrap(), json);
            let mut v = base.clone();
            v["replicas"][0]["status"] = s.into();
            assert_eq!(
                decode(v.to_string().as_bytes()).unwrap().replicas[0].status,
                want
            );
        }
        assert_eq!(
            serde_json::from_str::<ReplicaStatus>(r#""\u0075p""#).unwrap(),
            ReplicaStatus::Up
        );
    }

    #[test]
    fn malformed_frames_are_typed() {
        assert!(matches!(decode(b"\xff\xfe"), Err(DecodeError::Utf8(_))));
        for bad in [
            &b""[..],
            b"{",
            b"{\"replicas\": [], \"timestamp\": NaN}",
            b"\xef\xbb\xbf{}",
            b"{\"replicas\": [], \"timestamp\": 0.0} x",
            b"{\"timestamp\": 1e999, \"replicas\": []}",
        ] {
            assert!(
                matches!(decode(bad), Err(DecodeError::Syntax(_))),
                "{:?}",
                String::from_utf8_lossy(bad)
            );
        }
    }

    #[test]
    fn encode_rejects_non_finite() {
        let mut l = decode(PY_FRAME.as_bytes()).unwrap();
        l.replicas[1].registered_at = f64::NAN;
        assert!(
            matches!(encode(&l), Err(EncodeError::NonFinite(f)) if f == "replicas[1].registered_at")
        );
        l.timestamp = f64::INFINITY;
        assert!(matches!(encode(&l), Err(EncodeError::NonFinite(f)) if f == "timestamp"));
    }

    #[test]
    fn escapes_and_extremes_roundtrip() {
        let l = ReplicaList {
            replicas: vec![ReplicaInfo {
                input_addr: "a\"\\\n\t\u{7f}\u{1}😀".into(),
                output_addr: String::new(),
                stage_id: u32::MAX,
                status: ReplicaStatus::Down,
                queue_length: u64::MAX,
                last_heartbeat: -0.0,
                registered_at: f64::MIN_POSITIVE,
            }],
            timestamp: f64::MAX,
        };
        assert_semantic_eq(&decode(&encode(&l).unwrap()).unwrap(), &l);
        let py = r#"{"replicas": [{"input_addr": "a\"\\\n\t\u007f\u0001\ud83d\ude00", "output_addr": "", "stage_id": 4294967295, "status": "down", "queue_length": 18446744073709551615, "last_heartbeat": -0.0, "registered_at": 2.2250738585072014e-308}], "timestamp": 1.7976931348623157e+308}"#;
        assert_semantic_eq(&assert_reencode_agrees(py.as_bytes()), &l);
    }

    #[test]
    fn host_tables_match_strict_schema() {
        let list = ReplicaList {
            replicas: vec![rep(1, "i")],
            timestamp: 1.0,
        };
        let text = String::from_utf8(encode(&list).unwrap()).unwrap();
        let ordered = |fields: &[HostField]| {
            let at: Vec<_> = fields
                .iter()
                .map(|f| text.find(&format!("\"{}\":", f.name)).unwrap())
                .collect();
            assert!(at.windows(2).all(|w| w[0] < w[1]), "{fields:?}");
        };
        ordered(&HOST_REPLICA_INFO);
        ordered(&HOST_REPLICA_LIST);
        assert_eq!(
            text.matches("\":").count(),
            HOST_REPLICA_INFO.len() + HOST_REPLICA_LIST.len()
        );
    }
}
