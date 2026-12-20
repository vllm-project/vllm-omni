// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use omni_wire_schema::wire::{
    pack_shape, pack_shm_name, CancelReason, ControlEvent, DType, OnDemandShmHandle, PixelLayout,
    PoolBounds, ProtoVersion, SessionKey, ShmTensorHandle, SlotHeaderSnapshot, SlotState,
    TensorRef, WireEnvelope, WireError, MAX_PAYLOAD_BYTES, MAX_REFS,
};

const SCHEMA_HASH_V1: u64 = 0x62bb_4dbe_3265_27e9;
const SCHEMA_HASH_V2: u64 = 0xb652_4e41_bbfa_aa02;
const POOL: &str = "001000000000000030000000000000000807060504030201020000000000000003000000000000000400000000000000000000000000000000000000000000000000000000000000f68f527edf0a2c1dfcbe0c9395d9e4d80700030005000803";
const ON_DEMAND: &str = "2f6f6d6e695f6f645f375f3432000000000000000000000000000000000000fa0000000000002a000000000000000100000000000000803e00000000000000000000000000000000000000000000000000000000000000000000000000000902e4631fe199b2d8aa10c849b11bb52172";
const SUBMIT_V2: &str = "4f4d4e570200080002aafabb414e52b605007265712d310100000009000000000000006a00000001020000000102010001001000000000000030000000000000000807060504030201020000000000000003000000000000000400000000000000000000000000000000000000000000000000000000000000f68f527edf0a2c1dfcbe0c9395d9e4d80700030005000803";
const CANCEL_V1: &str = "4f4d4e5701000700e9276532be4dbb6205007265712d3100000000020000000202";
const CHUNK_V2: &str = "4f4d4e570200080002aafabb414e52b605007265712d3202000000040000000000000083000000030300000000000000010200000068690100022f6f6d6e695f6f645f375f3432000000000000000000000000000000000000fa0000000000002a000000000000000100000000000000803e00000000000000000000000000000000000000000000000000000000000000000000000000000902e4631fe199b2d8aa10c849b11bb52172";
const ACK_V2: &str = "4f4d4e570200080002aafabb414e52b605007265712d3202000000040000000000000009000000040400000000000000";
const RESUME_V2: &str = "4f4d4e570200080002aafabb414e52b605007265712d32020000000500000000000000110000000504000000000000000400000000000000";
const SLOT: &str = "02000000010000000200000001000000887766554433221100000000000000000000000000000000000000000000000000000000000000000000000000000000";

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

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
    let mut h = ShmTensorHandle {
        offset: 4096,
        nbytes: 48,
        monotonic_id: 0x0102_0304_0506_0708,
        shape,
        hmac_tag: [0; 16],
        pool_id: 7,
        generation: 3,
        slot_id: 5,
        dtype: DType::BFloat16,
        ndim,
    };
    h.sign(&key(), &bounds()).unwrap();
    h
}

fn on_demand_handle() -> OnDemandShmHandle {
    let (shape, ndim) = pack_shape(&[1, 16000]).unwrap();
    let mut h = OnDemandShmHandle {
        shm_name: pack_shm_name("/omni_od_7_42").unwrap(),
        nbytes: 64000,
        monotonic_id: 42,
        shape,
        dtype: DType::Float32,
        ndim,
        hmac_tag: [0; 16],
    };
    h.sign(&key(), 1 << 20).unwrap();
    h
}

fn envelope(
    proto_ver: ProtoVersion,
    req: &str,
    stage_id: u32,
    epoch: u64,
    event: ControlEvent,
) -> WireEnvelope {
    WireEnvelope {
        proto_ver,
        req_id: req.to_owned(),
        stage_id,
        epoch,
        event,
    }
}

fn goldens() -> Vec<(&'static str, WireEnvelope)> {
    vec![
        (
            SUBMIT_V2,
            envelope(
                ProtoVersion::V2,
                "req-1",
                1,
                9,
                ControlEvent::Submit {
                    params: vec![1, 2],
                    refs: vec![TensorRef::Pool(pool_handle())],
                },
            ),
        ),
        (
            CANCEL_V1,
            envelope(
                ProtoVersion::V1,
                "req-1",
                0,
                0,
                ControlEvent::Cancel {
                    reason: CancelReason::Timeout,
                },
            ),
        ),
        (
            CHUNK_V2,
            envelope(
                ProtoVersion::V2,
                "req-2",
                2,
                4,
                ControlEvent::Chunk {
                    seq: 3,
                    last: true,
                    inline: b"hi".to_vec(),
                    refs: vec![TensorRef::OnDemand(on_demand_handle())],
                },
            ),
        ),
        (
            ACK_V2,
            envelope(
                ProtoVersion::V2,
                "req-2",
                2,
                4,
                ControlEvent::Ack { next_seq: 4 },
            ),
        ),
        (
            RESUME_V2,
            envelope(
                ProtoVersion::V2,
                "req-2",
                2,
                5,
                ControlEvent::Resume {
                    prev_epoch: 4,
                    next_seq: 4,
                },
            ),
        ),
    ]
}

#[test]
fn wire_golden_schema_hashes() {
    assert_eq!(ProtoVersion::V1.schema_hash(), SCHEMA_HASH_V1);
    assert_eq!(ProtoVersion::V2.schema_hash(), SCHEMA_HASH_V2);
    assert_eq!(ProtoVersion::PREVIOUS.field_count(), 7);
    assert_eq!(ProtoVersion::CURRENT.field_count(), 8);
}

#[test]
fn wire_golden_handles() {
    assert_eq!(pool_handle().encode().to_vec(), hex(POOL));
    assert_eq!(on_demand_handle().encode().to_vec(), hex(ON_DEMAND));
    let pool = ShmTensorHandle::decode(&hex(POOL)).unwrap();
    pool.verify(&key(), &bounds()).unwrap();
    assert_eq!(pool.dims(), &[2, 3, 4]);
    let od = OnDemandShmHandle::decode(&hex(ON_DEMAND)).unwrap();
    od.verify(&key(), 64000).unwrap();
    assert_eq!(od.name().unwrap(), "/omni_od_7_42");
}

#[test]
fn wire_golden_envelopes_round_trip() {
    for (golden, env) in goldens() {
        assert_eq!(env.encode().unwrap(), hex(golden), "{}", env.event.kind());
        assert_eq!(WireEnvelope::decode(&hex(golden)).unwrap(), env);
    }
}

#[test]
fn wire_golden_slot_header() {
    let snap = SlotHeaderSnapshot {
        state: SlotState::Published,
        reader_count: 1,
        expected_readers: 2,
        flags: PixelLayout::Rgb24,
        slot_monotonic_id: 0x1122_3344_5566_7788,
    };
    assert_eq!(snap.encode().to_vec(), hex(SLOT));
}

#[test]
fn wire_rejects_header_mismatches() {
    let good = hex(SUBMIT_V2);
    let mut bad = good.clone();
    bad[0] ^= 1;
    assert!(matches!(
        WireEnvelope::decode(&bad),
        Err(WireError::BadMagic(_))
    ));
    for version in [0u16, 3, 0xffff] {
        let mut bad = good.clone();
        bad[4..6].copy_from_slice(&version.to_le_bytes());
        assert_eq!(
            WireEnvelope::decode(&bad),
            Err(WireError::UnsupportedVersion(version))
        );
    }
    let mut bad = good.clone();
    bad[6] = 7;
    assert!(matches!(
        WireEnvelope::decode(&bad),
        Err(WireError::FieldCount {
            expected: 8,
            actual: 7,
            ..
        })
    ));
    let mut bad = good.clone();
    bad[8..16].copy_from_slice(&SCHEMA_HASH_V1.to_le_bytes());
    assert!(matches!(
        WireEnvelope::decode(&bad),
        Err(WireError::SchemaHash { .. })
    ));
    let mut downgraded = hex(CANCEL_V1);
    downgraded[4] = 2;
    downgraded[6] = 8;
    downgraded[8..16].copy_from_slice(&SCHEMA_HASH_V2.to_le_bytes());
    assert!(WireEnvelope::decode(&downgraded).is_err());
}

#[test]
fn wire_rejects_truncation_and_trailing_bytes() {
    for (golden, _) in goldens() {
        let bytes = hex(golden);
        for cut in 0..bytes.len() {
            assert!(WireEnvelope::decode(&bytes[..cut]).is_err(), "cut {cut}");
        }
        let mut long = bytes.clone();
        long.push(0);
        assert!(matches!(
            WireEnvelope::decode(&long),
            Err(WireError::Trailing { .. })
        ));
    }
}

#[test]
fn wire_rejects_bad_payload_codes() {
    let ack = hex(ACK_V2);
    let kind_at = ack.len() - 9;
    for kind in [0u8, 6, 0xff] {
        let mut bad = ack.clone();
        bad[kind_at] = kind;
        assert!(matches!(
            WireEnvelope::decode(&bad),
            Err(WireError::UnknownCode {
                field: "event kind",
                ..
            })
        ));
    }
    let cancel = hex(CANCEL_V1);
    for reason in [0u8, 5] {
        let mut bad = cancel.clone();
        *bad.last_mut().unwrap() = reason;
        assert!(WireEnvelope::decode(&bad).is_err());
    }
    let mut v1_resume = hex(CANCEL_V1);
    let at = v1_resume.len() - 2;
    v1_resume[at] = 5;
    assert!(WireEnvelope::decode(&v1_resume).is_err());

    let chunk = hex(CHUNK_V2);
    let flags_at = chunk.iter().position(|&b| b == 0x83).unwrap() + 4 + 1 + 8;
    let mut bad = chunk.clone();
    bad[flags_at] = 0x03;
    assert!(matches!(
        WireEnvelope::decode(&bad),
        Err(WireError::Invalid {
            field: "chunk flags",
            ..
        })
    ));
    let tag_at = chunk.len() - 113;
    let mut bad = chunk.clone();
    bad[tag_at] = 3;
    assert!(matches!(
        WireEnvelope::decode(&bad),
        Err(WireError::UnknownCode {
            field: "tensor ref tag",
            ..
        })
    ));
}

#[test]
fn wire_rejects_invalid_envelopes_on_encode() {
    let ok = envelope(
        ProtoVersion::V2,
        "r",
        0,
        1,
        ControlEvent::Ack { next_seq: 0 },
    );
    assert!(ok.encode().is_ok());
    let long = "x".repeat(257);
    for req in ["", "   ", long.as_str()] {
        let env = WireEnvelope {
            req_id: req.to_owned(),
            ..ok.clone()
        };
        assert!(env.encode().is_err());
    }
    let v1_epoch = WireEnvelope {
        proto_ver: ProtoVersion::V1,
        ..ok.clone()
    };
    assert!(v1_epoch.encode().is_err());
    let v1_resume = envelope(
        ProtoVersion::V1,
        "r",
        0,
        0,
        ControlEvent::Resume {
            prev_epoch: 0,
            next_seq: 0,
        },
    );
    assert!(v1_resume.encode().is_err());
    let stale_resume = envelope(
        ProtoVersion::V2,
        "r",
        0,
        4,
        ControlEvent::Resume {
            prev_epoch: 4,
            next_seq: 0,
        },
    );
    assert!(stale_resume.encode().is_err());
    let many = envelope(
        ProtoVersion::V2,
        "r",
        0,
        0,
        ControlEvent::Submit {
            params: vec![],
            refs: vec![TensorRef::Pool(pool_handle()); MAX_REFS + 1],
        },
    );
    assert!(matches!(
        many.encode(),
        Err(WireError::Limit { field: "refs", .. })
    ));
    let huge = envelope(
        ProtoVersion::V2,
        "r",
        0,
        0,
        ControlEvent::Chunk {
            seq: 0,
            last: false,
            inline: vec![0; MAX_PAYLOAD_BYTES],
            refs: vec![],
        },
    );
    assert!(huge.encode().is_err());
}

#[test]
fn wire_rejects_oversized_declared_lengths() {
    let ack = hex(ACK_V2);
    let mut bad = ack.clone();
    let len_at = ack.len() - 13;
    bad[len_at..len_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        WireEnvelope::decode(&bad),
        Err(WireError::Limit {
            field: "payload bytes",
            ..
        })
    ));
    let mut bad = ack.clone();
    bad[16..18].copy_from_slice(&300u16.to_le_bytes());
    assert!(matches!(
        WireEnvelope::decode(&bad),
        Err(WireError::Limit {
            field: "req_id bytes",
            ..
        })
    ));
    let mut bad = ack;
    bad[18] = 0xff;
    assert!(matches!(
        WireEnvelope::decode(&bad),
        Err(WireError::Invalid {
            field: "req_id",
            ..
        })
    ));
}

#[test]
fn wire_handles_in_envelope_still_need_verification() {
    let mut frame = hex(SUBMIT_V2);
    let tag_at = frame.len() - 24;
    frame[tag_at] ^= 0xff;
    let env = WireEnvelope::decode(&frame).unwrap();
    let ControlEvent::Submit { refs, .. } = env.event else {
        panic!("submit expected");
    };
    let TensorRef::Pool(h) = &refs[0] else {
        panic!("pool ref expected");
    };
    assert_eq!(h.verify(&key(), &bounds()), Err(WireError::Authentication));
}

#[test]
fn wire_session_key_rules() {
    assert!(SessionKey::from_bytes(&[1; 31]).is_err());
    assert!(SessionKey::from_bytes(&[0; 32]).is_err());
    let k = SessionKey::from_bytes(&[1; 32]).unwrap();
    assert_eq!(format!("{k:?}"), "SessionKey(<redacted>)");
}

#[test]
fn wire_shm_name_rejects_nul_but_decodes_padding() {
    let golden = OnDemandShmHandle::decode(&hex(ON_DEMAND)).unwrap();
    assert_eq!(golden.name().unwrap(), "/omni_od_7_42");
    assert_eq!(pack_shm_name("/omni_od_7_42").unwrap(), golden.shm_name);
    for bad in ["/omni_od_7_42\0", "/omni_od_7_42\0\0", "/omni\0od_7_42"] {
        assert!(
            matches!(
                pack_shm_name(bad),
                Err(WireError::Invalid {
                    field: "shm_name",
                    ..
                })
            ),
            "{bad:?}"
        );
    }
}
