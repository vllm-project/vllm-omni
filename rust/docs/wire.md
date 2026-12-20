# Experimental wire envelope and SHM descriptors

This page specifies the byte layouts implemented by
[`omni_wire_schema::wire`](../rust-common/crates/omni-wire-schema/src/wire.rs)
and exposed to Python as `wire_*` functions in `_omni_control`.
It follows the public layout in [RFC #12344](https://github.com/vllm-project/vllm-omni/issues/12344).
Where the RFC leaves an encoding open, this page defines it.

> **Experimental and not upstream compatible.** No production transport uses this
> format. Connectors, queues and the Python Coordinator JSON frames are unchanged.
> Codes, labels and limits may change without a version bump until upstream adopts a format.

All integers are little-endian. Every decoder rejects truncated input, trailing bytes,
unknown codes and non-zero reserved bytes or bits.

## Envelope

`WireEnvelope { magic, proto_ver, field_count, schema_hash, req_id, stage_id, epoch, payload }`

| Field | Encoding | Rule |
| --- | --- | --- |
| `magic` | `u32` | `0x574E4D4F` (bytes `OMNW`) |
| `proto_ver` | `u16` | `1` (previous) or `2` (current). Anything else is rejected |
| `field_count` | `u16` | `7` for version 1, `8` for version 2 |
| `schema_hash` | `u64` | Must equal the hash of the descriptor for `proto_ver` |
| `req_id` | `u16` length + UTF-8 | 1 to 256 bytes with at least one non-whitespace character |
| `stage_id` | `u32` | Any value |
| `epoch` | `u64` | Version 2 only. Version 1 omits the field and decodes as `0` |
| `payload` | `u32` length + bytes | At most 131072 bytes. Contains one control event |

The 16-byte fixed header is `magic`, `proto_ver`, `field_count` and `schema_hash`.
`field_count` counts the logical envelope fields, including the header.

Version 1 is the turn-based envelope. Version 2 adds `epoch` and the `Resume`
event for full-duplex sessions. A decoder accepts exactly these two versions, each
with its own field count and schema hash. Encoders choose the version explicitly.
A version 1 envelope with a non-zero epoch or a `Resume` event is rejected.

### Schema hash

`schema_hash` is the first eight bytes of SHA-256 over the ASCII descriptor below,
read as a little-endian `u64`. Each descriptor is a single line without a trailing newline.

| Version | Descriptor | Hash |
| --- | --- | --- |
| 1 | `omni-wire/1;magic:u32;proto_ver:u16;field_count:u16;schema_hash:u64;req_id:str16;stage_id:u32;payload:bytes32;events:submit=1,cancel=2,chunk=3,ack=4;refs:shm96=1,ondemand112=2` | `0x62bb4dbe326527e9` |
| 2 | `omni-wire/2;magic:u32;proto_ver:u16;field_count:u16;schema_hash:u64;req_id:str16;stage_id:u32;epoch:u64;payload:bytes32;events:submit=1,cancel=2,chunk=3,ack=4,resume=5;refs:shm96=1,ondemand112=2` | `0xb6524e41bbfaaa02` |

### Control events

The payload starts with a `u8` kind. The event must consume the whole payload.

| Kind | Event | Body after the kind byte |
| --- | --- | --- |
| 1 | `Submit` | `params`: `u32` length + bytes (at most 65536), then refs |
| 2 | `Cancel` | `reason`: `u8` |
| 3 | `Chunk` | `seq`: `u64`, `flags`: `u8`, `inline`: `u32` length + bytes (at most 65536), then refs |
| 4 | `Ack` | `next_seq`: `u64` |
| 5 | `Resume` | `prev_epoch`: `u64`, `next_seq`: `u64`. Version 2 only |

- `params` is opaque to the wire layer. Python owns its serialization.
- Cancel reasons are `1` client, `2` timeout, `3` error and `4` superseded (a newer duplex turn replaced this one).
- `Chunk.seq` starts at zero within an epoch. Flag bit 0 marks the last chunk. Other bits must be zero.
- `Ack` is cumulative. Every chunk below `next_seq` has been received.
- `Resume` continues the stream in the envelope `epoch` from `next_seq`.
  `prev_epoch` must be lower than the envelope `epoch`.

Refs are a `u16` count (at most 64) followed by entries. Each entry is a `u8` tag and a
fixed handle: tag `1` is a 96-byte `ShmTensorHandle` and tag `2` is a 112-byte
`OnDemandShmHandle`. Envelope decoding checks only handle structure. A consumer must
verify each handle's tag and bounds with the session key before using it.
The envelope itself is not authenticated.

## Fixed pool handle (96 bytes)

| Offset | Field | Type | Rule |
| --- | --- | --- | --- |
| 0 | `offset` | `u64` | `offset + nbytes` must not overflow and must be at most `pool_size` |
| 8 | `nbytes` | `u64` | Must equal `itemsize * product(shape[..ndim])` (checked) |
| 16 | `monotonic_id` | `u64` | Non-zero. The pool owner compares it with the slot header |
| 24 | `shape` | `[u64; 6]` | Entries at and after `ndim` must be zero |
| 72 | `hmac_tag` | `[u8; 16]` | HMAC-SHA256-128 |
| 88 | `pool_id` | `u16` | Must equal the handshake pool ID |
| 90 | `generation` | `u16` | Must equal the current pool generation |
| 92 | `slot_id` | `u16` | Must be below `slot_count` |
| 94 | `dtype` | `u8` | See the dtype table |
| 95 | `ndim` | `u8` | At most 6. `0` is a scalar |

`pool_size`, `slot_count`, `pool_id` and `generation` come from the handshake as
`PoolBounds`. A handle from an earlier generation is rejected, which invalidates
every outstanding handle in that pool after a stalled-slot rotation.

## On-demand descriptor (112 bytes)

The RFC lists fields without offsets. This encoding packs them in RFC order.

| Offset | Field | Type | Rule |
| --- | --- | --- | --- |
| 0 | `shm_name` | `[u8; 30]` | `/` then 1 to 29 bytes of `[A-Za-z0-9._-]`, NUL-padded. Bytes after the first NUL must be zero |
| 30 | `nbytes` | `u64` | Non-zero, exactly `itemsize * numel`, at most the caller's `max_nbytes` |
| 38 | `monotonic_id` | `u64` | Non-zero |
| 46 | `shape` | `[u64; 6]` | Same rule as the pool handle |
| 94 | `dtype` | `u8` | See the dtype table |
| 95 | `ndim` | `u8` | At most 6 |
| 96 | `hmac_tag` | `[u8; 16]` | HMAC-SHA256-128 |

This module performs no segment I/O. The RFC requires the reader to unlink the
segment immediately after `shm_open`. That makes each descriptor single-use, so a
replayed one fails to open. This code does not track used IDs.

## Authentication

The tag is HMAC-SHA256 truncated to its first 16 bytes, from the `hmac` and `sha2`
crates. Verification is constant time. The 32-byte session key is supplied by the
caller. This code does not generate, derive or read keys from the environment.
The all-zero key is rejected.

| Handle | MAC input |
| --- | --- |
| Pool | `omni-wire/shm-handle/1` + bytes `[0, 72)` + bytes `[88, 96)` |
| On-demand | `omni-wire/on-demand-handle/1` + bytes `[0, 96)` |

Labels are ASCII without a terminator. The tag binds every metadata byte, but not
the request, stage or epoch of the envelope that carries it. Verification checks
structure, then the tag, then pool bounds or the size limit.

## Slot header (64 bytes)

| Offset | Field | Type | Rule |
| --- | --- | --- | --- |
| 0 | `state` | `u32` | `0` Free, `1` Writing, `2` Published, `3` Stalled |
| 4 | `reader_count` | `u32` | Reader count for the current publication |
| 8 | `expected_readers` | `u32` | At least 1 when published |
| 12 | `flags` | `u32` | Low byte: `0` none, `1` RGB24, `2` YUV420p. Other bits zero |
| 16 | `slot_monotonic_id` | `u64` | Increases on every publication of the slot |
| 24 | `_reserved` | `[u8; 40]` | Zero |

This module defines only the byte layout. `SlotHeaderSnapshot` encodes and
decodes header copies, rejecting unknown codes and non-zero reserved bytes.
It does not map, lock or transition headers in shared memory. Slot ownership,
publication, release and reclamation belong to the SHM pool owner.

Python can encode and decode header copies with `wire_encode_slot_header` and
`wire_decode_slot_header`.

## Dtypes

Code `0` is invalid so that zeroed memory is rejected.

| Code | Name | Bytes | Code | Name | Bytes |
| --- | --- | --- | --- | --- | --- |
| 1 | `bool` | 1 | 10 | `float64` | 8 |
| 2 | `uint8` | 1 | 11 | `complex64` | 8 |
| 3 | `int8` | 1 | 12 | `complex128` | 16 |
| 4 | `int16` | 2 | 13 | `float8_e4m3fn` | 1 |
| 5 | `int32` | 4 | 14 | `float8_e5m2` | 1 |
| 6 | `int64` | 8 | 15 | `uint16` | 2 |
| 7 | `float16` | 2 | 16 | `uint32` | 4 |
| 8 | `bfloat16` | 2 | 17 | `uint64` | 8 |
| 9 | `float32` | 4 | | | |

Names match PyTorch dtype names without the `torch.` prefix. `bfloat16` data is
carried by reference, so its bit pattern is never converted.

## Python API

| Function | Result |
| --- | --- |
| `wire_schema_hash(proto_ver)` | Schema hash for version 1 or 2 |
| `wire_sign_shm_handle(key, *, offset, nbytes, monotonic_id, shape, dtype, pool_id, generation, slot_id, pool_size, slot_count)` | Validated, signed 96 bytes |
| `wire_verify_shm_handle(key, data, *, pool_id, generation, pool_size, slot_count)` | Field dict |
| `wire_sign_on_demand_handle(key, *, shm_name, nbytes, monotonic_id, shape, dtype, max_nbytes)` | Validated, signed 112 bytes |
| `wire_verify_on_demand_handle(key, data, *, max_nbytes)` | Field dict |
| `wire_encode_envelope(req_id, stage_id, epoch, event, *, proto_ver=2)` | One frame |
| `wire_decode_envelope(data)` | Dict with `proto_ver`, `req_id`, `stage_id`, `epoch` and `event` |
| `wire_encode_slot_header(*, state, reader_count, expected_readers, pixel_layout, slot_monotonic_id)` | 64 bytes |
| `wire_decode_slot_header(data)` | Field dict |

Events are dicts with a `kind` key and exactly the body fields above:
`submit` (`params`, `refs`), `cancel` (`reason`), `chunk` (`seq`, `last`, `inline`, `refs`),
`ack` (`next_seq`) and `resume` (`prev_epoch`, `next_seq`). Refs are raw handle
bytes. Their kind follows from the length. Failures raise `WireError`, a `ValueError`
subclass. A tag mismatch raises its subclass `WireAuthenticationError`.

## Limits

| Limit | Value |
| --- | --- |
| `req_id` | 256 bytes |
| `params` | 65536 bytes |
| `inline` | 65536 bytes |
| Refs per event | 64 |
| Payload | 131072 bytes |
| Tensor rank | 6 |
| SHM name | 30 bytes including the leading `/` |

## Verification

Golden vectors were generated independently with Python `struct`, `hashlib` and `hmac`.

- `cargo test -p omni-wire-schema wire` runs unit tests and
  [`tests/wire_golden.rs`](../rust-common/crates/omni-wire-schema/tests/wire_golden.rs).
- [`python/tests/test_wire.py`](../python/tests/test_wire.py) compares the native module
  with an independent `struct` and `hmac` model and the same vectors.
