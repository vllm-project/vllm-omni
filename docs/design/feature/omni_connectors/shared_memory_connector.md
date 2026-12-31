# SharedMemoryConnector

## When to Use

Best for single-node deployments where stages run on the same host. It is
auto-configured when no explicit connector is specified for an edge.

## How It Works

All payloads are serialized and stored in shared memory; the SHM segment name
is returned in metadata. The default Linux implementation uses `/dev/shm`.

## Configuration

```yaml
connectors:
  connector_of_shared_memory:
    name: SharedMemoryConnector
```

The optional `extra.atomic_chunk_shm` setting uses a private, deployment-scoped
directory under `/dev/shm` on Linux. Both ends must use the same option and
scope. The sender writes an anonymous tmpfs file with `O_TMPFILE`, then
uses `/proc/self/fd` to link it at the hashed chunk key. If the sender
dies before publication, the kernel reclaims the file when the last
descriptor closes. After publication the key is the only name. The
reader that unlinks the key consumes the open
file. Use this mode only for unique, single-consumer chunk keys. Cleanup
remains keyed by the original request and chunk IDs. Cancellation and reads
compete to unlink the same key. The Python backend logs a failed decode and
returns `None` without counting a successful read. The claimed chunk cannot
be retried.

Each connector holds a shared lock on its chunk directory for its lifetime.
Closing the last peer or starting a different deployment can retire that
directory only after acquiring an exclusive lock. This also reclaims
published but unread chunks left by a killed sender. The cleanup scans
only this user's locked scopes and leaves live peers and older unguarded
directories alone.

### Optional Rust backend

On Linux, [build the extension](https://github.com/vllm-project/vllm-omni/blob/main/rust/README.md#shared-memory-connector)
for the worker interpreter and add `shm_backend: rust` to the existing
connector's `extra` options.

```yaml
connectors:
  connector_of_shared_memory:
    name: SharedMemoryConnector
    extra:
      shm_backend: rust
```

The default `python` backend needs no extension. Build `_omni_connector`
from the same checkout as the workers. An explicit `rust` selection fails
at startup without the standard Linux connector and the matching ABI 3
entry points. To switch back, set `shm_backend: python` or remove the option.

The two backends can exchange the same serialized payloads. Keep the layout
and deployment scope the same at both ends. Python retains peer discovery,
wakeups and cleanup. In the default locked layout, Python
holds the file lock and manages `multiprocessing.shared_memory` creation,
replacement, close and unlink. Rust reopens the segment by name for byte I/O.
With `atomic_chunk_shm`, Rust publishes and claims files in the existing
scoped directory.

For worker-to-worker payloads, MRv2 uses Rust tensor hooks with the existing
MessagePack format. Torch prepares dense CPU tensors for packing. Restored
tensors have independent, writable storage. Direct connector callers keep
their existing serializer. An autoregressive worker commits merged fields
only after the Rust merge succeeds. A merge failure leaves the previous
fields intact and reports a permanent error for that request.

In either layout, a Rust read before the segment is available returns
`None`. Once the reader has unlinked the payload, a read or decode failure
raises `PermanentTransferError`. The worker sends the failure to the
scheduler for that request. A synchronous diffusion receiver still
broadcasts the missing payload and checks for the required inline fields.
A wakeup failure after successful Rust publication leaves the payload
available for polling.

If a locked Rust write fails, the connector removes the payload segment
but keeps the lock path so retries synchronize on the same file. Without
a retry, one empty lock file per failed key can remain after `close()`.
Once all users of the key have stopped, `cleanup(key)` can remove it.

Use a unique key per transfer and one consumer. Keep the producer alive
until consumption. Reusing a key while a previous read or cleanup can
still run can remove the new payload. In the locked layout, use processes
sharing a multiprocessing resource tracker. Independently started Python
processes can have separate trackers that unlink a segment on process exit.

### KV frames over native SHM

With `shm_backend: rust`, the KV manager uses the same compact header and
tensor order as the Python sender. Torch gathers the requested blocks and
truncates the token sequence on the source device. Python builds the JSON
header. Rust calls blocking `.cpu()` on the selected byte views, then packs
one immutable frame. The sender must keep the source tensors stable until
packing returns. The Python interpreter lock cannot fence device writers.

All frames are prepared before the first publication. Several destination
keys may share one immutable frame. Each physical key has one consumer.
The receiver validates tensor offsets, lengths, dtypes and shapes before
restoring independent writable CPU storage. The manager places tensors on
the requested device. A failed pack does not retry with a dictionary, and
a failed decode after consumption cannot retry the same key.

Python and Rust peers can exchange compact frames with matching SHM layouts.
The default Python path, device-buffer providers and pooled reads retain
their existing behavior. CPU tests cover single-rank transfers and codec
cases such as sliced tensors. They do not establish device performance or
validate an accelerator deployment.

## Notes

- Auto-mode uses SharedMemoryConnector if no connector is declared for an edge.
- An explicit SHM connector `stage_id` takes precedence. The transfer manager uses `omni_kv_config.stage_id` when present and falls back to the outer model or diffusion config's `stage_id` before computing the receive route.
- For synchronous diffusion payloads, only the rank selected by `is_data_transfer_rank()` initializes the configured SHM connector at runner startup. This publishes the receiving stage ID before the first `put()`. Other ranks keep lazy access to the connector.
- If connector creation or publication of the stage marker fails, the synchronous diffusion runner stops at startup with a stage-specific error. Check the preceding connector logs and the permissions on `/dev/shm`. Normal shutdown removes the receiver's marker.

---

## Design

### 1. Overview

`SharedMemoryConnector` is the default same-node connector in `vllm_omni/distributed/omni_connectors`. It is designed for stage-to-stage transfer when producer and consumer processes run on the same host and can access the same shared-memory segments.

The connector provides a unified `put()` / `get()` API for arbitrary Python objects while keeping the control plane lightweight:

- The payload is serialized by the connector.
- The serialized bytes are placed in shared memory.
- The queue/control plane only carries a small metadata handle.

This makes `SharedMemoryConnector` the simplest connector in the OmniConnector family and the default fallback when an edge does not explicitly configure another backend.

### 2. Relationship with the OmniConnector System

`SharedMemoryConnector` implements `OmniConnectorBase`, so it follows the same lifecycle and API contract as the other connectors:

- `put(from_stage, to_stage, put_key, data)`
- `get(from_stage, to_stage, get_key, metadata=None)`
- `cleanup(request_id)`
- `health()`
- `close()`

Within the larger system:

- `load_omni_transfer_config()` automatically fills missing edges with `SharedMemoryConnector`.
- Callers interact with the connector exclusively through the `put()` / `get()` / `cleanup()` contract — the connector does not require caller-specific logic.

Compared with the remote Mooncake-based connectors, `SharedMemoryConnector` is intentionally minimal and local-only.

### 3. Design Goals

The connector is built around the following goals:

- **Low-friction local transfer** for single-node multi-process pipelines.
- **Unified object semantics** for arbitrary Python payloads.
- **Small control-plane overhead** by passing only metadata through queues.
- **Zero external dependencies** beyond Python shared memory and the existing stage utilities.

It is not intended to provide cross-node transfer, RDMA, or raw tensor zero-copy semantics across processes.

### 4. Core Design

#### 4.1 Serialization Model

`SharedMemoryConnector.put` uses the serializer bound to that instance.

```python
size = self._serde.serialize_into(data, buffer)
```

This keeps the connector behavior consistent with the rest of the connector stack:

- producer code does not need connector-specific serialization logic
- consumer code always receives the original object after deserialization
- the connector can reuse the same serializer used by other backends

#### 4.2 Shared Memory as the Data Plane

The actual data plane is a shared-memory segment created by:

- `shm_write_bytes(...)`
- `shm_read_bytes(...)`

The connector stores a small metadata object such as:

```python
{
    "shm": {"name": ..., "size": ...},
    "size": ...
}
```

This metadata is passed over the control plane and allows the downstream stage to locate the shared-memory segment.

#### 4.3 Locking Model

To avoid races between the producer and consumer, the connector uses a lock file per request. The default Linux path is:

```text
/dev/shm/shm_{put_key}_lockfile.lock
```

Locking is done with `fcntl.flock`:

- producer uses `LOCK_EX`
- consumer uses `LOCK_EX`

Both sides acquire an exclusive lock. This ensures that the shared-memory segment is not read while it is still being written and makes the handoff safer in a multi-process environment.

### 5. Put / Get Flow

#### 5.1 Producer Flow: `put()`

The producer-side flow is:

1. Serialize the input object to bytes.
2. Compute the payload size.
3. Acquire the per-request lock file.
4. Write the bytes into shared memory.
5. Return lightweight metadata to the caller.

The returned tuple is:

```python
(success, serialized_size, metadata)
```

where `metadata` contains the shared-memory handle needed by the consumer.

#### 5.2 Consumer Flow: `get(metadata=...)`

The primary consumer path is metadata-driven:

1. Extract the shared-memory handle from `metadata`.
2. Acquire the exclusive lock.
3. Read the raw bytes from shared memory.
4. Deserialize the bytes back into the original Python object.
5. Remove the lock file if it still exists.

This is the path used by the current stage-to-stage connector flow.

#### 5.3 Key-Based Reads: `get(metadata=None)`

Streaming receivers can address a chunk by key without its storage metadata:

1. Acquire the segment's nonblocking exclusive lock.
2. Open and read the segment after the writer has sized and populated it.
3. Deserialize the bytes and return the object.

If the writer holds the lock or the segment is absent, the call returns `None`
so the receiver can retry later.

### 6. Key Implementation Characteristics

#### 6.1 All Payloads Use Shared Memory

`put()` writes every serialized payload to shared memory. The connector has no
inline-payload path or size threshold.

#### 6.2 Per-Key Cleanup

A successful read normally unlinks the segment. If the receiver never reads
it, `cleanup(key)` attempts to unlink the unconsumed segment for the exact
key passed to `put()`.

#### 6.3 Normal Shutdown

`close()` cleans up pending keys, removes this connector's visibility marker,
and releases its wakeup resources. A sender can still see the stage while
another connector for that stage has a marker in the same scope.

### 7. Data Flow in the Pipeline

The typical flow with `SharedMemoryConnector` is:

```mermaid
sequenceDiagram
    participant SenderStage
    participant SharedMemoryConnector
    participant QueueOrControlPlane
    participant ReceiverStage

    SenderStage->>SharedMemoryConnector: put(from_stage, to_stage, put_key, data)
    SharedMemoryConnector->>SharedMemoryConnector: serialize object
    SharedMemoryConnector->>SharedMemoryConnector: write bytes to shared memory
    SharedMemoryConnector-->>SenderStage: metadata {shm, size}
    SenderStage->>QueueOrControlPlane: forward connector metadata
    QueueOrControlPlane->>ReceiverStage: task + connector metadata
    ReceiverStage->>SharedMemoryConnector: get(from_stage, to_stage, get_key, metadata)
    SharedMemoryConnector->>SharedMemoryConnector: read bytes from shared memory
    SharedMemoryConnector->>SharedMemoryConnector: deserialize object
    SharedMemoryConnector-->>ReceiverStage: (data, size)
```

This is a classic split-control-plane / data-plane design, but constrained to a single host.

### 8. Strengths and Trade-offs

#### Strengths

- Very simple deployment model.
- No external service dependency.
- Fits naturally into the existing queue-driven orchestration flow.
- Good default for local multi-process pipelines.

#### Trade-offs

- Same-node only.
- Full object serialization and deserialization are still required.
- Resource cleanup depends on the normal consumer path.
- Shared memory capacity is limited by host configuration.

### 9. Summary

`SharedMemoryConnector` is the baseline local transport for the OmniConnector system. Its design is intentionally straightforward:

- serialize object
- place bytes in shared memory
- pass metadata through the control plane
- deserialize on the receiving side

It plays two important roles in vLLM-Omni:

1. It is the simplest production-ready connector for same-node stage pipelines.
2. It serves as the automatic fallback connector when no explicit edge transport is configured.

Although the current implementation is deliberately minimal, it provides the foundation for reliable local connector semantics and keeps the stage communication model uniform across the system.
