# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ctypes
import os
import queue
import socket
import threading
import time as _time_mod
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import msgspec
import torch
import zmq

from ..utils.logging import get_connector_logger
from ..utils.memory_pool import BufferAllocator, ManagedBuffer
from ..utils.serialization import OmniSerializer
from .base import OmniConnectorBase

logger = get_connector_logger(__name__)

try:
    from mooncake.engine import TransferEngine
except ImportError:
    TransferEngine = None

# Stale buffer TTL: buffers older than this are automatically reclaimed
# to prevent memory leaks when receiver crashes or gives up.
_BUFFER_TTL_SECONDS = 300  # 5 minutes
_BASE_TRANSFER_TIMEOUT_MS = 30_000
_TRANSFER_TIMEOUT_STEP_BYTES = 100 * 1024 * 1024
_TRANSFER_TIMEOUT_PER_STEP_MS = 5_000

# ZMQ Message constants
TRANS_DONE = b"trans_done"
TRANS_ERROR = b"trans_error"
TRANS_REJECTED = b"trans_rejected"
QUERY_INFO = b"query_info"
INFO_NOT_FOUND = b"info_not_found"
L3_PULL_REQ = b"l3_pull_req"

# CUDA Runtime constants (driver_types.h) for GPUDirect RDMA write flushing
_CUDA_SUCCESS = 0
_CUDA_ERROR_NOT_SUPPORTED = 801
_CUDA_DEV_ATTR_GPUDIRECT_RDMA_FLUSH_WRITES_OPTIONS = 117
_CUDA_DEV_ATTR_GPUDIRECT_RDMA_WRITES_ORDERING = 118
_CUDA_FLUSH_GPUDIRECT_RDMA_WRITES_OPTION_HOST = 1 << 0
_CUDA_GPUDIRECT_RDMA_WRITES_ORDERING_OWNER = 100
_CUDA_FLUSH_GPUDIRECT_RDMA_WRITES_TARGET_CURRENT_DEVICE = 0
_CUDA_FLUSH_GPUDIRECT_RDMA_WRITES_TO_OWNER = 100

# Mooncake v0.3.14 ScatterTransferCompletionStatus values
_SCATTER_STATUS_COMPLETED = 0
_SCATTER_STATUS_FAILED_DRAINED = -1
_SCATTER_STATUS_COMPLETION_UNKNOWN = -2

_GPUDIRECT_FLUSH_LOCK = threading.Lock()
_GPUDIRECT_FLUSH_CACHE: dict[int, tuple[Any, Any] | None] = {}
_CUDART_LIB_CACHE: list[Any] = []
_PROCESS_QUARANTINE_LOCK = threading.Lock()
_PROCESS_QUARANTINED_DMA: list[Any] = []


def _load_cudart() -> Any | None:
    """Locate the loaded CUDA runtime library via ctypes (cached)."""
    if _CUDART_LIB_CACHE:
        return _CUDART_LIB_CACHE[0]
    for lib_name in (None, "libcudart.so", "libcudart.so.13", "libcudart.so.12"):
        try:
            lib = ctypes.CDLL(lib_name)
        except (OSError, TypeError):
            continue
        if hasattr(lib, "cudaDeviceFlushGPUDirectRDMAWrites"):
            _CUDART_LIB_CACHE.append(lib)
            return lib
    _CUDART_LIB_CACHE.append(None)
    return None


def _probe_gpudirect_rdma_flush(device_idx: int) -> tuple[Any, Any] | None:
    """Probe and cache whether ``cudaDeviceFlushGPUDirectRDMAWrites`` is needed and supported."""
    with _GPUDIRECT_FLUSH_LOCK:
        if device_idx in _GPUDIRECT_FLUSH_CACHE:
            return _GPUDIRECT_FLUSH_CACHE[device_idx]

        lib = _load_cudart()
        result: tuple[Any, Any] | None = None
        if lib is not None:
            flush_fn = getattr(lib, "cudaDeviceFlushGPUDirectRDMAWrites", None)
            get_attr_fn = getattr(lib, "cudaDeviceGetAttribute", None)
            supported = flush_fn is not None
            needs_flush = True
            if supported and get_attr_fn is not None:
                if hasattr(get_attr_fn, "argtypes"):
                    get_attr_fn.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
                    get_attr_fn.restype = ctypes.c_int
                ordering = ctypes.c_int(0)
                if (
                    int(get_attr_fn(ctypes.byref(ordering), _CUDA_DEV_ATTR_GPUDIRECT_RDMA_WRITES_ORDERING, device_idx))
                    == _CUDA_SUCCESS
                    and ordering.value >= _CUDA_GPUDIRECT_RDMA_WRITES_ORDERING_OWNER
                ):
                    needs_flush = False
                flush_opts = ctypes.c_int(0)
                if (
                    needs_flush
                    and int(
                        get_attr_fn(
                            ctypes.byref(flush_opts),
                            _CUDA_DEV_ATTR_GPUDIRECT_RDMA_FLUSH_WRITES_OPTIONS,
                            device_idx,
                        )
                    )
                    == _CUDA_SUCCESS
                    and (flush_opts.value & _CUDA_FLUSH_GPUDIRECT_RDMA_WRITES_OPTION_HOST) == 0
                ):
                    supported = False
            if supported and needs_flush and flush_fn is not None:
                if hasattr(flush_fn, "argtypes"):
                    flush_fn.argtypes = [ctypes.c_int, ctypes.c_int]
                    flush_fn.restype = ctypes.c_int
                result = (lib, flush_fn)

        _GPUDIRECT_FLUSH_CACHE[device_idx] = result
        return result


def _scatter_status_code(status: Any) -> int:
    """Normalize Mooncake ScatterTransferCompletionStatus enum or int to int code."""
    return int(getattr(status, "value", status))


def _get_scatter_write_fn(engine: Any) -> Any | None:
    """Return ``engine.submit_scatter_write`` only when genuinely defined on the engine."""
    if engine is None:
        return None
    if "submit_scatter_write" in getattr(engine, "__dict__", ()):
        fn = engine.__dict__["submit_scatter_write"]
        return fn if callable(fn) else None
    if hasattr(type(engine), "submit_scatter_write"):
        fn = getattr(engine, "submit_scatter_write", None)
        return fn if callable(fn) else None
    return None


@dataclass
class QueryRequest:
    """Request to query metadata for a specific key."""

    request_id: str


@dataclass
class QueryResponse:
    """Response containing metadata for a request."""

    request_id: str
    data_size: int
    is_fast_path: bool
    rdma_frame: bytes | None = None


@dataclass
class L3PullRequest:
    """Request for a Rust L3 control-plane pull."""

    remote_hostname: str
    remote_port: int
    request_id: str
    pool_id: bytes
    slot: int
    generation: int
    reader_id: int
    dst_addr: int
    length: int
    dst_addrs: list[int] | None = None
    lengths: list[int] | None = None


@dataclass
class _PendingScatterTicket:
    """In-flight Mooncake scatter-write ticket polled non-blockingly by the listener loop."""

    ticket: Any
    identity: bytes
    request_id: str
    slot: int
    generation: int
    reader_id: int
    deadline: float


class _SlabManagedBuffer(ManagedBuffer):
    """Zero-copy RX slab buffer returned to RustRemoteSlab on release."""

    def __init__(
        self,
        slab: Any,
        slot: int,
        generation: int,
        offset: int,
        size: int,
        pool_tensor: torch.Tensor,
        on_defer_release: Any = None,
    ):
        super().__init__(None, offset, size, pool_tensor)
        self._slab, self._slot, self._generation = slab, slot, generation
        self._on_defer_release = on_defer_release

    def release(self, *, immediate: bool = False) -> None:
        if not self._released:
            self._released = True
            if not immediate and getattr(self.pool_tensor, "is_cuda", False) and self._on_defer_release is not None:
                event = torch.cuda.Event(enable_timing=False)
                event.record(torch.cuda.current_stream(self.pool_tensor.device))
                self._on_defer_release(self._slab, self._slot, self._generation, event)
            else:
                self._slab.abort_reserve(self._slot, self._generation)


@dataclass
class MooncakeAgentMetadata:
    """
    Metadata exchanged via ZMQ Handshake.
    """

    remote_hostname: str
    remote_port: int  # RDMA Port
    request_id: str
    dst_addrs: list[int]
    lengths: list[int]


class MooncakeTransferEngineConnector(OmniConnectorBase):
    """
    OmniConnector implementation using Mooncake Transfer Engine with a managed memory pool.
    Supports both CPU (Pinned) and GPU memory pools, and both RDMA and TCP protocols.
    Topology limitations (current implementation):
        Current design focuses on peer-to-peer communication between stages.
        - **1 sender → 1 receiver per key**: After a successful RDMA write the
          sender immediately cleans up the buffer, so only the
          first receiver to pull a given key will succeed.  Broadcast / multicast
          (1 sender → N receivers sharing the same data) is not yet supported.
        - **1 receiver → N senders**: Supported via partial metadata.  The
          manager constructs metadata with the target sender's
          ``source_host`` / ``source_port`` (computed from ``from_rank``)
          and passes it to ``get(metadata=...)``.  The connector detects
          that ``data_size`` is missing, queries the specified sender at
          the given address to fill it in, then performs the RDMA pull.
          This enables heterogeneous TP (sender TP > receiver TP) where a
          single receiver must pull KV shards from multiple sender ranks.

    Future work:
        - Support 1 sender → N receivers (e.g. reference-counted buffers, or
          explicit ``retain()`` / ``release()`` semantics so the buffer survives
          multiple pulls).
    """

    # RDMA connector copies raw bytes/tensor directly to the memory pool
    # without going through OmniSerializer, so the sender can use
    # to_gpu_tensor() / to_bytes() fast-paths.
    supports_raw_data: bool = True
    _use_rust_l3: bool = False
    _register_count: int = 0

    def __init__(self, config: dict[str, Any]):
        if TransferEngine is None:
            raise ImportError("Mooncake not available")

        self._closed = False
        self._bind_error: Exception | None = None  # fatal ZMQ bind error from listener thread

        # --- Early init of all teardown-related fields ---
        # If __init__ fails later (engine init, pool alloc, etc.), __del__ → close()
        # must not crash on missing attributes.  Safe defaults here ensure close()
        # can always run without AttributeError.
        self._stop_event = threading.Event()
        self._sender_executor: ThreadPoolExecutor | None = None
        self._listener_thread: threading.Thread | None = None
        self._listener_ready = threading.Event()
        self._local_buffers: dict[str, Any] = {}
        self._unread_chunks: dict[str, set[str]] = {}
        self._local_buffers_lock = threading.Lock()
        self._req_local = threading.local()
        self._worker_local = threading.local()
        self._last_ttl_check: float = _time_mod.monotonic()
        self._sender_endpoints: dict[int, tuple[str, int]] = {}
        self._in_flight_buffers: set[str] = set()
        self._register_count = 0
        self._tx_slab = self._rx_slab = self._tx_pool = self._rx_pool = self._decode_rdma_frame = None
        self._rx_pool_separate = False
        self._rx_init_lock = threading.Lock()
        self._rx_pending_releases: deque[tuple[Any, int, int, Any]] = deque()
        self._rx_pending_lock = threading.Lock()
        self._base_rx_quarantined_buffers: list[Any] = []
        self._base_rx_quarantine_lock = threading.Lock()
        self._copy_streams: dict[torch.device, torch.cuda.Stream] = {}
        self._copy_stream_lock = threading.Lock()
        self._copy_stream: torch.cuda.Stream | None = None
        self._l3_pending_tickets: queue.Queue[_PendingScatterTicket] = queue.Queue()
        self._l3_listener_active = False
        self._l3_quarantined_tickets: list[Any] = []
        self._l3_entries: dict[str, tuple[int, int, bytes, int, int, bool, str, int]] = {}
        self._l3_req_index: dict[str, list[tuple[str, int, int, int]]] = {}
        self._l3_aborted: set[str] = set()
        self._l3_aborted_order: deque[str] = deque()

        self._metrics = {
            "puts": 0,
            "gets": 0,
            "bytes_transferred": 0,
            "errors": 0,
            "timeouts": 0,
            "base_rx_quarantined": 0,
            "rust_l3_puts": 0,
            "rust_l3_pulls": 0,
            "rust_l3_acks": 0,
            "rust_l3_cancelled_pending": 0,
            "rust_l3_quarantined": 0,
            "rust_l3_rx_quarantined": 0,
            "rust_l3_scatter_submissions": 0,
        }

        self.config = config
        extra_cfg = config.get("extra") if isinstance(config.get("extra"), dict) else {}

        def _opt(name: str, default: Any) -> Any:
            return config.get(name, extra_cfg.get(name, default))

        self._use_rust_l3 = bool(_opt("rust_l3_control_plane", False))
        self._l3_expected_readers = int(_opt("expected_readers", 1))
        self._l3_reader_id = int(_opt("reader_id", 0))
        self._l3_num_slots = int(_opt("rust_l3_num_slots", 16))
        raw_slot_bytes = _opt("rust_l3_slot_bytes", None)
        self._l3_slot_bytes = 0 if raw_slot_bytes is None else int(raw_slot_bytes)
        self._l3_tombstone_cap = int(_opt("rust_l3_tombstone_capacity", 4096))
        self._l3_transfer_timeout_ms = int(_opt("rust_l3_transfer_timeout_ms", _BASE_TRANSFER_TIMEOUT_MS))
        self._l3_prealloc_rx = bool(_opt("rust_l3_prealloc_rx", False))
        self._l3_use_scatter_ticket = bool(_opt("rust_l3_use_scatter_ticket", True))
        if self._use_rust_l3 and (
            not (1 <= self._l3_expected_readers <= 8 and 0 <= self._l3_reader_id < 8 and self._l3_num_slots >= 1)
            or (raw_slot_bytes is not None and self._l3_slot_bytes <= 0)
        ):
            raise ValueError("Invalid rust_l3_control_plane configuration")
        self.stage_id = config.get("stage_id", -1)
        host_config = config.get("host")
        host_value = "auto" if host_config is None else str(host_config)
        # Default sender/receiver bootstrap to a routable local IP so the
        # advertised endpoint matches the interface Mooncake binds.
        if host_value.lower() == "auto" or host_value in {"", "*", "0.0.0.0", "::"}:
            self.host = self._get_local_ip()
            logger.info(f"Auto-detected local IP for RDMA: {self.host}")
        else:
            self.host = host_value
        self.zmq_port = config.get("zmq_port", 50051)
        self.protocol = config.get("protocol", "rdma")

        # --- RDMA Device Configuration ---
        # Specify device names to filter (comma-separated), or empty for all devices.
        # Example: "mlx5_0,mlx5_1" to use only specific NICs.
        # This is important for environments with mixed InfiniBand/RoCE NICs.
        self.device_name = config.get("device_name", "")
        if not self.device_name:
            env_device = os.environ.get("RDMA_DEVICE_NAME", "")
            if env_device:
                self.device_name = env_device
                logger.info(f"Using RDMA_DEVICE_NAME from env: {self.device_name}")

        # --- Memory Pool Configuration ---
        self.pool_size = config.get("memory_pool_size", 1024**3)  # Default 1GB
        self.pool_device = config.get("memory_pool_device", "cpu")
        self.buffer_ttl_seconds = float(config.get("buffer_ttl_seconds", _BUFFER_TTL_SECONDS))
        self._l3_lease_ttl_s = float(_opt("rust_l3_lease_ttl_s", self.buffer_ttl_seconds))
        if self._use_rust_l3:
            raw_sb = self._l3_slot_bytes or (self.pool_size // self._l3_num_slots)
            self._l3_slot_bytes = max(4096, ((raw_sb + 4095) // 4096) * 4096)
            self.pool_size = self._l3_slot_bytes * self._l3_num_slots

        # --- Sender Configuration (for receiver to query without metadata) ---
        # When receiver doesn't have metadata, it uses these to connect to sender
        self.sender_host = config.get("sender_host", None)
        self.sender_zmq_port = config.get("sender_zmq_port", None)

        # --- Role ---
        # "sender": bind ZMQ listener, accept put() calls.
        # "receiver": skip ZMQ bind, only accept get() calls.
        # The orchestration layer (get_connectors_config_for_stage /
        # kv_transfer_manager) is responsible for injecting the correct role.
        role = str(config.get("role", "sender")).lower()
        if role not in {"sender", "receiver"}:
            raise ValueError(
                f"Invalid role={role!r} for MooncakeTransferEngineConnector. Expected 'sender' or 'receiver'."
            )
        self.can_put = role == "sender"

        self.engine_id = str(uuid.uuid4())

        self._init_engine()
        self._init_pool()
        self._init_listener(config)

    def _init_engine(self) -> None:
        """Initialize the Mooncake engine and discover the local RPC port."""
        self.engine = TransferEngine()
        # Note: For P2P handshake mode, local_hostname should be just the IP address.
        # Mooncake will auto-assign an RPC port, retrievable via get_rpc_port().
        ret = self.engine.initialize(self.host, "P2PHANDSHAKE", self.protocol, self.device_name)
        if ret != 0:
            raise RuntimeError(f"Mooncake Engine initialization failed with code {ret}")

        self.rpc_port = self.engine.get_rpc_port()
        logger.info(f"MooncakeTransferEngineConnector initialized at {self.host}:{self.rpc_port}")

    def _alloc_registered_pool(self, size: int) -> tuple[torch.Tensor, int]:
        if self.pool_device == "cpu":
            raw = torch.empty(size, dtype=torch.uint8)
            tensor = raw.pin_memory() if torch.cuda.is_available() else raw
        else:
            tensor = torch.empty(size, dtype=torch.uint8, device=self.pool_device)
        if self._use_rust_l3 and tensor.device.type == "cpu":
            tensor.zero_()
        ptr = tensor.data_ptr()
        ret = self.engine.register_memory(ptr, size)
        if ret != 0:
            raise RuntimeError("Failed to register memory pool with Mooncake Engine")
        self._register_count += 1
        return tensor, ptr

    def _ensure_rx_slab(self) -> tuple[Any, torch.Tensor]:
        if self._rx_slab is None:
            with self._rx_init_lock:
                if self._rx_slab is None:
                    from _vllm_omni_native import RustRemoteSlab

                    rx_size = self._l3_slot_bytes * self._l3_num_slots
                    rx_pool, rx_ptr = self._alloc_registered_pool(rx_size)
                    self._rx_pool = rx_pool
                    self._rx_pool_separate = True
                    self._rx_slab = RustRemoteSlab(rx_ptr, self._l3_slot_bytes, self._l3_num_slots)
        assert self._rx_pool is not None
        return self._rx_slab, self._rx_pool

    def _init_pool(self) -> None:
        """Allocate and register the memory pool used by TransferEngine."""
        logger.info(f"Allocating RDMA Memory Pool: {self.pool_size / 1024**2:.2f} MB on {self.pool_device}")
        try:
            self.pool, self.base_ptr = self._alloc_registered_pool(self.pool_size)
        except Exception as e:
            logger.error(f"Failed to allocate/register memory pool: {e}")
            raise

        if self._use_rust_l3:
            from _vllm_omni_native import RustRemoteSlab, decode_rdma_frame

            self._decode_rdma_frame = decode_rdma_frame
            slab = RustRemoteSlab(self.base_ptr, self._l3_slot_bytes, self._l3_num_slots)
            if self.can_put:
                self._tx_slab = slab
                self._tx_pool = self.pool
                if self._l3_prealloc_rx:
                    self._ensure_rx_slab()
            else:
                self._rx_slab = slab
                self._rx_pool = self.pool
            self.allocator = None
        else:
            self.allocator = BufferAllocator(self.pool_size, alignment=4096)

    def prealloc_non_torch_gpu_bytes(self) -> int:
        """Return pre-allocated non-PyTorch GPU memory bytes (0 since pools use torch.empty)."""
        return 0

    def _init_listener(self, config: dict[str, Any]) -> None:
        """Initialize control-plane sockets and start the sender listener."""
        self.zmq_ctx = zmq.Context()
        self._sender_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mooncake-sender")

        # Log complete connector configuration for debugging
        logger.info(
            f"MooncakeTransferEngineConnector config summary:\n"
            f"  Local: host={self.host}, zmq_port={self.zmq_port}, rpc_port={self.rpc_port}\n"
            f"  Remote: sender_host={self.sender_host}, sender_zmq_port={self.sender_zmq_port}\n"
            f"  Role: can_put={self.can_put}, configured_role={config.get('role', 'sender')}"
        )

        # Only sender needs ZMQ listener to handle pull requests
        if self.can_put:
            self._last_ttl_check = _time_mod.monotonic()  # reset after slow init
            self._listener_thread = threading.Thread(target=self._zmq_listener_loop, daemon=True)
            self._listener_thread.start()
            # Wait briefly for listener to bind (or fail)
            self._listener_ready.wait(timeout=1.0)
            # Propagate any bind error to the caller — sender must bind successfully.
            if self._bind_error is not None:
                raise RuntimeError(
                    f"MooncakeTransferEngineConnector failed to bind ZMQ on "
                    f"{self.host}:{self.zmq_port}: {self._bind_error}"
                ) from self._bind_error
            logger.info(
                f"MooncakeTransferEngineConnector started as SENDER (ZMQ listener on {self.host}:{self.zmq_port})"
            )
        else:
            # Receiver mode — sender address is provided per-request via
            # metadata from put() through the queue, not pre-configured.
            if not self.sender_host or self.sender_host.lower() == "auto":
                logger.info(
                    "MooncakeTransferEngineConnector receiver: sender_host='auto', "
                    "awaiting sender info via task from orchestrator."
                )
            else:
                logger.info(
                    f"MooncakeTransferEngineConnector started as RECEIVER "
                    f"(will query sender at {self.sender_host}:{self.sender_zmq_port})"
                )

    def get_connection_info(self) -> dict[str, Any]:
        """Get connection info for this connector (useful for sender to share with receivers)."""
        return {
            "host": self.host,
            "zmq_port": self.zmq_port,
            "rpc_port": self.rpc_port,
            "can_put": self.can_put,
        }

    def update_sender_info(
        self,
        sender_host: str,
        sender_zmq_port: int,
        sender_rank: int | None = None,
    ) -> None:
        """Inject a sender's ZMQ endpoint into the receiver connector.

        When ``sender_rank`` is ``None`` (default), sets the single default
        sender used by ``get()`` when no rank is specified — this preserves
        backward-compatible 1:1 semantics.

        When ``sender_rank`` is an integer, the endpoint is stored in a
        per-rank registry for internal use (e.g. by
        ``_query_metadata_from_sender(sender_rank=R)``).
        """
        if sender_rank is not None:
            self._sender_endpoints[sender_rank] = (sender_host, sender_zmq_port)
            logger.info(
                "Sender info updated for rank %s: host=%r, zmq_port=%s",
                sender_rank,
                sender_host,
                sender_zmq_port,
            )
        else:
            self.sender_host = sender_host
            self.sender_zmq_port = sender_zmq_port
            logger.info(
                "Sender info updated (default): host=%r, zmq_port=%s",
                sender_host,
                sender_zmq_port,
            )

    def _get_local_ip(self) -> str:
        """
        Auto-detect the local IP address that can be used for RDMA communication.
        This tries to get the IP that would be used to communicate externally,
        not the loopback address.
        """
        try:
            # Create a socket to determine the local IP used for external communication
            # We don't actually connect, just use the socket to get routing info
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                # Use Google's DNS as a target (doesn't actually connect)
                s.connect(("8.8.8.8", 80))
                local_ip = s.getsockname()[0]
            return local_ip
        except Exception as e:
            logger.warning(f"Failed to auto-detect local IP: {e}, falling back to hostname lookup")
            try:
                # Fallback: use hostname resolution
                hostname = socket.gethostname()
                local_ip = socket.gethostbyname(hostname)
                return local_ip
            except Exception as e2:
                logger.error(f"Failed to get local IP via hostname: {e2}, using 127.0.0.1")
                return "127.0.0.1"

    def _get_req_socket(self, zmq_addr: str, timeout_ms: int) -> zmq.Socket:
        """Get or create a thread-local cached ZMQ REQ socket.

        Each calling thread maintains its own ``{zmq_addr: socket}`` map
        stored in ``self._req_local``, so concurrent ``get()`` /
        ``_query_metadata_from_sender()`` calls from different threads
        never share a REQ socket — which would violate ZMQ's strict
        send→recv ordering constraint.

        If a call fails, use ``_invalidate_req_socket()`` to discard the
        broken socket; the next call will transparently create a fresh one.
        """
        cache: dict[str, zmq.Socket] = getattr(self._req_local, "cache", None)  # type: ignore[assignment]
        if cache is None:
            cache = {}
            self._req_local.cache = cache

        sock = cache.get(zmq_addr)
        if sock is None:
            sock = self.zmq_ctx.socket(zmq.REQ)
            sock.connect(zmq_addr)
            cache[zmq_addr] = sock
        # Set timeouts per-call (safe to change between send/recv cycles).
        # SNDTIMEO guards against send() blocking when the peer is unreachable
        # or its receive buffer is full.
        sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
        sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        return sock

    def _invalidate_req_socket(self, zmq_addr: str) -> None:
        """Close and remove a thread-local cached REQ socket (e.g., after recv timeout)."""
        cache: dict[str, zmq.Socket] = getattr(self._req_local, "cache", None)  # type: ignore[assignment]
        if cache is None:
            return
        sock = cache.pop(zmq_addr, None)
        if sock is not None:
            try:
                sock.close(linger=0)
            except Exception:
                pass  # Best-effort; zmq_ctx.term() will reclaim if needed

    def put(
        self,
        from_stage: str,
        to_stage: str,
        put_key: str,
        data: Any,
        *,
        expected_readers: int | None = None,
    ) -> tuple[bool, int, dict[str, Any] | None]:
        """
        Producer Side.
        Exposes data for RDMA transfer.

        Behavior by data type:
        - ManagedBuffer (from this pool): Zero-copy, is_fast_path=True
        - ManagedBuffer (different pool): Fallback to tensor copy path
        - torch.Tensor / bytes: Copy to pool, is_fast_path=True
        - Other (dict, etc.): Serialize to bytes, copy to pool, is_fast_path=False
          (receiver will deserialize automatically)
        """
        if self._closed:
            raise RuntimeError("Cannot put data: MooncakeTransferEngineConnector is closed")

        if not self.can_put:
            logger.warning(
                f"Rejecting put for {put_key}: connector is in receiver mode "
                f"(sender fallback occurred, ZMQ port likely occupied by another instance)"
            )
            return False, 0, None

        put_key = self._make_key(put_key, from_stage, to_stage)

        if self._use_rust_l3:
            return self._put_l3_impl(put_key, data, expected_readers)
        return self._put_impl(put_key, data)

    def _get_copy_stream(self, device: torch.device) -> torch.cuda.Stream:
        """Return a lazily initialized non-blocking CUDA copy stream for *device*."""
        stream = self._copy_streams.get(device)
        if stream is None:
            with self._copy_stream_lock:
                stream = self._copy_streams.get(device)
                if stream is None:
                    stream = torch.cuda.Stream(device=device)
                    self._copy_streams[device] = stream
                    self._copy_stream = stream
        return stream

    def _copy_tensor_to_pool(self, dst_tensor: torch.Tensor, src_view: torch.Tensor) -> None:
        """Copy *src_view* into *dst_tensor* using a dedicated copy stream when CUDA is involved.

        Hands off from the caller's current CUDA stream via a local timing-disabled event
        and synchronizes only the copy-completion event, never calling
        ``torch.cuda.current_stream().synchronize()``.
        """
        if not src_view.is_cuda and not dst_tensor.is_cuda:
            dst_tensor.copy_(src_view)
            return

        caller_dev = src_view.device if src_view.is_cuda else dst_tensor.device
        copy_dev = dst_tensor.device if dst_tensor.is_cuda else src_view.device
        caller_stream = torch.cuda.current_stream(caller_dev)
        handoff_ev = torch.cuda.Event(enable_timing=False)
        handoff_ev.record(caller_stream)

        copy_stream = self._get_copy_stream(copy_dev)
        copy_stream.wait_event(handoff_ev)
        with torch.cuda.stream(copy_stream):
            dst_tensor.copy_(src_view, non_blocking=True)
        if src_view.is_cuda:
            src_view.record_stream(copy_stream)

        copy_done_ev = torch.cuda.Event(enable_timing=False)
        copy_done_ev.record(copy_stream)
        copy_done_ev.synchronize()

    def _put_l3_impl(
        self, put_key: str, data: Any, expected_readers: int | None
    ) -> tuple[bool, int, dict[str, Any] | None]:
        assert self._tx_slab is not None and self._tx_pool is not None
        num_readers = self._l3_expected_readers if expected_readers is None else int(expected_readers)
        if not 1 <= num_readers <= 8:
            raise ValueError("expected_readers must be in 1..=8")
        req_id = self._extract_req_id(put_key)
        with self._local_buffers_lock:
            if req_id in self._l3_aborted:
                return False, 0, None
        if (isinstance(data, bytes) and len(data) == 0) or (isinstance(data, torch.Tensor) and data.nbytes == 0):
            return False, 0, None

        is_fast_path = isinstance(data, (ManagedBuffer, torch.Tensor, bytes))
        if not is_fast_path:
            data = OmniSerializer.serialize(data)
        if isinstance(data, ManagedBuffer):
            data = data.tensor.contiguous()
        src_view = data.contiguous().view(torch.uint8).flatten() if isinstance(data, torch.Tensor) else None
        size = int(src_view.numel()) if src_view is not None else len(data)
        if size <= 0 or size + (0 if is_fast_path else 4) > self._l3_slot_bytes:
            return False, 0, None

        try:
            slot, gen, offset, _ = self._tx_slab.reserve_slot()
        except MemoryError:
            if self.reap_expired_pending() == 0:
                return False, 0, None
            try:
                slot, gen, offset, _ = self._tx_slab.reserve_slot()
            except MemoryError:
                return False, 0, None

        try:
            if src_view is None and self._tx_pool.device.type == "cpu":
                ctypes.memmove(self._tx_pool.data_ptr() + offset, data, size)
            else:
                if src_view is None:
                    src_view = torch.frombuffer(memoryview(data), dtype=torch.uint8)
                dst_tensor = self._tx_pool[offset : offset + size]
                self._copy_tensor_to_pool(dst_tensor, src_view)
        except Exception as e:
            self._tx_slab.abort_reserve(slot, gen)
            logger.error(f"Failed to copy data to L3 slab: {e}")
            return False, 0, None

        reader_mask = (1 << num_readers) - 1
        deadline_ns = _time_mod.monotonic_ns() + int(self._l3_lease_ttl_s * 1e9) if self._l3_lease_ttl_s > 0 else 0
        endpoint = f"{self.host}:{self.zmq_port}".encode()
        frame = self._tx_slab.commit_slot(
            slot, gen, size, reader_mask, deadline_ns, int(is_fast_path), 0, endpoint, b"", 0
        )

        with self._local_buffers_lock:
            if req_id in self._l3_aborted:
                self._tx_slab.cancel_slot(slot, gen, reader_mask)
                return False, 0, None
            old = self._l3_entries.pop(put_key, None)
            if old is not None:
                self._prune_l3_req_index_locked(old[6], key=put_key)
                self._tx_slab.cancel_slot(old[0], old[1], old[3])
            self._l3_entries[put_key] = (slot, gen, frame, reader_mask, size, is_fast_path, req_id, deadline_ns)
            self._l3_req_index.setdefault(req_id, []).append((put_key, slot, gen, reader_mask))
            self._metrics["puts"] += 1
            self._metrics["rust_l3_puts"] += 1
            self._metrics["bytes_transferred"] += size
        return (
            True,
            size,
            {
                "source_host": self.host,
                "source_port": self.zmq_port,
                "data_size": size,
                "is_fast_path": is_fast_path,
                "rdma_frame": frame,
                "reader_mask": reader_mask,
            },
        )

    def _put_impl(self, put_key: str, data: Any) -> tuple[bool, int, dict[str, Any] | None]:
        """Internal put implementation (lock-free across memory copy and CUDA handoff)."""
        try:
            src_addr = 0
            size = 0
            holder = None
            is_fast_path = True
            should_release_holder = False

            # Reject empty data early — alloc(0) has undefined behaviour and
            # would leave a zombie entry in _local_buffers that the receiver
            # side can never consume (get() returns None for data_size==0).
            if isinstance(data, bytes) and len(data) == 0:
                logger.warning(f"Rejecting put for {put_key}: empty bytes payload")
                return False, 0, None
            if isinstance(data, torch.Tensor) and data.nbytes == 0:
                logger.warning(f"Rejecting put for {put_key}: zero-size tensor")
                return False, 0, None

            # Pre-process: serialize non-raw types before entering the copy path.
            # This avoids the previous recursive put() pattern and keeps
            # _local_buffers writes atomic (single write, no override needed).
            if not isinstance(data, (ManagedBuffer, torch.Tensor, bytes)):
                data = OmniSerializer.serialize(data)
                is_fast_path = False  # Receiver must deserialize

            if isinstance(data, ManagedBuffer):
                # Zero-Copy Path
                # Validate that the buffer belongs to this connector's pool.
                if data.pool_tensor.data_ptr() != self.pool.data_ptr():
                    # Fallback to copy path: extract tensor and let the
                    # torch.Tensor branch below handle the copy.
                    logger.warning("ManagedBuffer from different pool detected. Falling back to copy path.")
                    data = data.tensor.contiguous()
                    # Fall through to torch.Tensor branch
                else:
                    src_addr = self.base_ptr + data.offset
                    size = data.size
                    holder = data  # Keep the buffer alive
                    should_release_holder = False  # Caller owns it

            # Use 'if' (not 'elif') so the ManagedBuffer fallback above can
            # convert to Tensor and flow into this branch seamlessly.
            if isinstance(data, (torch.Tensor, bytes)):
                # Copy Path
                # 1. Determine size
                if isinstance(data, torch.Tensor):
                    size = data.nbytes
                    tensor_data = data
                else:
                    size = len(data)
                    # Convert bytes to tensor for copy
                    tensor_data = torch.frombuffer(data, dtype=torch.uint8)

                # 2. Alloc from pool
                try:
                    offset = self.allocator.alloc(size)
                    holder = ManagedBuffer(self.allocator, offset, size, self.pool)
                    should_release_holder = True  # We created it, we release it
                except MemoryError:
                    logger.error(f"Pool exhausted, cannot put data size {size}")
                    return False, 0, None

                # 3. Copy data to pool via dedicated copy stream (never sync current_stream)
                try:
                    dst_tensor = holder.tensor
                    if isinstance(data, torch.Tensor):
                        if not data.is_contiguous():
                            data = data.contiguous()
                        src_view = data.view(torch.uint8).flatten()
                        self._copy_tensor_to_pool(dst_tensor, src_view)
                    else:
                        self._copy_tensor_to_pool(dst_tensor, tensor_data)
                except Exception as e:
                    # Copy failed, release the allocated buffer to prevent leak
                    holder.release()
                    logger.error(f"Failed to copy data to pool: {e}")
                    return False, 0, None

                src_addr = self.base_ptr + offset

            # Final guard: reject zero-size payloads regardless of how they
            # got here (ManagedBuffer(size=0), empty serialization output, etc.).
            # This is the unified catch-all that complements the early checks
            # for bytes/Tensor above.
            if size <= 0:
                if should_release_holder and isinstance(holder, ManagedBuffer):
                    holder.release()
                logger.warning(f"Rejecting put for {put_key}: final payload size is {size}")
                return False, 0, None

            with self._local_buffers_lock:
                if put_key in self._in_flight_buffers:
                    if should_release_holder:
                        holder.release(immediate=True)
                    return False, 0, None
                # Release old buffer if put_key already exists (prevents pool leak)
                if put_key in self._local_buffers:
                    self._release_buffer_locked(put_key)
                    logger.warning("Replaced duplicate put_key: %s", put_key)

                # Store: (src_addrs, lengths, holder, should_release, is_fast_path, created_at)
                self._local_buffers[put_key] = (
                    [src_addr],
                    [size],
                    holder,
                    should_release_holder,
                    is_fast_path,
                    _time_mod.monotonic(),
                )
                prefix = self._chunk_prefix(put_key)
                if prefix is not None:
                    self._unread_chunks.setdefault(prefix, set()).add(put_key)
                self._metrics["puts"] += 1
                self._metrics["bytes_transferred"] += size

            # Metadata for Consumer
            metadata = {
                "source_host": self.host,
                "source_port": self.zmq_port,
                "data_size": size,
                "is_fast_path": is_fast_path,  # Hint: True = return ManagedBuffer, False = deserialize
            }

            return True, size, metadata

        except Exception as e:
            self._metrics["errors"] += 1
            logger.error(f"RDMA Put failed for {put_key}: {e}", exc_info=True)
            return False, 0, None

    def _resolve_sender_endpoint(self, sender_rank: int | None = None) -> tuple[str, int] | None:
        """Return ``(host, zmq_port)`` for *sender_rank*.

        Resolution order:
        1. Per-rank registry (``_sender_endpoints[sender_rank]``)
        2. Default sender (``sender_host`` / ``sender_zmq_port``)
        3. ``None`` if nothing is configured.
        """
        if sender_rank is not None and sender_rank in self._sender_endpoints:
            return self._sender_endpoints[sender_rank]
        host = getattr(self, "sender_host", None)
        port = getattr(self, "sender_zmq_port", None)
        if host and port and str(host).lower() != "auto":
            return (host, int(port))
        return None

    def _query_metadata_at(self, get_key: str, host: str, port: int) -> dict[str, Any] | None:
        """Query metadata from a sender endpoint via ZMQ.

        Returns ``{source_host, source_port, data_size, is_fast_path}``
        or ``None`` when the key is not found / the query fails.
        """
        zmq_addr = f"tcp://{host}:{port}"
        req_socket = self._get_req_socket(zmq_addr, timeout_ms=5000)
        try:
            req_socket.send(QUERY_INFO + msgspec.msgpack.encode(QueryRequest(request_id=get_key)))
            resp = req_socket.recv()
            if resp == INFO_NOT_FOUND:
                return None
            query_resp: QueryResponse = msgspec.msgpack.decode(resp, type=QueryResponse)
            out: dict[str, Any] = {
                "source_host": host,
                "source_port": port,
                "data_size": query_resp.data_size,
                "is_fast_path": query_resp.is_fast_path,
            }
            if query_resp.rdma_frame is not None:
                out["rdma_frame"] = query_resp.rdma_frame
            return out
        except Exception as e:
            self._invalidate_req_socket(zmq_addr)
            logger.debug("Failed to query metadata at %s for %s: %s", zmq_addr, get_key, e)
            return None

    def _query_metadata_from_sender(self, get_key: str, sender_rank: int | None = None) -> dict[str, Any] | None:
        """Query metadata from sender via ZMQ (fallback when ``metadata=None``).

        ``get()`` supports three metadata resolution paths::

            get(metadata=?)
            ├── Path 1: metadata has data_size (adapter path)
            │     → use metadata directly → RDMA pull
            ├── Path 2: metadata has source_host/port but no data_size
            │     → _query_metadata_at(host, port) → get data_size → RDMA pull
            └── Path 3: metadata=None (KV-transfer polling path)
                  → _query_metadata_from_sender(get_key)   ← this method
                  │
                  ├── sender endpoint resolved (via update_sender_info)
                  │     → ZMQ query → get data_size/is_fast_path
                  │     → construct metadata → RDMA pull
                  └── sender endpoint unresolved
                        → return None → caller retries or times out

        When *sender_rank* is provided, the query is routed to that
        rank's endpoint (registered via ``update_sender_info(rank=...)``).
        Otherwise the default sender is used.
        """
        endpoint = self._resolve_sender_endpoint(sender_rank)
        if endpoint is None:
            return None
        return self._query_metadata_at(get_key, *endpoint)

    def get(
        self,
        from_stage: str,
        to_stage: str,
        get_key: str,
        metadata: dict[str, Any] | None = None,
        *,
        reader_id: int | None = None,
    ) -> tuple[Any, int] | None:
        """Consumer Side.  Allocates from local pool and pulls data via RDMA.

        Metadata resolution:

        1. ``metadata`` provided **with** ``data_size`` → use directly (RDMA pull).
        2. ``metadata`` provided with ``source_host``/``source_port`` but
           **without** ``data_size`` → query that specific sender for
           ``data_size`` / ``is_fast_path``, then RDMA pull.  This is the
           heterogeneous-TP path where the manager knows the target sender
           endpoint but not the payload size.
        3. ``metadata=None`` → query the default sender (set via
           ``update_sender_info()``) for the full metadata.

        Returns:
            ``(data, size)`` on success, ``None`` on failure.

            - **is_fast_path=True** (tensor *or* bytes payload):
                Returns ``(ManagedBuffer, size)``.
                **CALLER MUST call ``ManagedBuffer.release()`` after consuming.**
            - **is_fast_path=False** (serialized Python object):
                Returns ``(DeserializedObject, size)``.
                Buffer is auto-released internally after deserialization.
        """
        if self._closed:
            raise RuntimeError("Cannot get data: MooncakeTransferEngineConnector is closed")

        get_key = self._make_key(get_key, from_stage, to_stage)
        _t0 = _time_mod.perf_counter()
        metadata = self._resolve_metadata(get_key, metadata)
        if not metadata:
            return None

        _t1 = _time_mod.perf_counter()
        query_ms = (_t1 - _t0) * 1000

        src_host = metadata.get("source_host")
        src_port = metadata.get("source_port")
        data_size = int(metadata.get("data_size", 0) or 0)
        is_fast_path = bool(metadata.get("is_fast_path", False))
        if not src_host or not src_port or str(src_host).lower() == "auto":
            logger.error(
                f"Invalid metadata for {get_key}: source_host={src_host!r}, "
                f"source_port={src_port!r}. Cannot establish RDMA connection."
            )
            return None

        if data_size == 0:
            logger.warning(f"Skipping get for {get_key}: data_size is 0 (metadata={metadata})")
            return None

        if self._use_rust_l3:
            rdma_frame = metadata.get("rdma_frame")
            if rdma_frame is None:
                queried = self._query_metadata_at(get_key, str(src_host), int(src_port))
                rdma_frame = queried.get("rdma_frame") if queried else None
            if rdma_frame is None:
                self._metrics["errors"] += 1
                return None
            rid = self._l3_reader_id if reader_id is None else int(reader_id)
            return self._get_l3_impl(
                get_key, str(src_host), int(src_port), bytes(rdma_frame), is_fast_path, rid, query_ms, _t0
            )

        try:
            recv_buffer, dst_ptr = self._alloc_recv_buffer(data_size, is_fast_path)
        except MemoryError:
            return None

        _t2 = _time_mod.perf_counter()
        alloc_ms = (_t2 - _t1) * 1000
        try:
            resp = self._request_transfer(
                get_key=get_key,
                source_host=str(src_host),
                source_port=int(src_port),
                dst_ptr=dst_ptr,
                data_size=data_size,
            )
        except zmq.Again as e:
            self._metrics["timeouts"] += 1
            logger.error(f"RDMA Get timed out: {e}", exc_info=True)
            self._quarantine_base_rx_buffer(recv_buffer)
            return None
        except Exception as e:
            self._metrics["errors"] += 1
            logger.error(f"RDMA transfer request failed: {e}", exc_info=True)
            self._quarantine_base_rx_buffer(recv_buffer)
            return None

        _t3 = _time_mod.perf_counter()
        rdma_ms = (_t3 - _t2) * 1000
        if resp == TRANS_REJECTED:
            self._metrics["errors"] += 1
            logger.error("RDMA Get rejected by sender before DMA started (TRANS_REJECTED)")
            recv_buffer.release(immediate=True)
            return None
        if resp != TRANS_DONE:
            self._metrics["errors"] += 1
            logger.error("RDMA Get failed: received %r instead of TRANS_DONE", resp)
            self._quarantine_base_rx_buffer(recv_buffer)
            return None

        try:
            sync_ms = self._sync_receive_buffer_if_needed()
        except Exception as e:
            self._metrics["errors"] += 1
            logger.error(f"Failed to synchronize Mooncake receive buffer: {e}", exc_info=True)
            recv_buffer.release()
            return None

        try:
            return self._decode_result(
                get_key=get_key,
                recv_buffer=recv_buffer,
                data_size=data_size,
                is_fast_path=is_fast_path,
                query_ms=query_ms,
                alloc_ms=alloc_ms,
                rdma_ms=rdma_ms,
                sync_ms=sync_ms,
                start_time=_t0,
            )
        except Exception as e:
            self._metrics["errors"] += 1
            logger.error(f"RDMA result decode failed for {get_key}: {e}", exc_info=True)
            return None

    def _quarantine_base_rx_buffer(self, recv_buffer: Any) -> None:
        """Retain an RX buffer whose remote DMA may still be in flight instead of returning it to the pool."""
        lock = getattr(self, "_base_rx_quarantine_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._base_rx_quarantine_lock = lock
        bufs = getattr(self, "_base_rx_quarantined_buffers", None)
        if bufs is None:
            bufs = []
            self._base_rx_quarantined_buffers = bufs
        with lock:
            bufs.append(recv_buffer)
            self._metrics["base_rx_quarantined"] = self._metrics.get("base_rx_quarantined", 0) + 1

    def _defer_rx_slab_release(self, slab: Any, slot: int, generation: int, event: Any) -> None:
        """Defer returning a CUDA L3 RX slab slot until its recorded CUDA event completes."""
        if event is None or event.query():
            slab.abort_reserve(slot, generation)
            return
        with self._rx_pending_lock:
            self._rx_pending_releases.append((slab, slot, generation, event))

    def _drain_rx_pending_releases(self, *, wait: bool = False) -> int:
        """Reclaim deferred L3 RX slab slots whose CUDA events have completed."""
        if not wait:
            ready: list[tuple[Any, int, int]] = []
            with self._rx_pending_lock:
                if not self._rx_pending_releases:
                    return 0
                remaining: deque[tuple[Any, int, int, Any]] = deque()
                while self._rx_pending_releases:
                    slab, slot, gen, event = self._rx_pending_releases.popleft()
                    if event is None or event.query():
                        ready.append((slab, slot, gen))
                    else:
                        remaining.append((slab, slot, gen, event))
                self._rx_pending_releases = remaining
            for slab, slot, gen in ready:
                slab.abort_reserve(slot, gen)
            return len(ready)

        freed = 0
        while True:
            with self._rx_pending_lock:
                if not self._rx_pending_releases:
                    break
                batch = list(self._rx_pending_releases)
                self._rx_pending_releases.clear()
            for slab, slot, gen, event in batch:
                if event is not None:
                    event.synchronize()
                slab.abort_reserve(slot, gen)
                freed += 1
        return freed

    def _sync_oldest_rx_pending_release(self) -> bool:
        """Synchronize only the oldest deferred L3 RX release event and reclaim completed ones."""
        with self._rx_pending_lock:
            if not self._rx_pending_releases:
                return False
            slab, slot, gen, event = self._rx_pending_releases.popleft()
        if event is not None:
            event.synchronize()
        slab.abort_reserve(slot, gen)
        self._drain_rx_pending_releases(wait=False)
        return True

    def _quarantine_rx(self, rx_slab: Any, rx_slot: int, rx_gen: int, metric: str) -> None:
        self._metrics[metric] += 1
        if rx_slab.quarantine_slot(rx_slot, rx_gen):
            self._metrics["rust_l3_rx_quarantined"] += 1

    def _get_l3_impl(
        self,
        get_key: str,
        src_host: str,
        src_port: int,
        rdma_frame: bytes,
        is_fast_path: bool,
        reader_id: int,
        query_ms: float,
        start_time: float,
    ) -> tuple[Any, int] | None:
        t1 = _time_mod.perf_counter()
        try:
            frame = self._decode_rdma_frame(rdma_frame)
        except Exception as e:
            self._metrics["errors"] += 1
            logger.error(f"Invalid L3 RDMA frame for {get_key}: {e}")
            return None
        data_size, padding = int(frame["payload_bytes"]), 0 if is_fast_path else 4
        rx_slab, rx_pool = self._ensure_rx_slab()
        if data_size <= 0 or data_size + padding > rx_slab.slot_bytes:
            self._metrics["errors"] += 1
            return None
        self._drain_rx_pending_releases(wait=False)
        while True:
            try:
                rx_slot, rx_gen, rx_offset, rx_dst_addr = rx_slab.reserve_slot()
                break
            except MemoryError:
                if not self._sync_oldest_rx_pending_release():
                    self._metrics["errors"] += 1
                    return None

        t2 = _time_mod.perf_counter()
        pull_req = L3PullRequest(
            self.host,
            self.rpc_port,
            get_key,
            bytes(frame["pool_id"]),
            int(frame["slot"]),
            int(frame["generation"]),
            reader_id,
            rx_dst_addr,
            data_size,
        )
        size_to_ms = (data_size // _TRANSFER_TIMEOUT_STEP_BYTES) * _TRANSFER_TIMEOUT_PER_STEP_MS
        zmq_addr = f"tcp://{src_host}:{src_port}"
        req_socket = self._get_req_socket(zmq_addr, timeout_ms=max(1, self._l3_transfer_timeout_ms + size_to_ms))
        try:
            req_socket.send(L3_PULL_REQ + msgspec.msgpack.encode(pull_req))
            resp = req_socket.recv()
        except Exception as exc:
            self._invalidate_req_socket(zmq_addr)
            self._quarantine_rx(rx_slab, rx_slot, rx_gen, "timeouts" if isinstance(exc, zmq.Again) else "errors")
            return None

        t3 = _time_mod.perf_counter()
        if resp == TRANS_REJECTED:
            self._metrics["errors"] += 1
            rx_slab.abort_reserve(rx_slot, rx_gen)
            return None
        if resp != TRANS_DONE:
            self._quarantine_rx(rx_slab, rx_slot, rx_gen, "errors")
            return None

        recv_buffer = _SlabManagedBuffer(
            rx_slab,
            rx_slot,
            rx_gen,
            rx_offset,
            data_size + padding,
            rx_pool,
            on_defer_release=self._defer_rx_slab_release,
        )
        try:
            sync_ms = self._sync_receive_buffer_if_needed()
            return self._decode_result(
                get_key,
                recv_buffer,
                data_size,
                is_fast_path,
                query_ms,
                (t2 - t1) * 1000,
                (t3 - t2) * 1000,
                sync_ms,
                start_time,
            )
        except Exception as e:
            self._metrics["errors"] += 1
            recv_buffer.release()
            logger.error(f"L3 result decode failed for {get_key}: {e}", exc_info=True)
            return None

    def _resolve_metadata(self, get_key: str, metadata: dict[str, Any] | None) -> dict[str, Any] | None:
        """Resolve full transfer metadata for a receive request."""
        if not metadata:
            # Path 3: no metadata at all — query default sender
            if not self.sender_host or not self.sender_zmq_port or str(self.sender_host).lower() == "auto":
                raise RuntimeError(
                    f"get(metadata=None) requires sender info to be resolved, "
                    f"but sender_host={self.sender_host!r}, sender_zmq_port={self.sender_zmq_port!r}. "
                    f"Call update_sender_info(host, port) before using get() without metadata."
                )
            return self._query_metadata_from_sender(get_key)

        if "data_size" in metadata:
            # Path 1: metadata is complete
            return metadata

        # Path 2: partial metadata (host/port only) — query that sender
        partial_host = metadata.get("source_host")
        partial_port = metadata.get("source_port")
        if not partial_host or not partial_port:
            logger.warning(
                "get(%s): partial metadata missing source_host/source_port, cannot resolve data_size. metadata=%s",
                get_key,
                metadata,
            )
            return None
        return self._query_metadata_at(get_key, str(partial_host), int(partial_port))

    def _alloc_recv_buffer(self, data_size: int, is_fast_path: bool) -> tuple[ManagedBuffer, int]:
        """Allocate the receive-side buffer and return ``(buffer, dst_ptr)``."""
        # For non-fast-path serialized objects, allocate a few extra bytes as
        # padding. Mooncake's TCP/memcpy transport may prepend a protocol byte.
        padding = 4 if not is_fast_path else 0
        alloc_size = data_size + padding
        try:
            offset = self.allocator.alloc(alloc_size)
        except MemoryError:
            logger.error(f"Failed to allocate {alloc_size} bytes in receive pool")
            raise
        recv_buffer = ManagedBuffer(self.allocator, offset, alloc_size, self.pool)
        return recv_buffer, self.base_ptr + offset

    def _request_transfer(
        self,
        get_key: str,
        source_host: str,
        source_port: int,
        dst_ptr: int,
        data_size: int,
    ) -> bytes:
        """Ask the sender to write this key into the local receive buffer."""
        agent_meta = MooncakeAgentMetadata(
            remote_hostname=self.host,
            remote_port=self.rpc_port,
            request_id=get_key,
            dst_addrs=[dst_ptr],
            lengths=[data_size],
        )

        # Timeout scales with data size: base 30s + 5s per 100MB.
        size_timeout_ms = (data_size // _TRANSFER_TIMEOUT_STEP_BYTES) * _TRANSFER_TIMEOUT_PER_STEP_MS
        total_timeout_ms = _BASE_TRANSFER_TIMEOUT_MS + size_timeout_ms
        zmq_addr = f"tcp://{source_host}:{source_port}"
        req_socket = self._get_req_socket(zmq_addr, timeout_ms=total_timeout_ms)
        try:
            req_socket.send(msgspec.msgpack.encode(agent_meta))
            return req_socket.recv()
        except Exception:
            # Socket may be stuck after timeout; discard it.
            self._invalidate_req_socket(zmq_addr)
            raise

    def _sync_receive_buffer_if_needed(self) -> float:
        """Flush GPUDirect RDMA writes to device visibility when needed, without stalling compute streams."""
        t0 = _time_mod.perf_counter()
        rx_pool = self._rx_pool if (self._use_rust_l3 and self._rx_pool is not None) else getattr(self, "pool", None)
        if rx_pool is not None and getattr(rx_pool, "is_cuda", False):
            dev_idx = rx_pool.device.index if rx_pool.device.index is not None else 0
            entry = _probe_gpudirect_rdma_flush(dev_idx)
            if entry is not None:
                lib, flush_fn = entry
                with torch.cuda.device(rx_pool.device):
                    rc = int(
                        flush_fn(
                            _CUDA_FLUSH_GPUDIRECT_RDMA_WRITES_TARGET_CURRENT_DEVICE,
                            _CUDA_FLUSH_GPUDIRECT_RDMA_WRITES_TO_OWNER,
                        )
                    )
                    if rc != _CUDA_SUCCESS:
                        get_last_err = getattr(lib, "cudaGetLastError", None)
                        if get_last_err is not None:
                            get_last_err()
                if rc == _CUDA_ERROR_NOT_SUPPORTED:
                    with _GPUDIRECT_FLUSH_LOCK:
                        _GPUDIRECT_FLUSH_CACHE[dev_idx] = None
                elif rc != _CUDA_SUCCESS:
                    raise RuntimeError(f"cudaDeviceFlushGPUDirectRDMAWrites failed with code {rc}")
        return (_time_mod.perf_counter() - t0) * 1000

    def _decode_result(
        self,
        get_key: str,
        recv_buffer: ManagedBuffer,
        data_size: int,
        is_fast_path: bool,
        query_ms: float,
        alloc_ms: float,
        rdma_ms: float,
        sync_ms: float,
        start_time: float,
    ) -> tuple[Any, int]:
        """Decode a completed transfer result."""
        if is_fast_path:
            try:
                total_ms = (_time_mod.perf_counter() - start_time) * 1000
                mbps = (data_size / 1024 / 1024) / (total_ms / 1000) if total_ms > 0 else 0
                logger.info(
                    f"[RDMA GET] {get_key}: query={query_ms:.1f}ms, alloc={alloc_ms:.1f}ms, "
                    f"rdma={rdma_ms:.1f}ms, sync={sync_ms:.1f}ms, "
                    f"total={total_ms:.1f}ms, {mbps:.1f} MB/s (fast_path, zero-copy)"
                )
                self._metrics["gets"] += 1
                self._metrics["bytes_transferred"] += data_size
                return recv_buffer, data_size
            except Exception:
                recv_buffer.release()
                raise

        try:
            copy_start = _time_mod.perf_counter()
            raw_bytes = recv_buffer.to_bytes()
            copy_ms = (_time_mod.perf_counter() - copy_start) * 1000

            deser_start = _time_mod.perf_counter()
            payload = raw_bytes[:data_size]
            try:
                value = OmniSerializer.deserialize(payload)
            except msgspec.DecodeError:
                payload = raw_bytes[1 : data_size + 1]
                value = OmniSerializer.deserialize(payload)
            deser_ms = (_time_mod.perf_counter() - deser_start) * 1000

            total_ms = (_time_mod.perf_counter() - start_time) * 1000
            mbps = (data_size / 1024 / 1024) / (total_ms / 1000) if total_ms > 0 else 0
            logger.info(
                f"[RDMA GET] {get_key}: query={query_ms:.1f}ms, alloc={alloc_ms:.1f}ms, "
                f"rdma={rdma_ms:.1f}ms, sync={sync_ms:.1f}ms, copy={copy_ms:.1f}ms, "
                f"deser={deser_ms:.1f}ms, total={total_ms:.1f}ms, {mbps:.1f} MB/s"
            )
            self._metrics["gets"] += 1
            self._metrics["bytes_transferred"] += data_size
            return value, data_size
        finally:
            recv_buffer.release()

    @staticmethod
    def _chunk_prefix(key: str) -> str | None:
        """Parse <external_id>_<stage>_<chunk>@<stage>_<next> from the right."""
        raw, _, route = key.rpartition("@")
        source, _, target = route.partition("_")
        prefix, _, chunk = raw.rpartition("_")
        if not (source.isdecimal() and target.isdecimal() and chunk.isdecimal() and prefix.endswith(f"_{source}")):
            return None
        return f"{prefix}_"

    def _forget_unread_locked(self, key: str) -> None:
        prefix = self._chunk_prefix(key)
        if prefix is not None and (keys := self._unread_chunks.get(prefix)):
            keys.discard(key)
            if not keys:
                del self._unread_chunks[prefix]

    @staticmethod
    def _extract_req_id(full_key: str) -> str:
        raw, _, route = full_key.rpartition("@")
        source, _, target = route.partition("_")
        prefix, _, chunk = raw.rpartition("_")
        if source.isdecimal() and target.isdecimal() and chunk.isdecimal() and prefix.endswith(f"_{source}"):
            return prefix[: -(len(source) + 1)]
        return raw

    def _record_l3_tombstone_locked(self, request_id: str) -> None:
        if self._l3_tombstone_cap <= 0 or request_id in self._l3_aborted:
            return
        while len(self._l3_aborted) >= self._l3_tombstone_cap:
            evicted = self._l3_aborted_order.popleft()
            self._l3_aborted.discard(evicted)
        self._l3_aborted.add(request_id)
        self._l3_aborted_order.append(request_id)

    def _l3_cancel_batch(self, leases: list[tuple[int, int, int]]) -> int:
        if self._tx_slab is None:
            return 0
        cancelled = sum(1 for slot, gen, mask in leases if self._tx_slab.cancel_slot(slot, gen, mask))
        self._metrics["rust_l3_cancelled_pending"] += cancelled
        return cancelled

    def clear_tombstone(self, request_id: str) -> bool:
        """Clear a recorded abort tombstone for request_id."""
        with self._local_buffers_lock:
            if request_id not in self._l3_aborted:
                return False
            self._l3_aborted.discard(request_id)
            if request_id in self._l3_aborted_order:
                self._l3_aborted_order.remove(request_id)
            return True

    def abort_request(self, request_id: str, *, cancel_pending: bool = True) -> int:
        """Record abort tombstone and optionally cancel pending L3 leases without touching in-flight pulls."""
        if not self._use_rust_l3 or not request_id:
            return 0
        with self._local_buffers_lock:
            self._record_l3_tombstone_locked(request_id)
            if not cancel_pending:
                return 0
            leases = self._l3_req_index.pop(request_id, [])
            for key, slot, gen, _ in leases:
                cur = self._l3_entries.get(key)
                if cur is not None and cur[0] == slot and cur[1] == gen:
                    self._l3_entries.pop(key, None)
        return self._l3_cancel_batch([(s, g, m) for _, s, g, m in leases])

    def reap_expired_pending(self) -> int:
        """Reap expired pending L3 leases without touching in-flight transfers."""
        if not self._use_rust_l3 or self._tx_slab is None:
            return 0
        now_ns = _time_mod.monotonic_ns()
        reaped = int(self._tx_slab.reap_expired_pending(now_ns))
        with self._local_buffers_lock:
            expired = [k for k, e in self._l3_entries.items() if e[7] != 0 and now_ns >= e[7]]
            for key in expired:
                e = self._l3_entries.pop(key)
                self._prune_l3_req_index_locked(e[6], slot=e[0], gen=e[1])
        return reaped

    def evict_reader(self, reader_id: int, dma_stopped_confirmed: bool = False) -> dict[str, int]:
        """Evict a reader across TX slab leases, quarantining unconfirmed in-flight slots."""
        if not self._use_rust_l3 or self._tx_slab is None:
            return {"cancelled_pending": 0, "cleared_in_flight": 0, "quarantined_slots": 0}
        rep = self._tx_slab.evict_reader(reader_id, dma_stopped_confirmed)
        self._metrics["rust_l3_cancelled_pending"] += int(rep["cancelled_pending"])
        self._metrics["rust_l3_quarantined"] += int(rep["quarantined_slots"])
        return rep

    def _prune_l3_req_index_locked(
        self, req_id: str, *, key: str | None = None, slot: int | None = None, gen: int | None = None
    ) -> None:
        items = self._l3_req_index.get(req_id)
        if not items:
            return
        rem = [
            it
            for it in items
            if not ((key is not None and it[0] == key) or (slot is not None and it[1] == slot and it[2] == gen))
        ]
        if rem:
            self._l3_req_index[req_id] = rem
        else:
            self._l3_req_index.pop(req_id, None)

    def cleanup_prefix(self, key_prefix: str) -> int:
        """Retire unread chunks for one request and source stage, atomically with pull admission."""
        if self._use_rust_l3:
            matched: list[tuple[int, int, int]] = []
            with self._local_buffers_lock:
                for key in [k for k in self._l3_entries if self._chunk_prefix(k) == key_prefix]:
                    e = self._l3_entries.pop(key)
                    matched.append((e[0], e[1], e[3]))
                    self._prune_l3_req_index_locked(e[6], key=key)
            return self._l3_cancel_batch(matched)
        with self._local_buffers_lock:
            keys = self._unread_chunks.pop(key_prefix, ())
            for key in keys:
                self._release_buffer_locked(key)
            return len(keys)

    def _release_buffer_locked(self, key: str) -> None:
        _, _, holder, should_release, _, _ = self._local_buffers.pop(key)
        if should_release and isinstance(holder, ManagedBuffer):
            holder.release(immediate=True)

    def cleanup(self, request_id: str, from_stage: str | None = None, to_stage: str | None = None) -> None:
        """Release the producer-side buffer unless a pull is using it.

        Args:
            request_id: The key used in ``put()``.
            from_stage: Optional source stage.  When both *from_stage* and
                *to_stage* are provided the method applies ``_make_key()``
                internally, so callers can pass the same raw key they used
                in ``put()`` / ``get()`` without knowing the internal format.
                When omitted the *request_id* is used as-is (suitable for
                internal callers that already hold the transformed key).
            to_stage: Optional destination stage (see *from_stage*).
        """
        if (from_stage is None) != (to_stage is None):
            raise ValueError(
                f"cleanup() requires both from_stage and to_stage, or neither. "
                f"Got from_stage={from_stage!r}, to_stage={to_stage!r}"
            )
        if from_stage is not None and to_stage is not None:
            request_id = self._make_key(request_id, from_stage, to_stage)
        if self._use_rust_l3:
            if self._tx_slab is None:
                return
            with self._local_buffers_lock:
                entry = self._l3_entries.pop(request_id, None)
                if entry is not None:
                    self._prune_l3_req_index_locked(entry[6], key=request_id)
            if entry is not None:
                self._l3_cancel_batch([(entry[0], entry[1], entry[3])])
            return
        with self._local_buffers_lock:
            if request_id in self._local_buffers and request_id not in self._in_flight_buffers:
                self._forget_unread_locked(request_id)
                self._release_buffer_locked(request_id)

    def health(self) -> dict[str, Any]:
        if self._closed:
            return {"status": "unhealthy", "error": "Connector is closed"}

        info: dict[str, Any] = {
            "status": "healthy",
            "host": self.host,
            "metadata_server": None,
            "master": None,
            "protocol": self.protocol,
            "pool_device": self.pool_device,
            "pool_size": self.pool_size,
            "register_count": self._register_count,
            "rust_l3_control_plane": self._use_rust_l3,
            **self._metrics,
        }
        if self._use_rust_l3:
            if self._tx_slab is not None:
                info["tx_slab_stats"] = self._tx_slab.stats()
            if self._rx_slab is not None:
                info["rx_slab_stats"] = self._rx_slab.stats()
        return info

    def close(self) -> None:
        """
        Gracefully shutdown the connector and release all resources.
        This method should be called when the connector is no longer needed.
        Idempotent: safe to call multiple times.
        """
        # Idempotent guard — use getattr for safety: if __init__ raised before
        # setting _closed, __del__ → close() would hit AttributeError.
        if getattr(self, "_closed", True):
            return
        self._closed = True

        logger.info("Closing MooncakeTransferEngineConnector...")

        # 1. Signal listener thread to stop
        self._stop_event.set()

        # 2. Wait for listener thread to finish (only if sender mode)
        if self._listener_thread is not None and self._listener_thread.is_alive():
            self._listener_thread.join(timeout=2.0)
            if self._listener_thread.is_alive():
                logger.warning("Listener thread did not stop gracefully")

        # 3. Shutdown sender executor (may be None if __init__ failed early)
        if self._sender_executor is not None:
            self._sender_executor.shutdown(wait=True, cancel_futures=False)

        # 3b. Drain any residual L3 scatter tickets enqueued by worker threads
        #     after the listener thread exited its finally block.
        self._drain_shutdown_l3_tickets()

        # 4. Release all pending buffers and drain/sync deferred CUDA RX releases
        with self._local_buffers_lock:
            for key in list(self._local_buffers):
                self._release_buffer_locked(key)
            self._unread_chunks.clear()
            self._in_flight_buffers.clear()
            self._l3_entries.clear()
            self._l3_req_index.clear()
            self._l3_aborted.clear()
            self._l3_aborted_order.clear()

        try:
            self._drain_rx_pending_releases(wait=True)
        except Exception as e:
            logger.warning(f"Failed to drain pending L3 RX releases: {e}")

        try:
            allocator = getattr(self, "allocator", None)
            if allocator is not None and hasattr(allocator, "drain_pending"):
                allocator.drain_pending(wait=True)
        except Exception as e:
            logger.warning(f"Failed to drain pending allocator frees: {e}")

        # 5. Close thread-local cached REQ sockets (for the calling thread).
        #    Sockets cached in *other* threads are not directly accessible here
        #    because they live in per-thread ``threading.local()`` storage.
        #    They will be forcefully closed when ``zmq_ctx.term()`` is called
        #    in step 7 below, which is the intended cleanup path.
        cache: dict[str, zmq.Socket] = getattr(self._req_local, "cache", None)  # type: ignore[assignment]
        if cache:
            for addr, sock in cache.items():
                try:
                    sock.close(linger=0)
                except Exception:
                    pass  # Best-effort; zmq_ctx.term() below will reclaim
            cache.clear()

        # 6. Unregister memory from engine (if supported), SKIPPING any pool with
        #    active quarantined DMA/tickets so we never trigger RDMA MR UAF or invoke
        #    Mooncake C++ ScatterTransferOperation::Impl::~Impl() blocking wait().
        with self._local_buffers_lock:
            quarantined_tickets = list(self._l3_quarantined_tickets)
            self._l3_quarantined_tickets.clear()
        with self._base_rx_quarantine_lock:
            quarantined_base_bufs = list(self._base_rx_quarantined_buffers)
            for buf in quarantined_base_bufs:
                if hasattr(buf, "_released"):
                    buf._released = True
            self._base_rx_quarantined_buffers.clear()

        tx_slab_quarantined = bool(self._tx_slab is not None and self._tx_slab.stats().get("quarantined", 0) > 0)
        rx_slab_quarantined = bool(self._rx_slab is not None and self._rx_slab.stats().get("quarantined", 0) > 0)
        tx_has_quarantine = bool(quarantined_tickets) or tx_slab_quarantined
        rx_has_quarantine = bool(quarantined_base_bufs) or rx_slab_quarantined
        primary_quarantined = (tx_has_quarantine and (self._tx_pool is self.pool or self.can_put)) or (
            rx_has_quarantine and not self._rx_pool_separate
        )
        separate_rx_quarantined = self._rx_pool_separate and rx_has_quarantine

        try:
            if hasattr(self, "engine") and hasattr(self.engine, "unregister_memory"):
                if not primary_quarantined:
                    self.engine.unregister_memory(self.base_ptr)
                else:
                    logger.warning(
                        "Skipping unregister_memory for primary pool %#x due to quarantined DMA/tickets",
                        self.base_ptr,
                    )
                if self._rx_pool_separate and self._rx_pool is not None:
                    if not separate_rx_quarantined:
                        self.engine.unregister_memory(self._rx_pool.data_ptr())
                    else:
                        logger.warning(
                            "Skipping unregister_memory for separate RX pool %#x due to quarantined DMA",
                            self._rx_pool.data_ptr(),
                        )
        except Exception as e:
            logger.warning(f"Failed to unregister memory: {e}")

        if primary_quarantined or separate_rx_quarantined or quarantined_tickets:
            retained: list[Any] = []
            if primary_quarantined and getattr(self, "pool", None) is not None:
                retained.append(self.pool)
            if separate_rx_quarantined and self._rx_pool is not None:
                retained.append(self._rx_pool)
            retained.extend(quarantined_tickets)
            retained.extend(quarantined_base_bufs)
            if hasattr(self, "engine") and self.engine is not None:
                retained.append(self.engine)
            with _PROCESS_QUARANTINE_LOCK:
                _PROCESS_QUARANTINED_DMA.append(tuple(retained))

        # 7. Close ZMQ contexts (also reclaims sockets cached in other threads)
        try:
            if hasattr(self, "zmq_ctx"):
                self.zmq_ctx.term()
        except Exception as e:
            logger.warning(f"Failed to terminate ZMQ context: {e}")

        # 8. Release pool tensor reference (let GC handle actual deallocation)
        # Note: We set to None instead of del to avoid AttributeError on repeated access
        self.pool = None
        self._tx_pool = None
        self._rx_pool = None
        self._tx_slab = None
        self._rx_slab = None
        self._copy_streams.clear()
        self._copy_stream = None

        logger.info("MooncakeTransferEngineConnector closed.")

    # -------------------------------------------------------
    # Listener Logic
    # -------------------------------------------------------

    def _cleanup_stale_buffers(self) -> None:
        """Reclaim stale buffers not currently used by a transfer.

        Prevents permanent memory leaks when a receiver crashes or times out
        without ever pulling the data.
        """
        if self._use_rust_l3:
            self.reap_expired_pending()
            return
        if self.buffer_ttl_seconds <= 0:
            return
        now = _time_mod.monotonic()
        with self._local_buffers_lock:
            stale_keys = [
                k
                for k, v in self._local_buffers.items()
                if k not in self._in_flight_buffers and now - v[5] > self.buffer_ttl_seconds
            ]
            for k in stale_keys:
                self._forget_unread_locked(k)
                self._release_buffer_locked(k)
                logger.warning(f"TTL expired ({self.buffer_ttl_seconds}s): cleaned up stale buffer for {k}")

    def _zmq_listener_loop(self):
        assert self._sender_executor is not None
        socket = self.zmq_ctx.socket(zmq.ROUTER)
        try:
            socket.bind(f"tcp://{self.host}:{self.zmq_port}")
        except zmq.ZMQError as exc:
            # Any bind failure (EADDRINUSE, EADDRNOTAVAIL, EACCES, etc.)
            # is fatal for a sender — fail fast so __init__ propagates the error.
            # There is no silent receiver fallback; roles are explicitly assigned.
            logger.error(f"ZMQ bind failed on {self.host}:{self.zmq_port}: {exc} (errno={exc.errno})")
            self.can_put = False
            self._bind_error = exc
            self._listener_ready.set()
            return  # let __init__ propagate the error

        # Successfully bound - signal ready
        self._listener_ready.set()

        # Create inproc socket pair for worker thread notifications
        # This allows workers to wake up the listener immediately when done
        notify_addr = f"inproc://notify-{id(self)}"
        notify_recv = self.zmq_ctx.socket(zmq.PULL)
        notify_recv.bind(notify_addr)

        poller = zmq.Poller()
        poller.register(socket, zmq.POLLIN)
        poller.register(notify_recv, zmq.POLLIN)

        # Response queue and non-blocking scatter ticket queue for thread-safe socket operations
        response_queue: queue.Queue = queue.Queue()
        pending_tickets = self._l3_pending_tickets
        active_tickets: list[_PendingScatterTicket] = []
        self._l3_listener_active = True

        try:
            while not self._stop_event.is_set():
                try:
                    # Poll for incoming requests or notifications (short timeout while tickets are active)
                    poll_timeout_ms = 1 if active_tickets else 1000
                    events = dict(poller.poll(poll_timeout_ms))

                    # Process notifications (drain all)
                    if notify_recv in events:
                        while True:
                            try:
                                notify_recv.recv(zmq.NOBLOCK)
                            except zmq.Again:
                                break

                    # Adopt newly submitted non-blocking scatter tickets
                    while True:
                        try:
                            active_tickets.append(pending_tickets.get_nowait())
                        except queue.Empty:
                            break

                    # Non-blockingly poll in-flight scatter tickets via ticket.drain(0) (zero CUDA calls)
                    if active_tickets:
                        now_mono = _time_mod.monotonic()
                        still_active: list[_PendingScatterTicket] = []
                        for pending in active_tickets:
                            resp = self._poll_l3_scatter_ticket(pending, now_mono)
                            if resp is not None:
                                response_queue.put((pending.identity, resp))
                            else:
                                still_active.append(pending)
                        active_tickets = still_active

                    # Process any pending responses (non-blocking)
                    while True:
                        try:
                            identity, response = response_queue.get_nowait()
                            socket.send_multipart([identity, b"", response])
                        except queue.Empty:
                            break

                    # Periodic TTL cleanup (~every 10s)
                    now = _time_mod.monotonic()
                    if now - self._last_ttl_check >= 10.0:
                        self._last_ttl_check = now
                        self._cleanup_stale_buffers()

                    # Process incoming requests
                    if socket in events:
                        frames = socket.recv_multipart()
                        if len(frames) >= 2:
                            # Submit to thread pool
                            self._sender_executor.submit(
                                self._handle_pull_request,
                                response_queue,
                                notify_addr,
                                frames[0],
                                frames[-1],
                            )
                except zmq.ContextTerminated:
                    break
                except Exception:
                    logger.debug("Listener loop error", exc_info=True)
        finally:
            self._l3_listener_active = False
            self._drain_shutdown_l3_tickets(active_tickets)
            try:
                notify_recv.close(linger=0)
                socket.close(linger=0)
            except Exception:
                pass  # Best-effort cleanup during listener shutdown

    def _handle_pull_request(self, response_queue: queue.Queue, notify_addr: str, identity, payload):
        """
        Handle pull request or query request in worker thread.
        Results are put into response_queue and listener is notified via inproc.
        """
        try:
            if payload.startswith(QUERY_INFO):
                self._handle_query_request(response_queue, notify_addr, identity, payload[len(QUERY_INFO) :])
                return
            if payload.startswith(L3_PULL_REQ):
                self._handle_l3_pull_request(response_queue, notify_addr, identity, payload[len(L3_PULL_REQ) :])
                return

            # Normal RDMA transfer request
            meta: MooncakeAgentMetadata = msgspec.msgpack.decode(payload, type=MooncakeAgentMetadata)

            rejected = False
            with self._local_buffers_lock:
                item = None if meta.request_id in self._in_flight_buffers else self._local_buffers.get(meta.request_id)
                if item is not None:
                    src_addrs, src_lengths, _, _, _, _ = item
                    if (
                        not meta.dst_addrs
                        or not meta.lengths
                        or len(meta.dst_addrs) != len(src_addrs)
                        or len(meta.lengths) != len(src_lengths)
                        or any(addr <= 0 for addr in meta.dst_addrs)
                        or list(meta.lengths) != list(src_lengths)
                    ):
                        item = None
                        rejected = True
                    else:
                        self._forget_unread_locked(meta.request_id)
                        self._in_flight_buffers.add(meta.request_id)

            if rejected:
                logger.warning(
                    "Rejecting pull request for %s: invalid dst_addrs=%s or lengths=%s",
                    meta.request_id,
                    meta.dst_addrs,
                    meta.lengths,
                )
                response_queue.put((identity, TRANS_REJECTED))
                self._notify_listener(notify_addr)
                return

            if not item:
                response_queue.put((identity, TRANS_ERROR))
                self._notify_listener(notify_addr)
                return

            ret = None
            try:
                src_addrs, src_lengths, _, _, _, _ = item
                remote_session = f"{meta.remote_hostname}:{meta.remote_port}"

                # RDMA Write
                ret = self.engine.batch_transfer_sync_write(remote_session, src_addrs, meta.dst_addrs, src_lengths)
            finally:
                with self._local_buffers_lock:
                    self._in_flight_buffers.discard(meta.request_id)
                    if ret == 0:
                        self._release_buffer_locked(meta.request_id)

            if ret == 0:
                response_queue.put((identity, TRANS_DONE))
            else:
                logger.warning(
                    "RDMA write failed for %s to %s (ret=%s). Buffer retained for retry.",
                    meta.request_id,
                    remote_session,
                    ret,
                )
                response_queue.put((identity, TRANS_ERROR))

        except Exception as e:
            logger.error(f"Push failed: {e}")
            response_queue.put((identity, TRANS_ERROR))

        # Notify listener thread that response is ready
        self._notify_listener(notify_addr)

    def _pop_l3_matching_locked(self, request_id: str, slot: int, generation: int) -> None:
        cur = self._l3_entries.get(request_id)
        if cur is not None and cur[0] == slot and cur[1] == generation:
            self._l3_entries.pop(request_id, None)
            self._prune_l3_req_index_locked(cur[6], slot=slot, gen=generation)

    def _quarantine_tx_slot(self, request_id: str, slot: int, generation: int) -> None:
        quarantined = bool(self._tx_slab is not None and self._tx_slab.quarantine_slot(slot, generation))
        with self._local_buffers_lock:
            if quarantined:
                self._metrics["rust_l3_quarantined"] += 1
            self._pop_l3_matching_locked(request_id, slot, generation)

    def _complete_l3_pull_success(self, request_id: str, slot: int, generation: int, reader_id: int) -> None:
        assert self._tx_slab is not None
        outcome = self._tx_slab.ack_pull(slot, generation, reader_id)
        with self._local_buffers_lock:
            self._metrics["rust_l3_pulls"] += 1
            self._metrics["rust_l3_acks"] += 1
            if outcome == "released":
                self._pop_l3_matching_locked(request_id, slot, generation)

    @staticmethod
    def _resolve_l3_spans(
        req: L3PullRequest, src_base: int, payload_len: int
    ) -> tuple[list[int], list[int], list[int]] | None:
        """Resolve single-span or multi-span L3 transfer ranges, returning None if invalid."""
        if req.dst_addrs is None and req.lengths is None:
            if req.dst_addr <= 0 or req.length != payload_len or payload_len <= 0:
                return None
            return [src_base], [req.dst_addr], [payload_len]

        if not req.dst_addrs or not req.lengths or len(req.dst_addrs) != len(req.lengths):
            return None
        if any(addr <= 0 for addr in req.dst_addrs) or any(n <= 0 for n in req.lengths):
            return None
        total = sum(req.lengths)
        if total != payload_len or (req.length != 0 and req.length != payload_len):
            return None
        src_addrs: list[int] = []
        cursor = src_base
        for n in req.lengths:
            src_addrs.append(cursor)
            cursor += n
        return src_addrs, list(req.dst_addrs), list(req.lengths)

    def _submit_l3_scatter_write(
        self,
        submit_fn: Any,
        remote: str,
        src_addrs: list[int],
        dst_addrs: list[int],
        lengths: list[int],
    ) -> Any:
        """Submit a non-blocking multi-span scatter write matching Mooncake v0.3.14 signature."""
        local_offsets = [[0] for _ in lengths]
        remote_offsets = [[0] for _ in lengths]
        frag_lengths = [[n] for n in lengths]
        ticket = submit_fn(
            remote,
            list(src_addrs),
            list(lengths),
            list(dst_addrs),
            list(lengths),
            local_offsets,
            remote_offsets,
            frag_lengths,
        )
        with self._local_buffers_lock:
            self._metrics["rust_l3_scatter_submissions"] = self._metrics.get("rust_l3_scatter_submissions", 0) + 1
        return ticket

    def _drain_shutdown_l3_tickets(self, extra_tickets: list[_PendingScatterTicket] | None = None) -> None:
        """Drain any active or residual queued L3 scatter tickets during listener/connector teardown."""
        tickets: list[_PendingScatterTicket] = list(extra_tickets) if extra_tickets else []
        pending_q = getattr(self, "_l3_pending_tickets", None)
        if pending_q is not None:
            while True:
                try:
                    tickets.append(pending_q.get_nowait())
                except queue.Empty:
                    break
        for pending in tickets:
            try:
                code = _scatter_status_code(pending.ticket.drain(0))
            except Exception:
                code = _SCATTER_STATUS_FAILED_DRAINED
            if code == _SCATTER_STATUS_COMPLETED and self._tx_slab is not None:
                self._complete_l3_pull_success(pending.request_id, pending.slot, pending.generation, pending.reader_id)
            else:
                self._quarantine_tx_slot(pending.request_id, pending.slot, pending.generation)
                with self._local_buffers_lock:
                    self._l3_quarantined_tickets.append(pending.ticket)

    def _poll_l3_scatter_ticket(self, pending: _PendingScatterTicket, now_mono: float) -> bytes | None:
        """Non-blockingly poll a ScatterTransferTicket via ``drain(0)`` (zero CUDA calls)."""
        try:
            code = _scatter_status_code(pending.ticket.drain(0))
        except Exception as exc:
            logger.warning("L3 scatter ticket drain raised for %s: %s", pending.request_id, exc)
            code = _SCATTER_STATUS_FAILED_DRAINED

        if code == _SCATTER_STATUS_COMPLETED:
            self._complete_l3_pull_success(pending.request_id, pending.slot, pending.generation, pending.reader_id)
            return TRANS_DONE
        if code == _SCATTER_STATUS_FAILED_DRAINED:
            self._quarantine_tx_slot(pending.request_id, pending.slot, pending.generation)
            return TRANS_ERROR
        if now_mono >= pending.deadline:
            logger.warning("L3 scatter ticket timed out for %s; quarantining TX slot", pending.request_id)
            self._quarantine_tx_slot(pending.request_id, pending.slot, pending.generation)
            with self._local_buffers_lock:
                self._l3_quarantined_tickets.append(pending.ticket)
            return TRANS_ERROR
        return None

    def _handle_l3_pull_request(self, response_queue: queue.Queue, notify_addr: str, identity, payload) -> None:
        resp: bytes | None = TRANS_ERROR
        try:
            req: L3PullRequest = msgspec.msgpack.decode(payload, type=L3PullRequest)
            with self._local_buffers_lock:
                entry = self._l3_entries.get(req.request_id)
            valid = (
                self._tx_slab is not None
                and req.pool_id == self._tx_slab.pool_id
                and entry is not None
                and (entry[0], entry[1]) == (req.slot, req.generation)
                and self._resolve_l3_spans(req, 1, entry[4]) is not None
                and bool(req.remote_hostname)
                and 0 < req.remote_port <= 65535
                and 0 <= req.reader_id < 8
            )
            grant = self._tx_slab.begin_pull(req.slot, req.generation, req.reader_id) if valid else None
            if grant is None:
                resp = TRANS_REJECTED
            else:
                spans = self._resolve_l3_spans(req, int(grant[1]), int(grant[2]))
                assert spans is not None
                src_addrs, dst_addrs, lengths = spans
                remote = f"{req.remote_hostname}:{req.remote_port}"
                submit_fn = _get_scatter_write_fn(self.engine) if self._l3_use_scatter_ticket else None
                if submit_fn is not None:
                    size_to_ms = (int(grant[2]) // _TRANSFER_TIMEOUT_STEP_BYTES) * _TRANSFER_TIMEOUT_PER_STEP_MS
                    timeout_s = max(1, self._l3_transfer_timeout_ms + size_to_ms) / 1000.0
                    deadline = _time_mod.monotonic() + timeout_s
                    try:
                        ticket = self._submit_l3_scatter_write(submit_fn, remote, src_addrs, dst_addrs, lengths)
                        pending = _PendingScatterTicket(
                            ticket=ticket,
                            identity=identity,
                            request_id=req.request_id,
                            slot=req.slot,
                            generation=req.generation,
                            reader_id=req.reader_id,
                            deadline=deadline,
                        )
                        resp = self._poll_l3_scatter_ticket(pending, _time_mod.monotonic())
                        if resp is None:
                            if self._l3_listener_active and not self._stop_event.is_set():
                                self._l3_pending_tickets.put(pending)
                                self._notify_listener(notify_addr)
                                return
                            # Direct unit-test invocation without listener loop: non-blocking poll loop
                            while resp is None and not self._stop_event.is_set():
                                _time_mod.sleep(0.001)
                                resp = self._poll_l3_scatter_ticket(pending, _time_mod.monotonic())
                            if resp is None:
                                self._quarantine_tx_slot(req.request_id, req.slot, req.generation)
                                with self._local_buffers_lock:
                                    self._l3_quarantined_tickets.append(ticket)
                                resp = TRANS_ERROR
                    except Exception as exc:
                        logger.warning("L3 scatter write raised for %s to %s: %s", req.request_id, remote, exc)
                        self._quarantine_tx_slot(req.request_id, req.slot, req.generation)
                        resp = TRANS_ERROR
                else:
                    try:
                        ret = self.engine.batch_transfer_sync_write(remote, src_addrs, dst_addrs, lengths)
                    except Exception as exc:
                        logger.warning("L3 write raised for %s to %s: %s", req.request_id, remote, exc)
                        ret = -1
                    if ret == 0:
                        self._complete_l3_pull_success(req.request_id, req.slot, req.generation, req.reader_id)
                        resp = TRANS_DONE
                    else:
                        self._quarantine_tx_slot(req.request_id, req.slot, req.generation)
        except Exception as e:
            logger.error(f"L3 pull failed: {e}")
        response_queue.put((identity, resp if resp is not None else TRANS_ERROR))
        self._notify_listener(notify_addr)

    def _handle_query_request(self, response_queue: queue.Queue, notify_addr: str, identity, payload):
        """Handle metadata query request."""
        try:
            query: QueryRequest = msgspec.msgpack.decode(payload, type=QueryRequest)

            if self._use_rust_l3:
                with self._local_buffers_lock:
                    l3_item = self._l3_entries.get(query.request_id)
                if not l3_item:
                    response_queue.put((identity, INFO_NOT_FOUND))
                else:
                    resp = QueryResponse(
                        request_id=query.request_id,
                        data_size=l3_item[4],
                        is_fast_path=l3_item[5],
                        rdma_frame=l3_item[2],
                    )
                    response_queue.put((identity, msgspec.msgpack.encode(resp)))
                self._notify_listener(notify_addr)
                return

            with self._local_buffers_lock:
                item = self._local_buffers.get(query.request_id)

            if not item:
                response_queue.put((identity, INFO_NOT_FOUND))
            else:
                src_addrs, src_lengths, _, _, is_fast_path, _ = item

                resp = QueryResponse(
                    request_id=query.request_id,
                    data_size=src_lengths[0] if src_lengths else 0,
                    is_fast_path=is_fast_path,
                )
                response_queue.put((identity, msgspec.msgpack.encode(resp)))

        except Exception as e:
            logger.error(f"Query request failed: {e}")
            response_queue.put((identity, INFO_NOT_FOUND))

        self._notify_listener(notify_addr)

    def _notify_listener(self, notify_addr: str):
        """Send notification to wake up listener thread.

        Uses a per-worker-thread cached PUSH socket to avoid the overhead
        of creating/connecting/closing a socket on every call.
        """
        try:
            local = self._worker_local
            sock = getattr(local, "notify_socket", None)
            cached_addr = getattr(local, "notify_addr", None)
            if sock is None or cached_addr != notify_addr:
                # First call on this thread, or address changed – create socket
                if sock is not None:
                    sock.close(linger=0)
                sock = self.zmq_ctx.socket(zmq.PUSH)
                sock.connect(notify_addr)
                local.notify_socket = sock
                local.notify_addr = notify_addr
            sock.send(b"", zmq.NOBLOCK)
        except Exception:
            # Socket may be broken; clear cache so next call recreates it
            local.notify_socket = None
            local.notify_addr = None
