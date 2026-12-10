# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Read ready immutable speaker features from another local replica of the same engine."""

import hashlib
import os
import tempfile
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import regex as re
import torch
from safetensors.torch import load_file, save_file
from vllm.logger import init_logger

logger = init_logger(__name__)
_RUNTIME = re.compile(r"runtime-ref-[0-9a-f]{24}-[0-9]+\Z")


def _cleanup_peer_features(
    writer: ThreadPoolExecutor,
    active_link: Path,
    directory: Path,
    local: tempfile.TemporaryDirectory,
) -> None:
    on_writer = threading.current_thread() in getattr(writer, "_threads", ())
    try:
        writer.shutdown(wait=not on_writer, cancel_futures=True)
    except RuntimeError:
        writer.shutdown(wait=False, cancel_futures=True)
    try:
        if active_link.is_symlink() and active_link.resolve() == directory.resolve():
            active_link.unlink(missing_ok=True)
    except OSError:
        pass
    local.cleanup()


class PeerFeatures:
    def __init__(self, root: Path, replica: int, limit: int):
        self.root = root
        self.local = tempfile.TemporaryDirectory(prefix=f"worker-{replica}-", dir=root)
        self.directory = Path(self.local.name)
        # Instance-specific discovery link so a retiring worker cannot unlink a
        # replacement worker's link if their lifetimes overlap for the same replica ID.
        self.active_link = root / f"active-{self.directory.name}"
        link = self.directory / "new-link"
        link.symlink_to(self.directory)
        link.replace(self.active_link)
        self.limit = limit
        self.owners = {}
        self.pending = 0
        self._closed = False
        self.lock = threading.Lock()
        self.writer = ThreadPoolExecutor(1, thread_name_prefix="minicpm-reference-copy")
        self.hits = 0
        self._finalizer = weakref.finalize(
            self, _cleanup_peer_features, self.writer, self.active_link, self.directory, self.local
        )

    @classmethod
    def for_engine(cls, model, profile, limit):
        private = os.environ.get("VLLM_OMNI_PRIVATE_MPS_ROOT")
        replica = os.environ.get("VLLM_OMNI_REPLICA_ID")
        if not private or not replica or not replica.isdigit() or limit <= 0:
            return None
        scope = hashlib.sha256(repr((os.path.realpath(model), profile)).encode()).hexdigest()[:24]
        try:
            root = Path(private) / f"minicpm-ref-{scope}"
            root.mkdir(mode=0o700, exist_ok=True)
            return cls(root, int(replica), limit)
        except OSError as exc:
            logger.debug("Local reference exchange unavailable: %s", exc)
            return None

    def read(self, key, device):
        if not _RUNTIME.fullmatch(key):
            return None
        try:
            peers = sorted(p for p in self.root.glob("active-*") if p.name != self.active_link.name)
        except OSError as exc:
            logger.debug("Ignoring unavailable peer directory: %s", exc)
            return None
        values = None
        for peer in peers:
            try:
                values = load_file(str(peer / key), device="cpu")
                break
            except FileNotFoundError:
                continue
            except Exception as exc:
                logger.debug("Ignoring unavailable peer reference: %s", exc)
                continue
        if values is None:
            return None
        from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import _h2d_async

        self.hits += 1
        if self.hits in (1, 100, 250, 500):
            logger.info("MiniCPM-o reused %d ready peer reference features", self.hits)
        return tuple(_h2d_async(values[name], device) for name in ("tokens", "speaker", "mel"))

    def publish(self, key, tensors):
        if not _RUNTIME.fullmatch(key):
            return
        with self.lock:
            if self._closed or self.pending >= self.limit or key in self.owners:
                return
            self.pending += 1
            token = self.owners[key] = object()
        try:
            host = {}
            for name, value in zip(("tokens", "speaker", "mel"), tensors, strict=True):
                host[name] = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
                host[name].copy_(value, non_blocking=True)
            ready = torch.cuda.current_stream(tensors[0].device).record_event()
            self.writer.submit(self._finish, key, token, host, ready)
        except (RuntimeError, OSError) as exc:
            with self.lock:
                self.pending -= 1
                if self.owners.get(key) is token:
                    self.owners.pop(key, None)
            logger.debug("Could not stage a peer reference: %s", exc)

    def _finish(self, key, token, host, ready):
        temporary = None
        try:
            ready.synchronize()
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as file:
                temporary = Path(file.name)
            save_file(host, str(temporary))
            with self.lock:
                if not self._closed and self.owners.get(key) is token:
                    temporary.replace(self.directory / key)
        except Exception as exc:
            with self.lock:
                if self.owners.get(key) is token:
                    self.owners.pop(key, None)
            logger.debug("Could not publish peer reference: %s", exc)
        finally:
            try:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("Could not remove temporary peer reference %s: %s", temporary, exc)
            finally:
                with self.lock:
                    self.pending -= 1

    def evict(self, key):
        if _RUNTIME.fullmatch(key):
            with self.lock:
                self.owners.pop(key, None)
                try:
                    (self.directory / key).unlink(missing_ok=True)
                except OSError as exc:
                    logger.debug("Could not unlink peer reference %s: %s", key, exc)

    def close(self) -> None:
        with self.lock:
            if self._closed:
                return
            self._closed = True
            self.owners.clear()
        self._finalizer()
