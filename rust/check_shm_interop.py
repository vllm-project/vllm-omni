# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import fcntl
import hashlib
import json
import os
import unittest
from contextlib import closing
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import _omni_connector as shm

PAYLOAD = bytes(range(256)) * 17


class ShmInterop(unittest.TestCase):
    def check_payload(self, data):
        self.assertEqual(len(data), len(PAYLOAD))
        self.assertEqual(data, PAYLOAD)

    def test_locked(self):
        for rust_writes in (False, True):
            with self.subTest(rust_writes=rust_writes), closing(SharedMemory(create=True, size=len(PAYLOAD))) as owner:
                try:
                    if rust_writes:
                        shm.locked_write(owner.name, PAYLOAD)
                        self.check_payload(bytes(owner.buf))
                    else:
                        owner.buf[:] = PAYLOAD
                        self.check_payload(shm.locked_read(owner.name, owner.size))
                finally:
                    owner.unlink()
                with self.assertRaises(FileNotFoundError):
                    shm.locked_read(owner.name, None)

    def test_atomic(self):
        scope = hashlib.sha256(os.urandom(16)).hexdigest()[:24]
        directory = f"/dev/shm/omni_shm_visible_{os.getuid()}_{scope}_locked_chunks"
        name = hashlib.sha256(b"chunk").hexdigest()
        path = Path(directory, name)
        os.mkdir(directory, 0o700)
        self.addCleanup(os.rmdir, directory)
        lease = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, lease)
        fcntl.flock(lease, fcntl.LOCK_SH)
        self.addCleanup(path.unlink, missing_ok=True)

        fd = os.open("/dev/shm", os.O_TMPFILE | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as writer:
            writer.write(PAYLOAD)
            writer.flush()
            os.link(f"/proc/self/fd/{fd}", path, src_dir_fd=fd, follow_symlinks=True)
        with self.assertRaises(FileExistsError):
            shm.publish_atomic(directory, name, b"duplicate")
        self.check_payload(shm.consume_atomic(directory, name))
        with self.assertRaises(FileNotFoundError):
            shm.consume_atomic(directory, name)

        shm.publish_atomic(directory, name, PAYLOAD)
        with path.open("rb") as reader:
            path.unlink()
            self.check_payload(reader.read())
        with self.assertRaises(FileNotFoundError):
            shm.consume_atomic(directory, name)


def kv_frame(layers, descriptors, body=b""):
    header = {"rid": "r", "bids": [], "meta": {}, "nl": layers, "td": descriptors}
    data = json.dumps(header, separators=(",", ":")).encode()
    return len(data).to_bytes(4, "big") + data + body, header


class KVFrames(unittest.TestCase):
    def test_empty_and_placeholders(self):
        slots = [{"n": "key_cache_0", "x": True}, {"n": "value_cache_0", "x": True}]
        for layers, descriptors in ((0, []), (1, slots)):
            with self.subTest(layers=layers):
                prefix, header = kv_frame(layers, descriptors)
                frame = shm.kv_pack(prefix, descriptors, [])
                self.assertEqual(frame, prefix)
                result = shm.kv_unpack(frame, header, {})
                self.assertEqual(result["request_id"], "r")
                self.assertEqual(result["layer_blocks"], {"key_cache": [None] * layers, "value_cache": [None] * layers})

    def test_invalid_frames(self):
        prefix, header = kv_frame(0, [])
        slot = {"n": "value_cache_0", "x": True}
        tensor = {"n": "key_cache_0", "o": 0, "b": 4, "d": "float32", "s": [1]}
        cases = [
            ("truncated KV header", (prefix[:3], header)),
            ("invalid KV header length", (prefix[:-1], header)),
            ("invalid KV layer count", kv_frame(1, [])),
            ("invalid or duplicate KV layer", kv_frame(1, [slot, slot])),
            ("invalid KV tensor offset", kv_frame(1, [{**tensor, "o": 1}, slot])),
            ("truncated KV tensor", kv_frame(1, [tensor, slot], b"\0" * 3)),
            ("trailing KV data", kv_frame(0, [], b"x")),
        ]
        for reason, (frame, parsed) in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, f"^{reason}$"):
                shm.kv_unpack(frame, parsed, {})


if __name__ == "__main__":
    unittest.main()
