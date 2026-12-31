# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import fcntl
import hashlib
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


if __name__ == "__main__":
    unittest.main()
