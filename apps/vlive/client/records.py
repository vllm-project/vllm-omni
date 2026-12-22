# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Private local logs. The diagnostic stream contains metadata only."""

import json
import os
import stat
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from apps.vlive.core.context import TaskContext

LOGS = Path.home() / "Library/Logs/vLive"


def private(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Expected private vLive directory")
    return path


def trace(event, **fields):
    print(
        json.dumps(dict(event=event, ns=time.monotonic_ns(), **fields), separators=(",", ":")),
        file=sys.stdout,
        flush=True,
    )


def pipe_reply(text):
    path = os.getenv("VLIVE_AGENT_PIPE")
    if not path:
        return
    try:
        fd = os.open(path, os.O_NONBLOCK | os.O_WRONLY | os.O_NOFOLLOW)
        try:
            s = os.fstat(fd)
            data = (json.dumps({"model_reply": text}, ensure_ascii=False) + "\n").encode()
            if (
                stat.S_ISFIFO(s.st_mode)
                and s.st_uid == os.getuid()
                and not s.st_mode & 0o077
                and len(data) <= os.fpathconf(fd, "PC_PIPE_BUF")
            ):
                os.write(fd, data)
        finally:
            os.close(fd)
    except OSError:
        trace("pipe_unavailable")


class Records:
    def __init__(self, port, transcribe, remember):
        self.id = uuid4().hex
        self.context = TaskContext([])
        self.history = []
        self.log = self.path = None
        self.saved = set()
        if transcribe:
            self.log = private(LOGS / "Transcripts") / (self.id + ".jsonl")
            self.log.touch(mode=0o600, exist_ok=False)
            if remember:
                self.path = private(Path.home() / "Library/Application Support/vLive/Memory") / f"solo-{port}.json"
                if self.path.exists():
                    with os.fdopen(os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
                        info = os.fstat(f.fileno())
                        if (
                            not stat.S_ISREG(info.st_mode)
                            or info.st_uid != os.getuid()
                            or info.st_mode & 0o077
                            or info.st_size > 65536
                        ):
                            raise PermissionError("Invalid task history")
                        self.context = TaskContext(json.load(f))
                        self.history = list(self.context.rows.values())

    def update(self, packet, **fields):
        if not self.log or type(packet) is not int or packet <= 0:
            return
        if "text" in fields and packet not in self.saved:
            with os.fdopen(os.open(self.log, os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW), "a") as f:
                print(
                    json.dumps(
                        dict(trace_id=self.id, voice_packet=packet, text=fields["text"], ns=time.monotonic_ns())
                    ),
                    file=f,
                )
            trace("transcription", trace_id=self.id, voice_packet=packet, saved=True)
            self.saved.add(packet)

        if not self.path or fields.pop("kind", None) == "noise":
            return
        self.context.record(packet, **{k: v for k, v in fields.items() if isinstance(v, str)})
        rows = [dict(packet=k, **row) for k, row in sorted(self.context.rows.items()) if row.get("text")]
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
            f.write(json.dumps(rows, ensure_ascii=False).encode())
        os.replace(f.name, self.path)
