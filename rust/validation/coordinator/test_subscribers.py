# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib.util
import threading
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("zmq"), "live subscriber suite needs pyzmq")
class RestartTest(unittest.TestCase):
    def test_connect_cannot_reuse_a_pre_disconnect_publication(self):
        from check_subscribers import Correlator

        raw = {"replicas": [], "timestamp": 1.0}
        tap = SimpleNamespace(lock=threading.Lock(), accepted={"old": (raw, raw)}, rejected=set())
        lines = [{"event": "connected"}]

        def expect(predicate, label, timeout):
            for event in lines:
                if predicate(event):
                    return
            raise TimeoutError(label)

        corr = Correlator(SimpleNamespace(expect=expect), tap)
        corr.observe(dict(raw, event="snapshot", digest="old"))
        corr.observe({"event": "disconnected"})
        with self.assertRaises(TimeoutError):
            corr.wait(lambda payload: True, "recovery")

        new = dict(raw, timestamp=2.0)
        tap.accepted["new"] = (new, new)
        lines.append(dict(new, event="snapshot", digest="new"))
        self.assertEqual(corr.wait(lambda p: True, "recovery"), new)
