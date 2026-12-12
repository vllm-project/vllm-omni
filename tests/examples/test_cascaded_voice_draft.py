# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import asyncio
import unittest

import pytest

from examples.online_serving.cascaded_voice import draft

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


async def collect(drafts, text):
    return [phrase async for phrase in drafts.commit(text)]


class DraftTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.calls = []
        self.history = []

    def request(self, text):
        return {"messages": self.history, "input": text, "temperature": 0}

    async def phrases(self, request):
        self.calls.append(request)
        yield request["input"]

    def make(self, phrases=None, after=64, stable=0):
        d = draft.Drafts(self.request, phrases or self.phrases, after, stable)
        self.addAsyncCleanup(d.close)
        return d

    async def test_wait_for_endpoint(self):
        d = self.make(after=0)
        d.partial("old")
        d.frame(900)
        await asyncio.sleep(0)
        self.assertEqual(self.calls, [])
        self.assertEqual(await collect(d, "final"), ["final"])
        self.assertEqual((d.started, d.discarded, d.reused), (0, 0, False))
        with self.assertRaises(RuntimeError):
            await collect(d, "again")

    async def test_stable_text_and_pause_threshold(self):
        d = self.make(stable=100)
        with pytest.MonkeyPatch.context() as monkeypatch:
            now = 5.0
            monkeypatch.setattr(draft, "monotonic", lambda: now)
            d.partial("a")
            now = 5.08
            d.partial("ab")
            d.frame(128)
            now = 5.15
            d.partial("ab")
            d.frame(160)
            self.assertEqual(d.started, 0)
            now = 5.20
            d.frame(192)
            d.frame(224)
        await asyncio.sleep(0)
        self.assertEqual(d.started, 1)
        self.assertEqual(await collect(d, "ab"), ["ab"])
        self.assertTrue(d.reused)
        self.assertEqual(len(self.calls), 1)

    async def test_resume_cancels_and_ignores_late_phrase(self):
        entered = asyncio.Event()
        late = asyncio.Event()

        async def phrases(request):
            if request["input"] == "old":
                entered.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    late.set()
                    yield "stale after cancel"
            else:
                yield "correct"

        d = self.make(phrases)
        d.partial("old")
        d.frame(64)
        await entered.wait()
        d.frame(0)
        d.frame(64)
        self.assertEqual(d.started, 1)
        await late.wait()
        d.partial("new")
        d.frame(96)
        self.assertEqual(await collect(d, "new"), ["correct"])
        self.assertEqual((d.started, d.discarded, d.reused), (2, 1, True))

    async def test_revision_is_immediate_and_two_attempts_per_turn(self):
        d = self.make()
        for text in ("one", "two", "three"):
            d.partial(text)
            d.frame(100)
            await asyncio.sleep(0)
        self.assertEqual(d.discarded, 2)
        self.assertEqual(await collect(d, "three"), ["three"])
        self.assertEqual([r["input"] for r in self.calls], ["one", "two", "three"])
        self.assertFalse(d.reused)

    async def test_mutated_history_changes_full_effective_request(self):
        d = self.make()
        d.partial("same")
        d.frame(64)
        self.history.append({"role": "user", "content": "extra context"})
        await asyncio.sleep(0)
        self.assertEqual(await collect(d, "same"), ["same"])
        self.assertEqual(self.calls[0]["messages"], [])
        self.assertEqual(self.calls[1]["messages"], self.history)
        self.assertEqual((d.discarded, d.reused), (1, False))

    async def test_inflight_zero_output_candidate(self):
        ready = asyncio.Event()
        finish = asyncio.Event()

        async def phrases(_):
            ready.set()
            await finish.wait()
            yield "one"
            yield "two"

        d = self.make(phrases)
        d.partial("live")
        d.frame(64)
        await ready.wait()
        result = asyncio.create_task(collect(d, "live"))
        await asyncio.sleep(0)
        self.assertFalse(result.done())
        finish.set()
        self.assertEqual(await result, ["one", "two"])
        self.assertTrue(d.reused)

    async def test_failure_with_buffered_text_before_commit_retries(self):
        done = asyncio.Event()
        calls = []

        async def phrases(_):
            calls.append(1)
            if len(calls) == 1:
                yield "private only"
                done.set()
                raise OSError("truncated SSE")
            yield "fresh"

        d = self.make(phrases)
        d.partial("same")
        d.frame(64)
        await done.wait()
        self.assertEqual(await collect(d, "same"), ["fresh"])
        self.assertEqual((d.discarded, d.reused), (1, False))

    async def test_empty_candidate_and_failed_fresh_report_error(self):
        calls = []

        async def phrases(_):
            calls.append(1)
            if len(calls) == 1:
                yield " "
                return
            raise OSError("unavailable")

        d = self.make(phrases)
        d.partial("same")
        d.frame(64)
        with self.assertRaisesRegex(OSError, "unavailable"):
            await collect(d, "same")
        self.assertEqual(len(calls), 2)
        self.assertFalse(d.reused)

    async def test_failure_while_waiting_for_first_phrase_retries_sealed_body(self):
        fail = asyncio.Event()
        requests = []

        async def phrases(request):
            requests.append(request)
            if len(requests) == 1:
                await fail.wait()
                raise OSError("early disconnect")
            yield "from sealed input"

        d = self.make(phrases)
        d.partial("same")
        d.frame(64)
        reply = asyncio.create_task(collect(d, "same"))
        await asyncio.sleep(0)
        self.history.append({"role": "user", "content": "later turn"})
        fail.set()
        self.assertEqual(await reply, ["from sealed input"])
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(requests[1]["messages"], [])

    async def test_empty_fresh_response_reports_failure(self):
        async def empty(_):
            yield "  "

        d = self.make(empty)
        with self.assertRaisesRegex(RuntimeError, "without a speakable phrase"):
            await collect(d, "hello")

    async def test_failure_after_release_never_replays(self):
        finish = asyncio.Event()
        calls = []

        async def phrases(_):
            calls.append(1)
            yield "heard"
            await finish.wait()
            raise OSError("truncated")

        d = self.make(phrases)
        d.partial("same")
        d.frame(64)
        public = d.commit("same")
        self.assertEqual(await anext(public), "heard")
        finish.set()
        with self.assertRaisesRegex(OSError, "truncated"):
            await anext(public)
        self.assertEqual(len(calls), 1)
        self.assertTrue(d.reused)

    async def test_close_waits_for_source_cleanup(self):
        started = asyncio.Event()
        closed = asyncio.Event()

        async def phrases(_):
            try:
                started.set()
                await asyncio.Future()
                yield "unused"
            finally:
                closed.set()

        d = self.make(phrases)
        d.partial("x")
        d.frame(64)
        await started.wait()
        await d.close()
        self.assertTrue(closed.is_set())
        self.assertEqual(d.discarded, 1)

    async def test_close_preserves_cancelled_producer_cleanup(self):
        entered, cleaning, finish, cleaned = (asyncio.Event() for _ in range(4))

        async def phrases(_):
            try:
                entered.set()
                await asyncio.Future()
                yield "unreachable"
            finally:
                cleaning.set()
                await finish.wait()
                cleaned.set()

        d = self.make(phrases)
        d.partial("old")
        d.frame(64)
        await entered.wait()
        d.partial("new")
        await cleaning.wait()
        closers = [asyncio.create_task(d.close()) for _ in range(2)]
        await asyncio.sleep(0)
        self.assertTrue(all(not task.done() for task in closers))
        finish.set()
        await asyncio.gather(*closers)
        self.assertTrue(cleaned.is_set())
        self.assertEqual(d.discarded, 1)

    async def test_known_error_drops_remaining_buffer_after_release(self):
        finish, failed = asyncio.Event(), asyncio.Event()
        calls = []

        async def phrases(_):
            calls.append(1)
            yield "released"
            await finish.wait()
            yield "buffered"
            failed.set()
            raise OSError("content filter")

        d = self.make(phrases)
        d.partial("same")
        d.frame(64)
        public = d.commit("same")
        self.assertEqual(await anext(public), "released")
        finish.set()
        await failed.wait()
        with self.assertRaisesRegex(OSError, "content filter"):
            await anext(public)
        self.assertEqual(len(calls), 1)

    async def test_matching_draft_without_first_phrase_retries_once_on_timeout(self):
        entered, cancelled = asyncio.Event(), asyncio.Event()
        calls = []

        async def phrases(request):
            calls.append(request)
            if len(calls) == 1:
                entered.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()
            yield "fresh"

        d = self.make(phrases)
        d.partial("same")
        d.frame(64)
        await entered.wait()
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(draft, "DRAFT_FIRST_PHRASE_TIMEOUT_S", 0.01)
            self.assertEqual(await asyncio.wait_for(collect(d, "same"), 1), ["fresh"])
        self.assertTrue(cancelled.is_set())
        self.assertEqual(calls, [self.request("same")] * 2)
        self.assertEqual((d.started, d.discarded, d.reused), (1, 1, False))

    async def test_empty_final_discards_private_output(self):
        d = self.make()
        d.partial("x")
        d.frame(64)
        self.assertEqual(await collect(d, " "), [])
        self.assertEqual(d.discarded, 1)
        self.assertFalse(d.reused)
