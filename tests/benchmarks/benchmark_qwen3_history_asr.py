# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Time Qwen3-Omni history calibration against a local, fixed-delay ASR stub.

Run on each revision with python tests/benchmarks/benchmark_qwen3_history_asr.py.
The times include the four-slot queue, WAV encoding, HTTP and prefix matching.
"""

import asyncio
import statistics
import time

from aiohttp import web

from vllm_omni.engine.duplex.session.history_calibration import HeardTextSnapshot
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_asr import QwenAsrCalibration


async def transcribe(request: web.Request) -> web.Response:
    await request.read()
    await asyncio.sleep(0.070)
    return web.json_response({"text": "keep your original file"})


async def main() -> None:
    app = web.Application()
    app.router.add_post("/v1/audio/transcriptions", transcribe)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/audio/transcriptions"
        calibrate = QwenAsrCalibration(url, "history-asr", timeout_s=1.0)
        snapshot = HeardTextSnapshot("test", "Keep your original files safe.", bytes(6 * 16000 * 4), 16000, 6000)
        for concurrency in (1, 4, 16):
            elapsed = []
            for _ in range(6):
                start = time.perf_counter()
                results = await asyncio.gather(*(calibrate(snapshot) for _ in range(concurrency)))
                elapsed.append((time.perf_counter() - start) * 1000)
                assert results == [len("Keep your")] * concurrency
            print(f"{concurrency=} warmup_ms={elapsed[0]:.2f} median_ms={statistics.median(elapsed[1:]):.2f}")
            print("batch_ms:", [round(ms, 2) for ms in elapsed[1:]])
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
