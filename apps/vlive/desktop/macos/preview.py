# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional read-only attachment to the #13125 loopback server."""

import argparse
import asyncio
import secrets
from pathlib import Path


async def serve(document: Path, web_root: Path):
    try:
        from aiohttp import web

        from ..serve import application
    except ImportError as exc:
        raise SystemExit("Web preview requires the #13125 bridge and aiohttp") from exc
    from .observe import Observer

    observer = Observer(document)
    key = secrets.token_urlsafe(32)
    runner = web.AppRunner(application(web_root, observer, key), access_log=None, shutdown_timeout=1)
    try:
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        print(f"http://127.0.0.1:{runner.addresses[0][1]}/#{key}", flush=True)
        while not observer.revoked:
            await asyncio.sleep(0.1)
    finally:
        observer.stop()
        await asyncio.to_thread(observer.revoke)
        await runner.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Share a single TextEdit document with a trusted local Web checkout")
    parser.add_argument("document", type=Path)
    parser.add_argument("--web-root", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(serve(args.document, args.web_root))
