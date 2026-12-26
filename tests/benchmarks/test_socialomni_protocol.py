# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import base64
import json
from collections import Counter
from contextlib import asynccontextmanager

import aiohttp
import pytest
from aiohttp import web

from benchmarks.socialomni import evaluate as entrypoint
from benchmarks.socialomni import protocol
from benchmarks.socialomni.client import run_phase
from benchmarks.socialomni.dataset import SocialOmniLevel1Sample
from benchmarks.socialomni.protocol import (
    parse_choice,
    request_chat_completion,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _level1(path: str = "/tmp/video.mp4") -> SocialOmniLevel1Sample:
    return SocialOmniLevel1Sample("one", path, "Who?", ("one", "two", "three", "four"), "A", "speaker_visible")


def _config(**overrides) -> entrypoint.SocialOmniEvalConfig:
    values = {
        "dataset_root": ".",
        "model": "qwen3-omni",
        "base_url": "http://localhost:8000",
        "mini": False,
        "max_samples": None,
        "max_concurrency": 1,
        "timeout_s": 30,
        "output_dir": "results",
    }
    values.update(overrides)
    return entrypoint.SocialOmniEvalConfig(**values)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Answer: A", "A"),
        ("\\boxed{B}", "B"),
        ("C", "C"),
        ("A or B", ""),
        ("Answer: A or B", ""),
        ("Answer: A/B", ""),
        ("Answer: A and B", ""),
        ("Answer: A. Answer: B", ""),
        ("\\boxed{A} or B", ""),
    ],
)
def test_choice_parser_is_strict(raw: str, expected: str) -> None:
    assert parse_choice(raw, ("A", "B", "C", "D")) == expected


@pytest.mark.parametrize("path", ["", "/", "/v1", "/v1/", "/v1/chat/completions", "/v1/chat/completions/"])
@pytest.mark.parametrize("suffix", ["", "?api-version=2026&token=a%2Fb&route=/"])
def test_chat_completions_url_preserves_query(path: str, suffix: str) -> None:
    assert protocol.chat_completions_url(f"https://example.com/gateway{path}{suffix}") == (
        f"https://example.com/gateway/v1/chat/completions{suffix}"
    )


@asynccontextmanager
async def _server(handler):
    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    server = web.AppRunner(app)
    await server.setup()
    try:
        site = web.TCPSite(server, "127.0.0.1", 0)
        await site.start()
        yield f"http://127.0.0.1:{server.addresses[0][1]}"
    finally:
        await server.cleanup()


def _completion(text, **extra):
    return web.json_response({"choices": [{"message": {"content": text}}], **extra})


@pytest.mark.asyncio
async def test_complete_protocol_over_http(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"before-query\x00after-query")
    seen = []

    async def completion(request):
        payload = await request.json()
        seen.append(payload)
        assert payload["mm_processor_kwargs"] == {"use_audio_in_video": True}
        assert payload["modalities"] == ["text"]
        content = payload["messages"][0]["content"]
        assert [part["type"] for part in content] == ["video_url", "text"]
        video_uri = content[0]["video_url"]["url"]
        media_type, encoded = video_uri.split(",", 1)
        assert media_type == "data:video/mp4;base64"
        expected = source.read_bytes()
        assert base64.b64decode(encoded, validate=True) == expected
        assert "private reference" not in json.dumps(payload)
        assert "videos" not in payload and "use_audio_in_video" not in payload
        assert content[1]["text"].endswith(
            "Reply only as Answer: X, where X is A, B, C, or D. Do not include an explanation."
        )
        text = "Answer: A"
        return _completion(text, usage={"prompt_tokens": 2, "completion_tokens": 1})

    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(entrypoint, "load_socialomni_level1_samples", lambda *a, **k: [_level1(str(source))])
    monkeypatch.setattr(
        entrypoint,
        "inspect_socialomni_dataset",
        lambda *a, **k: {
            "metadata_matches_expected_revision": False,
        },
    )
    async with _server(completion) as base_url:
        monkeypatch.setenv("PATH", str(tmp_path))
        result = await entrypoint.run_socialomni(
            _config(
                base_url=base_url,
                warmup=0,
            )
        )
    assert result["provenance"]["commit"] is None
    assert len(seen) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"choices": []},
        {"choices": [None]},
        {"choices": [{}]},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": 42}}]},
        {"choices": [{"message": {"content": [{"type": "text", "text": 42}]}}]},
    ],
)
async def test_malformed_completion_is_a_request_failure(body, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    async def completion(request):
        return web.json_response(body)

    async with _server(completion) as base_url:
        async with aiohttp.ClientSession() as session:
            result = await request_chat_completion(
                session,
                api_url=f"{base_url}/v1/chat/completions",
                payload={},
                request_id="response",
            )
    assert not result.is_success
    assert "invalid completion response" in result.error


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["", None, []])
async def test_empty_completion_remains_successful(content, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    async def completion(request):
        return _completion(content)

    async with _server(completion) as base_url:
        async with aiohttp.ClientSession() as session:
            result = await request_chat_completion(
                session,
                api_url=f"{base_url}/v1/chat/completions",
                payload={},
                request_id="response",
            )
    assert result.is_success
    assert result.text == ""
    assert result.error == ""


@pytest.mark.asyncio
async def test_phase_warmup_concurrency_order_and_failures(monkeypatch, capsys):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    active, peak = 0, 0
    seen: Counter[int] = Counter()

    async def completion(request):
        nonlocal active, peak
        item = (await request.json())["item"]
        seen[item] += 1
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.005 if item else 0.015)
        active -= 1
        return _completion(str(item)) if item != 2 else web.Response(status=400, text="bad input")

    async with _server(completion) as base_url:

        async def send(session, item):
            return await request_chat_completion(
                session,
                api_url=f"{base_url}/v1/chat/completions",
                payload={"item": item},
                request_id=str(item),
            )

        results, wall_s = await run_phase(
            [0, 1, 2],
            send,
            max_concurrency=2,
            timeout_s=5,
            description="requests",
        )
    assert seen == {0: 2, 1: 2, 2: 1}
    assert peak == 2
    assert [result.request_id for result in results] == ["0", "1", "2"]
    assert [result.is_success for result in results] == [True, True, False]
    assert results[-1].error == "HTTP 400"
    assert wall_s >= max(result.latency_s for result in results)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "requests: warming up 2 requests" in captured.err
    assert "requests: 0/3" in captured.err
    assert "requests: 3/3, 1 failed" in captured.err


def test_model_payload_embeds_video_bytes(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"\x00\xff\x80video content")
    payload = protocol.model_payload("qwen3-omni", "prompt", str(video), 8)
    video_part, text_part = payload["messages"][0]["content"]
    assert video_part["type"] == "video_url"
    media_type, encoded = video_part["video_url"]["url"].split(",", 1)
    assert media_type == "data:video/mp4;base64"
    assert base64.b64decode(encoded, validate=True) == video.read_bytes()
    assert text_part == {"type": "text", "text": "prompt"}
    assert payload["mm_processor_kwargs"] == {"use_audio_in_video": True}
    assert payload["modalities"] == ["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("directory", [False, True])
async def test_unreadable_media_is_request_failure(tmp_path, monkeypatch, directory):
    media = tmp_path if directory else tmp_path / "missing.mp4"

    async def unexpected_request(*args, **kwargs):
        pytest.fail("unreadable media must fail before an HTTP request")

    monkeypatch.setattr(protocol, "request_chat_completion", unexpected_request)
    send = protocol.make_level1_send_fn("qwen3-omni", "http://localhost:8000")
    async with aiohttp.ClientSession() as session:
        result = await send(session, _level1(str(media)))
    assert not result.is_success
    assert result.request_id == "one"
    assert result.error
    assert result.prompt_tokens == result.completion_tokens == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["prompt_tokens", "completion_tokens"])
@pytest.mark.parametrize("value", [True, -1, 1.5, "2", None])
async def test_invalid_usage_is_request_failure(monkeypatch, field, value):
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    async def completion(request):
        return _completion("A", usage={field: value})

    async with _server(completion) as base_url:
        async with aiohttp.ClientSession() as session:
            result = await request_chat_completion(
                session,
                api_url=f"{base_url}/v1/chat/completions",
                payload={},
                request_id="invalid",
            )
    assert not result.is_success
    assert "invalid token usage" in result.error
    assert result.prompt_tokens == result.completion_tokens == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("status,body", [(401, "secret-token"), (200, "secret-token"), (200, '["secret-token"]')])
async def test_error_responses_do_not_record_credentials(status, body, monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "secret-token")

    async def completion(request):
        assert request.headers["Authorization"] == "Bearer secret-token"
        return web.Response(status=status, text=body)

    async with _server(completion) as base_url:
        async with aiohttp.ClientSession() as session:
            result = await request_chat_completion(
                session,
                api_url=f"{base_url}/v1/chat/completions",
                payload={},
                request_id="credentials",
                api_key_env="TEST_API_KEY",
                max_attempts=1,
            )
    assert not result.is_success
    assert result.error
    assert "secret-token" not in result.error


@pytest.mark.asyncio
async def test_connection_error_does_not_record_url_credentials(monkeypatch):
    url = "https://user:password@example.com/v1/chat/completions?key=secret#token"

    def invalid_url(*args, **kwargs):
        raise aiohttp.InvalidURL(url)

    async with aiohttp.ClientSession() as session:
        monkeypatch.setattr(session, "post", invalid_url)
        result = await request_chat_completion(
            session, api_url=url, payload={}, request_id="invalid-url", max_attempts=1
        )
    assert not result.is_success
    assert result.error == "InvalidURL: https://example.com/v1/chat/completions"
