# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import base64
import itertools
import random
import socket
import string
from functools import partial

import httpx
import pytest

from vllm_omni.entrypoints.openai import media_input
from vllm_omni.entrypoints.openai.errors import InvalidInputReferenceError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _layout(encoded: str, layout: str) -> str:
    if layout == "mime-crlf":
        return "".join(f"{encoded[i : i + 76]}\r\n" for i in range(0, len(encoded), 76))
    if layout == "spaced":
        return " ".join(encoded)
    if layout == "scattered":
        rng = random.Random(len(encoded))
        return "".join(rng.choice(["", *string.whitespace]) + char for char in encoded)
    return encoded


@pytest.mark.parametrize(
    "payload",
    ["!!!!", "not-valid-base64!!ab", "AB$CD", "QQ==!", "QUJD\u00a0", "QQ", "QQ=", "QUJD=", "QQ==QQ==", "QQ-_"],
)
def test_decode_base64_media_rejects_invalid_characters(payload):
    with pytest.raises(InvalidInputReferenceError, match="not valid base64"):
        media_input.decode_base64_media(payload, max_bytes=None, source="test")


@pytest.mark.parametrize("max_bytes", [None, 1024])
@pytest.mark.parametrize("char", ["$", "-", "_", "\u00a0", "\u2028"])
@pytest.mark.parametrize(
    "position",
    [
        pytest.param(0, id="start"),
        pytest.param(2, id="middle"),
        pytest.param(4, id="before-whitespace"),
        pytest.param(6, id="after-whitespace"),
        pytest.param(8, id="before-padding"),
        pytest.param(9, id="inside-padding"),
        pytest.param(10, id="end"),
    ],
)
def test_decode_base64_media_rejects_inserted_invalid_characters(position, char, max_bytes):
    valid = "QUJD\r\nRA=="
    with pytest.raises(InvalidInputReferenceError, match="not valid base64"):
        media_input.decode_base64_media(
            valid[:position] + char * 4 + valid[position:], max_bytes=max_bytes, source="test"
        )


class _NoWhitespaceRemoval(str):
    def translate(self, table):
        raise AssertionError("whitespace was removed before the ASCII check")


@pytest.mark.parametrize("payload", ["QUJ\u00a0", "\u2028QUJ"])
def test_decode_base64_media_rejects_non_ascii_before_decode(payload, mocker):
    decode = mocker.spy(media_input.base64, "b64decode")
    with pytest.raises(InvalidInputReferenceError, match="not valid base64"):
        media_input.decode_base64_media(_NoWhitespaceRemoval(payload), max_bytes=None, source="test")
    decode.assert_not_called()


def test_decode_base64_media_rejects_negative_limit():
    with pytest.raises(ValueError, match="non-negative"):
        media_input.decode_base64_media("QUJD", max_bytes=-1, source="test")


@pytest.mark.parametrize("max_bytes", [None, 1024])
@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("", "media data is empty"),
        (" \r\n\t\x0b\x0c", "media data is empty"),
        ("=", "not valid base64"),
        ("==", "not valid base64"),
        ("\r\n====\r\n", "not valid base64"),
    ],
)
def test_decode_base64_media_rejects_empty_or_padding_only(payload, message, max_bytes):
    with pytest.raises(InvalidInputReferenceError, match=message):
        media_input.decode_base64_media(payload, max_bytes=max_bytes, source="test")


@pytest.mark.parametrize("payload", ["UklGRjEyMzRXQVZF", "UklGRjEy\r\nMzRXQVZF"])
def test_decode_base64_media_accepts_valid_payload(payload):
    assert media_input.decode_base64_media(payload, max_bytes=None, source="test") == b"RIFF1234WAVE"


@pytest.mark.parametrize("payload", ["QUJDRA==", "QUJD", "QUI=", "QU\r\nI=\r\n", "Q U J D"])
def test_decode_base64_media_rejects_oversized_payload_before_decode(payload, mocker):
    decode = mocker.spy(media_input.base64, "b64decode")
    with pytest.raises(media_input.MediaInputTooLargeError):
        media_input.decode_base64_media(payload, max_bytes=1, source="test")
    decode.assert_not_called()


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ("QQ==", b"A"),
        ("QUI=", b"AB"),
        ("QUJD", b"ABC"),
        ("QUJD\r\nRA==\r\n", b"ABCD"),
        ("QUJDRA=\n=", b"ABCD"),
        (" Q U I = ", b"AB"),
    ],
)
def test_decode_base64_media_accepts_exact_limit(payload, expected):
    assert media_input.decode_base64_media(payload, max_bytes=len(expected), source="test") == expected


@pytest.mark.parametrize("layout", ["plain", "mime-crlf", "spaced", "scattered"])
def test_decode_base64_media_round_trips_against_the_decoded_size_limit(layout, mocker):
    rng = random.Random(12142)
    decode = mocker.spy(media_input.base64, "b64decode")
    for size in [*range(1, 13), *rng.sample(range(13, 4096), 24)]:
        payload = rng.randbytes(size)
        data = _layout(base64.b64encode(payload).decode(), layout)
        for max_bytes in (None, 0, 1, 2, 3, 4, size - 1, size, size + 1):
            if max_bytes is None or size <= max_bytes:
                assert media_input.decode_base64_media(data, max_bytes=max_bytes, source="test") == payload
                continue
            calls = decode.call_count
            with pytest.raises(media_input.MediaInputTooLargeError, match="size limit"):
                media_input.decode_base64_media(data, max_bytes=max_bytes, source="test")
            assert decode.call_count == calls


def test_decode_base64_media_limit_holds_for_any_base64_decoder(mocker):
    decode = mocker.patch.object(
        media_input.base64, "b64decode", side_effect=lambda data, validate: bytes(len(data.replace("=", "")) * 6 // 8)
    )
    for payload in ("QUJDQQ", "QUJDQUJDQ"):
        with pytest.raises(InvalidInputReferenceError, match="not valid base64"):
            media_input.decode_base64_media(payload, max_bytes=3, source="test")
    decode.assert_not_called()
    for length in range(1, 9):
        for chars in itertools.product("AQ=", repeat=length):
            for max_bytes in range(7):
                try:
                    decoded = media_input.decode_base64_media("".join(chars), max_bytes=max_bytes, source="test")
                except InvalidInputReferenceError:
                    continue
                assert len(decoded) <= max_bytes


@pytest.fixture
def install_transport(monkeypatch):
    def install(handler):
        client = partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
        monkeypatch.setattr(media_input.httpx, "AsyncClient", client)

    return install


def _address_info(address: str, port: int):
    if ":" in address:
        return (socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (address, port, 0, 0))
    return (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (address, port))


@pytest.mark.asyncio
async def test_media_request_uses_checked_ip_with_original_host(mocker, install_transport):
    resolve = mocker.patch.object(
        asyncio.get_running_loop(),
        "getaddrinfo",
        return_value=[_address_info("93.184.216.34", 8443), _address_info("1.1.1.1", 8443)],
    )
    attempted_hosts = []

    def handle(request):
        attempted_hosts.append(request.url.host)
        assert request.url.port == 8443
        assert request.url.raw_path == b"/asset?signature=a%2Fb"
        assert request.headers["host"] == "media.example.com:8443"
        assert request.extensions["sni_hostname"] == "media.example.com"
        if request.url.host == "93.184.216.34":
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, content=b"media")

    install_transport(handle)

    assert (
        await media_input.download_media_bytes(
            "https://media.example.com:8443/asset?signature=a%2Fb", max_bytes=5, source="reference"
        )
        == b"media"
    )
    resolve.assert_awaited_once_with("media.example.com", 8443, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    assert attempted_hosts == ["93.184.216.34", "1.1.1.1"]


@pytest.mark.asyncio
async def test_media_request_tries_backup_after_connect_timeout(mocker, install_transport):
    first_address = "2606:4700:4700::1111"
    backup_address = "93.184.216.34"
    mocker.patch.object(
        asyncio.get_running_loop(),
        "getaddrinfo",
        return_value=[
            _address_info(first_address, 443),
            _address_info("10.0.0.1", 443),
            _address_info(backup_address, 443),
        ],
    )
    attempted_hosts = []

    async def handle(request):
        attempted_hosts.append(request.url.host)
        if request.url.host == first_address:
            try:
                await asyncio.wait_for(asyncio.Event().wait(), request.extensions["timeout"]["connect"])
            except TimeoutError as exc:
                raise httpx.ConnectTimeout("connection timed out", request=request) from exc
        assert request.url.host == backup_address
        assert request.headers["host"] == "media.example.com"
        assert request.extensions["sni_hostname"] == "media.example.com"
        return httpx.Response(200, content=b"media")

    install_transport(handle)

    assert (
        await media_input.download_media_bytes(
            "https://media.example.com/asset", max_bytes=5, source="reference", timeout_s=0.4
        )
        == b"media"
    )
    assert attempted_hosts == [first_address, backup_address]


@pytest.mark.asyncio
@pytest.mark.parametrize("address", ["127.0.0.1", "10.0.0.1", "::1", "::ffff:10.0.0.1", "ff02::1"])
async def test_media_request_rejects_non_public_ip(mocker, install_transport, address):
    mocker.patch.object(asyncio.get_running_loop(), "getaddrinfo", return_value=[_address_info(address, 443)])
    install_transport(lambda request: pytest.fail("Non-public media addresses must not be contacted"))

    with pytest.raises(InvalidInputReferenceError, match="public IP address"):
        await media_input.download_media_bytes("https://media.example.com/asset", max_bytes=5, source="reference")


@pytest.mark.asyncio
async def test_redirect_media_request_checks_new_destination(mocker, install_transport):
    resolve = mocker.patch.object(
        asyncio.get_running_loop(),
        "getaddrinfo",
        side_effect=[[_address_info("93.184.216.34", 443)], [_address_info("10.0.0.1", 443)]],
    )
    contacted = []

    def handle(request):
        contacted.append(request.headers["host"])
        return httpx.Response(302, headers={"location": "https://private.example.com/asset"})

    install_transport(handle)

    with pytest.raises(InvalidInputReferenceError, match="public IP address"):
        await media_input.download_media_bytes(
            "https://media.example.com/asset", max_bytes=5, source="reference", follow_redirects=True
        )

    assert contacted == ["media.example.com"]
    assert [call.args[0] for call in resolve.await_args_list] == ["media.example.com", "private.example.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("location", "expect_cookies"),
    [
        pytest.param("/assets/media", True, id="same-origin"),
        pytest.param("/other/media", False, id="different-path"),
        pytest.param("https://cdn.media.example.com/assets/media", False, id="different-host"),
        pytest.param("https://media.example.com:8443/assets/media", False, id="different-port"),
        pytest.param("http://media.example.com/assets/media", False, id="different-scheme"),
    ],
)
async def test_redirect_media_cookies_follow_the_logical_origin_and_path(
    mocker, install_transport, location, expect_cookies
):
    mocker.patch.object(asyncio.get_running_loop(), "getaddrinfo", return_value=[_address_info("93.184.216.34", 443)])

    def handle(request):
        assert request.url.host == "93.184.216.34"
        if request.url.path == "/start":
            assert "cookie" not in request.headers
            return httpx.Response(
                302,
                headers=[
                    ("location", location),
                    ("set-cookie", "host_session=valid; Path=/assets"),
                    ("set-cookie", "domain_session=valid; Domain=media.example.com; Path=/assets"),
                ],
            )
        if expect_cookies:
            assert set(request.headers["cookie"].split("; ")) == {"host_session=valid", "domain_session=valid"}
        else:
            assert "cookie" not in request.headers
        return httpx.Response(200, content=b"media")

    install_transport(handle)

    assert (
        await media_input.download_media_bytes(
            "https://media.example.com/start", max_bytes=5, source="reference", follow_redirects=True
        )
        == b"media"
    )


@pytest.mark.asyncio
async def test_media_download_timeout_includes_address_resolution(monkeypatch, install_transport):
    async def resolve(*args, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    install_transport(lambda request: pytest.fail("Resolution must finish before connecting"))

    with pytest.raises(media_input.MediaInputTimeoutError):
        await media_input.download_media_bytes(
            "https://media.example.com/asset", max_bytes=5, source="reference", timeout_s=0.05
        )


@pytest.mark.asyncio
async def test_media_download_timeout_closes_a_stalled_body(mocker, install_transport):
    class StalledBody(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b"partial media"
            await asyncio.Event().wait()

        async def aclose(self):
            self.closed = True

    body = StalledBody()
    mocker.patch.object(asyncio.get_running_loop(), "getaddrinfo", return_value=[_address_info("93.184.216.34", 443)])
    install_transport(lambda request: httpx.Response(200, stream=body))

    with pytest.raises(media_input.MediaInputTimeoutError):
        await media_input.download_media_bytes(
            "https://media.example.com/asset", max_bytes=None, source="reference", timeout_s=0.05
        )

    assert body.closed
