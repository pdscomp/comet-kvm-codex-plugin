"""Snapshot fallback for Comets that return raw H.264 instead of JPEG."""
import asyncio
import io
import json
import time
from fractions import Fraction

import av
import httpx
import pytest
from aiohttp import web
from PIL import Image

from src.kvm_core.comet.client import CometCaptureError, CometClient

DELTA = b"\x00\x00\x00\x01\x21\xe0\x01\x80"


def h264_keyframe() -> bytes:
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height, enc.pix_fmt = 1280, 720, "yuv420p"
    enc.time_base = Fraction(1, 30)
    enc.options = {"tune": "zerolatency", "preset": "ultrafast"}
    frame = av.VideoFrame.from_image(Image.new("RGB", (1280, 720), (200, 30, 30)))
    return b"".join(bytes(p) for p in [*enc.encode(frame), *enc.encode(None)])


async def capture(media_frames, **kwargs):
    tokens = []

    async def snapshot(request):
        if "preview" in request.query:
            return web.Response(status=500, text="boom")
        return web.Response(body=DELTA, content_type="image/jpeg")

    async def media(request):
        tokens.append(request.headers.get("Token"))
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps({"event_type": "media", "event": {}}))
        assert (await ws.receive_json())["event_type"] == "start"
        for data in media_frames:
            await ws.send_bytes(b"\x01\x01" + data)
        await ws.receive()
        return ws

    app = web.Application()
    app.router.add_get("/api/streamer/snapshot", snapshot)
    app.router.add_get("/api/media/ws", media)
    runner = web.AppRunner(app, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    client = CometClient(f"http://127.0.0.1:{runner.addresses[0][1]}")
    client.http = httpx.AsyncClient()
    client.auth_token = "token-123"
    try:
        return await client.get_screenshot(**kwargs), client, tokens
    finally:
        await client.http.aclose()
        await runner.cleanup()


@pytest.mark.parametrize("kwargs,size", [
    ({"preview": False}, (1280, 720)),
    ({"preview": True, "max_width": 640}, (640, 360)),
])
def test_h264_snapshot_is_decoded_to_jpeg(kwargs, size):
    data, client, tokens = asyncio.run(capture([DELTA, h264_keyframe()], **kwargs))
    image = Image.open(io.BytesIO(data))
    assert image.format == "JPEG" and image.size == size
    r, g, b = image.getpixel((10, 10))
    assert r > 150 and g < 80 and b < 80
    assert client.last_capture_ok is True
    assert tokens == ["token-123"]


def test_stream_without_keyframe_raises_capture_error(monkeypatch):
    monkeypatch.setattr("src.kvm_core.comet.h264_capture.CAPTURE_TIMEOUT_S", 0.3)
    with pytest.raises(CometCaptureError):
        asyncio.run(capture([DELTA], preview=False))


@pytest.mark.parametrize("warming,expected", [(True, b"live"), (False, b"placeholder")])
def test_placeholder_is_waited_out_only_during_warmup(monkeypatch, warming, expected):
    monkeypatch.setattr("src.kvm_core.comet.client.STREAMER_WARMUP_POLL_S", 0)
    replies = [("false", b"placeholder"), ("false", b"placeholder"), ("true", b"live")]

    def handler(request):
        online, body = replies.pop(0)
        return httpx.Response(200, content=body, headers={"x-ustreamer-online": online})

    async def scenario():
        client = CometClient("https://comet.test")
        client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        client.warmup_until = time.monotonic() + 5 if warming else 0.0
        async with client.http:
            return await client.get_screenshot(preview=False)

    assert asyncio.run(scenario()) == expected
