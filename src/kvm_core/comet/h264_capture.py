"""Still capture for Comets whose snapshot endpoint returns raw H.264.

The RMQ1 (firmware V1.8.7) answers GET /api/streamer/snapshot with a lone
Annex-B H.264 delta frame labelled image/jpeg, and HTTP 500 when a preview is
requested. A delta frame cannot be decoded alone, so open a short-lived
/api/media/ws stream, which starts at a keyframe, and decode from there.
"""
from __future__ import annotations

import asyncio
import io
import json
import ssl
import time

import av
import websockets

# Served by the separate kvmd-media daemon, so it is not in the pinned kvmd route
# inventory (docs/reference/glkvm-api/http-endpoints.csv).
MEDIA_WS_PATH = "/api/media/ws"
ANNEX_B = b"\x00\x00\x00\x01"
NAL_SPS = 7
CAPTURE_TIMEOUT_S = 6.0
# Decode slightly past the keyframe so the still is live, not a cached keyframe.
SETTLE_S = 0.15


def is_h264(data: bytes) -> bool:
    return data.startswith(ANNEX_B)


def _encode_jpeg(frame: av.VideoFrame, max_width: int | None, quality: int) -> bytes:
    image = frame.to_image()
    if max_width and image.width > max_width:
        image = image.resize((max_width, max(1, round(image.height * max_width / image.width))))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=quality)
    return out.getvalue()


async def _read_frame(ws_url: str, headers: dict[str, str], ssl_context: ssl.SSLContext | None):
    async with websockets.connect(
        ws_url, ssl=ssl_context, max_size=8 * 1024 * 1024, open_timeout=5.0,
        close_timeout=1.0, additional_headers=headers,
    ) as ws:
        decoder = None
        frame = None
        settled_at = 0.0
        while True:
            try:
                timeout = None if frame is None else max(0.0, settled_at - time.monotonic())
                message = await asyncio.wait_for(ws.recv(), timeout)
            except asyncio.TimeoutError:
                return frame
            if isinstance(message, str):
                if json.loads(message).get("event_type") == "media":
                    await ws.send(json.dumps({
                        "event_type": "start",
                        "event": {"type": "video", "format": "h264"},
                    }))
                continue
            start = message.find(ANNEX_B)
            if start < 0:
                continue
            data = message[start:]
            if decoder is None:
                if data[4] & 0x1F != NAL_SPS:
                    continue  # wait for a keyframe
                decoder = av.CodecContext.create("h264", "r")
                decoder.thread_count = 1
            for decoded in decoder.decode(av.Packet(data)):
                if frame is None:
                    settled_at = time.monotonic() + SETTLE_S
                frame = decoded
            if frame is not None and time.monotonic() >= settled_at:
                return frame


async def capture_jpeg(
    ws_url: str,
    headers: dict[str, str],
    ssl_context: ssl.SSLContext | None,
    max_width: int | None = None,
    quality: int = 90,
) -> bytes:
    frame = await asyncio.wait_for(_read_frame(ws_url, headers, ssl_context), CAPTURE_TIMEOUT_S)
    return await asyncio.to_thread(_encode_jpeg, frame, max_width, quality)
