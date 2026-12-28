#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json

import pytest
from websockets.asyncio.server import serve

from pipecat.frames.frames import ErrorFrame, TTSSpeakFrame, TTSStoppedFrame
from pipecat.services.resembleai.tts import ResembleAITTSService
from pipecat.tests.utils import SleepFrame, run_test


@pytest.mark.asyncio
async def test_resembleai_reconnects_when_server_closes():
    """A clean server close ends the receive loop and the service reconnects."""
    connections = 0

    async def handler(ws):
        nonlocal connections
        connections += 1
        if connections == 1:
            await ws.close()
        else:
            await ws.wait_closed()

    async with serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        service = ResembleAITTSService(
            api_key="test-key",
            settings=ResembleAITTSService.Settings(voice="test-voice"),
            url=f"ws://127.0.0.1:{port}",
            reconnect_backoff_min_wait=0,
            reconnect_backoff_max_wait=0,
        )

        await run_test(service, frames_to_send=[SleepFrame(sleep=1.0)])

    assert connections == 2


@pytest.mark.asyncio
async def test_resembleai_error_ends_the_request():
    """A failed request reports one error and its stop doesn't wait for a timeout."""

    async def handler(ws):
        async for message in ws:
            request_id = json.loads(message)["request_id"]
            await ws.send(
                json.dumps(
                    {
                        "type": "error",
                        "request_id": request_id,
                        "error_name": "BadRequest",
                        "message": "no",
                        "status_code": 400,
                    }
                )
            )

    async with serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        service = ResembleAITTSService(
            api_key="test-key",
            settings=ResembleAITTSService.Settings(voice="test-voice"),
            url=f"ws://127.0.0.1:{port}",
            stop_frame_timeout_s=60,
        )

        down, up = await asyncio.wait_for(
            run_test(service, frames_to_send=[TTSSpeakFrame(text="Hello."), SleepFrame(sleep=1.0)]),
            timeout=20,
        )

    assert sum(isinstance(frame, TTSStoppedFrame) for frame in down) == 1
    errors = [frame.error for frame in up if isinstance(frame, ErrorFrame)]
    assert sum("BadRequest" in error for error in errors) == 1
