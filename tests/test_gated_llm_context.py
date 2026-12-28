#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for :class:`GatedLLMContextAggregator` (issue #6864 regression)."""

import pytest

from pipecat.frames.frames import LLMContextFrame, StartFrame, TextFrame
from pipecat.processors.aggregators.gated_llm_context import GatedLLMContextAggregator
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.sync.event_notifier import EventNotifier


@pytest.mark.asyncio
async def test_start_frame_is_pushed_downstream_once():
    # A StartFrame handled by the first branch must not also fall through to
    # the default branch and be pushed a second time (issue #6864).
    await run_test(
        GatedLLMContextAggregator(notifier=EventNotifier()),
        frames_to_send=[TextFrame(text="Hello")],
        expected_down_frames=[StartFrame, TextFrame],
        ignore_start=False,
    )


@pytest.mark.asyncio
async def test_context_that_arrives_during_a_release_is_kept():
    notifier = EventNotifier()
    aggregator = GatedLLMContextAggregator(notifier=notifier)
    first, second = LLMContext(), LLMContext()

    @aggregator.event_handler("on_before_push_frame")
    async def on_before_push_frame(aggregator, frame):
        if isinstance(frame, LLMContextFrame) and frame.context is first:
            await aggregator.process_frame(
                LLMContextFrame(context=second), FrameDirection.DOWNSTREAM
            )
            await notifier.notify()

    @aggregator.event_handler("on_after_process_frame")
    async def on_after_process_frame(aggregator, frame):
        if isinstance(frame, LLMContextFrame) and frame.context is first:
            await notifier.notify()

    down, _ = await run_test(
        aggregator,
        frames_to_send=[LLMContextFrame(context=first), SleepFrame()],
        expected_down_frames=[LLMContextFrame, LLMContextFrame],
    )

    assert down[0].context is first
    assert down[1].context is second
