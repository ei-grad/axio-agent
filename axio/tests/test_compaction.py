"""Tests for context compaction and AutoCompactStore."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest

from axio import notify
from axio.agent import Agent
from axio.blocks import TextBlock, ToolResultBlock, ToolUseBlock
from axio.compaction import AutoCompactStore, CompactionReport, compact_messages, estimate_tokens
from axio.context import MemoryContextStore
from axio.events import IterationEnd, Refusal, StreamEvent, TextDelta
from axio.exceptions import ContextOverflowError, StreamError
from axio.messages import InputProvenance, Message
from axio.testing import StubTransport, make_echo_tool, make_text_response, make_tool_use_response
from axio.tool import Tool
from axio.types import StopReason, Usage

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _msg(role: str = "user", text: str = "x") -> Message:
    return Message(role=role, content=[TextBlock(text=text)])  # type: ignore[arg-type]


def _fill(store: MemoryContextStore, n: int) -> None:
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        store._history.append(_msg(role, f"msg-{i}"))


def _tool_exchange(call_id: str, result: str) -> list[Message]:
    return [
        Message(role="assistant", content=[ToolUseBlock(id=call_id, name="shell", input={"command": "ls"})]),
        Message(role="user", content=[ToolResultBlock(tool_use_id=call_id, content=result)]),
    ]


def _agentic_history(task: str, exchanges: int, result: str = "out") -> list[Message]:
    """A task followed by tool round trips, the shape of a one-shot agent run."""
    history = [_msg("user", task)]
    for i in range(exchanges):
        history.extend(_tool_exchange(f"call_{i}", result))
    return history


def _texts(message: Message) -> list[str]:
    return [b.text for b in message.content if isinstance(b, TextBlock)]


@dataclass
class _Model:
    context_window: int


@dataclass
class RecordingTransport:
    """Answers every request with *reply* and keeps what each request carried."""

    reply: str = "summary"
    model: _Model = field(default_factory=lambda: _Model(context_window=100_000))
    requests: list[list[Message]] = field(default_factory=list)

    async def _events(self) -> AsyncIterator[StreamEvent]:
        yield TextDelta(0, self.reply)
        yield IterationEnd(1, StopReason.end_turn, Usage(10, 5))

    def stream(self, messages: list[Message], tools: list[Tool[Any]], system: str) -> AsyncIterator[StreamEvent]:
        self.requests.append(list(messages))
        return self._events()


class FailTransport:
    def stream(self, messages: list[Message], tools: list[Tool[Any]], system: str) -> AsyncIterator[StreamEvent]:
        raise RuntimeError("boom")


def _assert_well_formed(history: list[Message]) -> None:
    """Every tool result answers a call before it, and no two messages of a role touch."""
    calls: set[str] = set()
    for prev, cur in zip(history, history[1:], strict=False):
        assert prev.role != cur.role, (prev, cur)
    for message in history:
        for block in message.content:
            if isinstance(block, ToolUseBlock):
                calls.add(block.id)
            if isinstance(block, ToolResultBlock):
                assert block.tool_use_id in calls


# ---------------------------------------------------------------------------
# Delegation
# ---------------------------------------------------------------------------


class TestDelegation:
    async def test_append_get_history(self) -> None:
        inner = MemoryContextStore()
        store = AutoCompactStore(inner, StubTransport([]), max_tokens=999_999)
        msg = _msg()
        await store.append(msg)
        assert await store.get_history() == [msg]
        assert await inner.get_history() == [msg]

    async def test_session_id_delegates(self) -> None:
        inner = MemoryContextStore()
        store = AutoCompactStore(inner, StubTransport([]), max_tokens=999_999)
        assert store.session_id == inner.session_id

    async def test_clear_delegates(self) -> None:
        inner = MemoryContextStore()
        store = AutoCompactStore(inner, StubTransport([]), max_tokens=999_999)
        await store.append(_msg())
        await store.clear()
        assert await inner.get_history() == []

    async def test_close_delegates(self) -> None:
        closed: list[bool] = []

        class TrackClose(MemoryContextStore):
            async def close(self) -> None:
                closed.append(True)

        store = AutoCompactStore(TrackClose(), StubTransport([]), max_tokens=999_999)
        await store.close()
        assert closed == [True]

    async def test_get_set_context_tokens(self) -> None:
        inner = MemoryContextStore()
        store = AutoCompactStore(inner, StubTransport([]), max_tokens=999_999)
        await store.set_context_tokens(100, 50)
        assert await store.get_context_tokens() == (100, 50)
        assert await inner.get_context_tokens() == (100, 50)


# ---------------------------------------------------------------------------
# When it compacts
# ---------------------------------------------------------------------------


class TestTrigger:
    async def test_no_compaction_below_the_limit(self) -> None:
        inner = MemoryContextStore()
        _fill(inner, 20)
        store = AutoCompactStore(inner, RecordingTransport(), max_tokens=100_000, keep_recent=4)
        await store.add_context_tokens(50_000, 1_000)

        assert await store.make_room() is False
        assert len(await inner.get_history()) == 20

    async def test_compacts_when_the_reported_size_passes_the_limit(self) -> None:
        inner = MemoryContextStore()
        _fill(inner, 20)
        store = AutoCompactStore(inner, RecordingTransport(), max_tokens=100_000, keep_recent=4)
        await store.add_context_tokens(110_000, 1_000)

        assert await store.make_room() is True
        # summary + acknowledgement + the 4 recent messages
        assert len(await inner.get_history()) == 6

    async def test_counts_messages_appended_after_the_last_report(self) -> None:
        """Tool results land after the response that reported the size: they must count."""
        inner = MemoryContextStore(_agentic_history("task", 10))
        store = AutoCompactStore(inner, RecordingTransport(), max_tokens=100_000, keep_recent=4)
        await store.add_context_tokens(50_000, 100)
        await store.append_many(_tool_exchange("big", "x" * 200_000))

        assert await store.make_room() is True

    async def test_reporting_alone_never_compacts(self) -> None:
        """The summary request must not run in the middle of a streamed response."""
        transport = RecordingTransport()
        inner = MemoryContextStore()
        _fill(inner, 20)
        store = AutoCompactStore(inner, transport, max_tokens=10, keep_recent=4)
        await store.add_context_tokens(110_000, 1_000)

        assert transport.requests == []
        assert len(await inner.get_history()) == 20

    async def test_no_second_compaction_without_new_messages(self) -> None:
        transport = RecordingTransport()
        inner = MemoryContextStore()
        _fill(inner, 20)
        store = AutoCompactStore(inner, transport, max_tokens=1, keep_recent=4)

        assert await store.make_room() is True
        assert await store.make_room() is False
        assert len(transport.requests) == 1

    async def test_overflow_compacts_whatever_the_estimate(self) -> None:
        inner = MemoryContextStore()
        _fill(inner, 20)
        store = AutoCompactStore(inner, RecordingTransport(), max_tokens=999_999, keep_recent=4)

        assert await store.make_room(overflowed=True) is True
        assert len(await inner.get_history()) == 6

    async def test_limit_follows_the_model_window(self) -> None:
        transport = RecordingTransport(model=_Model(context_window=200_000))
        store = AutoCompactStore(MemoryContextStore(), transport)
        assert store.max_tokens == 150_000
        transport.model = _Model(context_window=100_000)
        assert store.max_tokens == 75_000

    def test_explicit_max_tokens_overrides_model(self) -> None:
        store = AutoCompactStore(MemoryContextStore(), RecordingTransport(), max_tokens=50_000)
        assert store.max_tokens == 50_000

    def test_fallback_when_no_model_attr(self) -> None:
        store = AutoCompactStore(MemoryContextStore(), StubTransport([]))
        assert store.max_tokens == int(128_000 * 0.75)

    async def test_without_threshold_only_an_overflow_compacts(self) -> None:
        inner = MemoryContextStore()
        _fill(inner, 20)
        store = AutoCompactStore(inner, RecordingTransport(), threshold=None, keep_recent=4)
        await store.add_context_tokens(10_000_000, 0)

        assert await store.make_room() is False
        assert await store.make_room(overflowed=True) is True

    def test_threshold_out_of_range_is_refused(self) -> None:
        with pytest.raises(ValueError):
            AutoCompactStore(MemoryContextStore(), StubTransport([]), threshold=0)


# ---------------------------------------------------------------------------
# What a compaction keeps
# ---------------------------------------------------------------------------


class TestCompactedHistory:
    async def test_summary_replaces_old_messages(self) -> None:
        inner = MemoryContextStore()
        _fill(inner, 14)
        store = AutoCompactStore(inner, RecordingTransport("Earlier work summary"), max_tokens=1, keep_recent=4)
        original = await inner.get_history()

        await store.make_room()

        history = await inner.get_history()
        assert "Earlier work summary" in _texts(history[0])[0]
        assert history[1].role == "assistant"
        assert history[2:] == original[-4:]

    async def test_task_survives_verbatim(self) -> None:
        task = "Add siem_s3_logged_time(source_type, key) returning DateTime64(3, 'UTC')."
        compacted = await compact_messages(_agentic_history(task, 10), RecordingTransport(), keep_recent=4)

        assert compacted is not None
        assert task in _texts(compacted[0])

    async def test_task_survives_repeated_compaction(self) -> None:
        task = "the original task"
        inner = MemoryContextStore(_agentic_history(task, 10))
        store = AutoCompactStore(inner, RecordingTransport(), max_tokens=1, keep_recent=4)
        await store.make_room()
        await store.append_many(_tool_exchange("later_1", "out") + _tool_exchange("later_2", "out"))
        await store.append_many(_tool_exchange("later_3", "out"))
        await store.make_room()

        history = await inner.get_history()
        assert task in _texts(history[0])
        assert sum(task in t for m in history for t in _texts(m)) == 1

    async def test_harness_notices_are_not_kept_as_requests(self) -> None:
        notice = Message(
            role="user",
            content=[TextBlock(text="background job finished")],
            provenance=InputProvenance(human_authored=False, source="notification", author="axio"),
        )
        history = [_msg("user", "task"), _msg("assistant", "ok"), notice, *_agentic_history("next", 6)[1:]]
        history.insert(4, _msg("assistant", "noted"))
        compacted = await compact_messages(history, RecordingTransport(), keep_recent=2)

        assert compacted is not None
        assert "background job finished" not in _texts(compacted[0])[1:]

    async def test_tool_calls_and_results_stay_paired(self) -> None:
        for keep in range(1, 9):
            compacted = await compact_messages(_agentic_history("task", 10), RecordingTransport(), keep_recent=keep)
            assert compacted is not None
            _assert_well_formed(compacted)

    async def test_large_recent_results_are_summarised_too(self) -> None:
        """keep_recent is a ceiling: recent output that would refill the window is summarised."""
        history = _agentic_history("task", 6, result="y" * 60_000)
        compacted = await compact_messages(
            history, RecordingTransport(model=_Model(context_window=50_000)), keep_recent=6
        )

        assert compacted is not None
        _assert_well_formed(compacted)
        assert compacted[-2:] == history[-2:]
        assert len(compacted) < 1 + 6

    async def test_summarizer_input_is_bounded(self) -> None:
        """A history larger than the window is summarised in parts that each fit."""
        transport = RecordingTransport(model=_Model(context_window=20_000))
        history = _agentic_history("task", 40, result="z" * 30_000)

        compacted = await compact_messages(history, transport, keep_recent=2)

        assert compacted is not None
        assert len(transport.requests) > 1
        for request in transport.requests:
            size = sum(len(t) for m in request for t in _texts(m))
            assert size < 20_000 * 3

    async def test_summary_failure_keeps_history(self) -> None:
        inner = MemoryContextStore()
        _fill(inner, 14)
        store = AutoCompactStore(inner, FailTransport(), max_tokens=1, keep_recent=4)

        assert await store.make_room() is False
        assert len(await inner.get_history()) == 14

    async def test_nothing_to_compact_in_a_short_history(self) -> None:
        inner = MemoryContextStore()
        _fill(inner, 3)
        store = AutoCompactStore(inner, RecordingTransport(), max_tokens=1, keep_recent=6)

        assert await store.make_room() is False
        assert len(await inner.get_history()) == 3

    async def test_billed_token_totals_survive(self) -> None:
        inner = MemoryContextStore()
        _fill(inner, 14)
        await inner.set_context_tokens(500_000, 20_000)
        store = AutoCompactStore(inner, RecordingTransport(), max_tokens=1, keep_recent=4)

        await store.make_room()

        assert await inner.get_context_tokens() == (500_000, 20_000)

    async def test_listener_hears_each_compaction(self) -> None:
        reports: list[CompactionReport] = []
        inner = MemoryContextStore()
        _fill(inner, 14)
        store = AutoCompactStore(inner, RecordingTransport(), max_tokens=1, keep_recent=4, on_compacted=reports.append)

        await store.make_room()
        await store.compact()

        assert [r.reason for r in reports] == ["threshold", "manual"]
        assert reports[0].messages_before == 14
        assert reports[0].messages_after == 6


class _CountingFailTransport:
    def __init__(self) -> None:
        self.calls = 0

    def stream(self, messages: list[Message], tools: list[Tool[Any]], system: str) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        raise RuntimeError("boom")


class _RefusingTransport:
    async def _events(self) -> AsyncIterator[StreamEvent]:
        yield Refusal(0, "I can't help with that.")
        yield IterationEnd(1, StopReason.refusal, Usage(10, 5))

    def stream(self, messages: list[Message], tools: list[Tool[Any]], system: str) -> AsyncIterator[StreamEvent]:
        return self._events()


class TestRobustness:
    async def test_the_agents_notifications_stay_queued(self) -> None:
        """The summarizer runs in the agent's context but must not take the agent's notifications."""
        previous = notify._resolver
        notify.set_owner_resolver(lambda: "agent-1")
        try:
            with notify.turn_scope("agent-1"):
                notify.post("background job finished", "agent-1")
                inner = MemoryContextStore()
                _fill(inner, 20)
                store = AutoCompactStore(inner, RecordingTransport(), max_tokens=1, keep_recent=4)

                assert await store.make_room() is True
                assert notify.drain("agent-1") == ["background job finished"]
        finally:
            notify.set_owner_resolver(previous)
            notify.discard("agent-1")

    async def test_an_interrupt_during_the_swap_keeps_a_history(self) -> None:
        cleared = asyncio.Event()
        release = asyncio.Event()

        class SlowClear(MemoryContextStore):
            async def clear(self) -> None:
                await super().clear()
                cleared.set()
                await release.wait()

        inner = SlowClear()
        _fill(inner, 20)
        store = AutoCompactStore(inner, RecordingTransport(), max_tokens=1, keep_recent=4)
        task = asyncio.create_task(store.make_room())
        await cleared.wait()
        task.cancel()
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(await inner.get_history()) == 6

    async def test_a_delegated_task_survives_verbatim(self) -> None:
        task = Message(
            role="user",
            content=[TextBlock(text="audit the retention manifests")],
            provenance=InputProvenance(human_authored=False, source="delegated-task", author="main"),
        )
        history = [task, *_agentic_history("unused", 10)[1:]]
        compacted = await compact_messages(history, RecordingTransport(), keep_recent=4)

        assert compacted is not None
        assert "audit the retention manifests" in _texts(compacted[0])

    async def test_a_failed_attempt_waits_for_new_messages(self) -> None:
        transport = _CountingFailTransport()
        inner = MemoryContextStore()
        _fill(inner, 20)
        store = AutoCompactStore(inner, transport, max_tokens=1, keep_recent=4)

        assert await store.make_room() is False
        assert await store.make_room() is False
        assert transport.calls == 1
        await store.append(_msg("user", "more"))
        assert await store.make_room() is False
        assert transport.calls == 2

    async def test_the_compacted_request_fits_beside_the_system_prompt(self) -> None:
        """Recent messages are budgeted against what the system prompt and tools leave."""
        transport = RecordingTransport(model=_Model(context_window=40_000))
        history = _agentic_history("task", 20, result="r" * 6_000)
        inner = MemoryContextStore(history)
        store = AutoCompactStore(inner, transport, keep_recent=20)
        await store.add_context_tokens(estimate_tokens(history) + 20_000, 100)

        assert await store.make_room() is True
        limit = store.max_tokens
        assert limit is not None
        assert store.estimate(await inner.get_history()) <= limit

    async def test_a_refused_summary_keeps_history(self) -> None:
        inner = MemoryContextStore()
        _fill(inner, 14)
        store = AutoCompactStore(inner, _RefusingTransport(), max_tokens=1, keep_recent=4)

        assert await store.make_room() is False
        assert len(await inner.get_history()) == 14


# ---------------------------------------------------------------------------
# Fork
# ---------------------------------------------------------------------------


class TestFork:
    async def test_fork_returns_auto_compact_store(self) -> None:
        inner = MemoryContextStore()
        _fill(inner, 4)
        store = AutoCompactStore(inner, StubTransport([]), max_tokens=77_000, keep_recent=3)

        forked = await store.fork()

        assert isinstance(forked, AutoCompactStore)
        assert forked.max_tokens == 77_000

    async def test_fork_isolation(self) -> None:
        inner = MemoryContextStore()
        _fill(inner, 4)
        store = AutoCompactStore(inner, StubTransport([]), max_tokens=999_999)

        forked = await store.fork()
        await forked.append(_msg(text="extra"))

        assert len(await store.get_history()) == 4
        assert len(await forked.get_history()) == 5

    async def test_fork_session_id_differs(self) -> None:
        store = AutoCompactStore(MemoryContextStore(), StubTransport([]), max_tokens=999_999)
        forked = await store.fork()
        assert forked.session_id != store.session_id


# ---------------------------------------------------------------------------
# With the agent loop
# ---------------------------------------------------------------------------


class _AgentTransport:
    """Main-agent responses from *script*; any request without tools is the summarizer's."""

    def __init__(self, script: Sequence[Sequence[StreamEvent | BaseException]]) -> None:
        self._main = StubTransport(script)
        self._summary = StubTransport([make_text_response("summary")])
        self.model = _Model(context_window=100_000)
        self.main_requests: list[list[Message]] = []

    def stream(self, messages: list[Message], tools: list[Tool[Any]], system: str) -> AsyncIterator[StreamEvent]:
        if not tools:
            return self._summary.stream(messages, tools, system)
        self.main_requests.append(list(messages))
        return self._main.stream(messages, tools, system)


_OVERFLOW = ContextOverflowError("OpenAI-compatible API error 400: exceed_context_size_error")


class TestAgentLoop:
    async def test_long_run_is_compacted_before_it_overflows(self) -> None:
        big = Usage(90_000, 10)
        transport = _AgentTransport(
            [
                make_tool_use_response(tool_id="c1", usage=big),
                make_tool_use_response(tool_id="c2", usage=big),
                make_tool_use_response(tool_id="c3", usage=big),
                make_text_response("done"),
            ]
        )
        store = AutoCompactStore(MemoryContextStore(), transport, max_tokens=50_000, keep_recent=2)
        agent = Agent(system="s", tools=[make_echo_tool()], transport=transport)

        assert await agent.run("the task", store) == "done"

        last_request = transport.main_requests[-1]
        assert "summary" in _texts(last_request[0])[0]
        assert any(t.endswith("the task") for t in _texts(last_request[0])[1:])

    async def test_overflow_is_compacted_and_retried_once(self) -> None:
        transport = _AgentTransport(
            [
                make_tool_use_response(tool_id="c1"),
                make_tool_use_response(tool_id="c2"),
                [_OVERFLOW],
                make_text_response("done"),
            ]
        )
        store = AutoCompactStore(MemoryContextStore(), transport, max_tokens=999_999, keep_recent=2)
        agent = Agent(system="s", tools=[make_echo_tool()], transport=transport)

        assert await agent.run("the task", store) == "done"
        assert len(transport.main_requests) == 4
        assert len(transport.main_requests[3]) < len(transport.main_requests[2])

    async def test_overflow_after_compaction_is_reported(self) -> None:
        transport = _AgentTransport(
            [
                make_tool_use_response(tool_id="c1"),
                make_tool_use_response(tool_id="c2"),
                [_OVERFLOW],
            ]
        )
        store = AutoCompactStore(MemoryContextStore(), transport, max_tokens=999_999, keep_recent=2)
        agent = Agent(system="s", tools=[make_echo_tool()], transport=transport)

        with pytest.raises(StreamError, match="exceed_context_size_error"):
            await agent.run("the task", store)
        assert len(transport.main_requests) == 4

    async def test_overflow_without_a_compacting_store_is_reported(self) -> None:
        transport = _AgentTransport([[_OVERFLOW]])
        agent = Agent(system="s", tools=[make_echo_tool()], transport=transport)

        with pytest.raises(ContextOverflowError):
            await agent.run("the task", MemoryContextStore())
        assert len(transport.main_requests) == 1

    async def test_overflow_text_from_any_transport_is_recognised(self) -> None:
        untyped = StreamError("Anthropic API error 400: prompt is too long: 210000 tokens > 200000 maximum")
        transport = _AgentTransport(
            [
                make_tool_use_response(tool_id="c1"),
                make_tool_use_response(tool_id="c2"),
                [untyped],
                make_text_response("done"),
            ]
        )
        store = AutoCompactStore(MemoryContextStore(), transport, max_tokens=999_999, keep_recent=2)
        agent = Agent(system="s", tools=[make_echo_tool()], transport=transport)

        assert await agent.run("the task", store) == "done"
