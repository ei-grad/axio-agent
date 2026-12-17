"""Context compaction: summarise old history to stay within token limits."""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from . import notify
from ._asyncio import shield_until_done
from .agent import Agent
from .blocks import (
    AudioBlock,
    ImageBlock,
    ProviderBlock,
    ReasoningBlock,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    VideoBlock,
)
from .context import ContextStore, MemoryContextStore, SessionInfo
from .events import Error, Refusal, TextDelta
from .messages import InputProvenance, Message
from .transport import CompletionTransport

logger = logging.getLogger(__name__)


#: Characters per token assumed when sizing history: low on purpose, since code and JSON
#: tokenise denser than prose and an overestimate only compacts a little early.
CHARS_PER_TOKEN = 3
#: Used when the transport does not say how large its model's window is.
DEFAULT_CONTEXT_WINDOW = 128_000
#: Tokens one image, audio or video block is assumed to take.
_MEDIA_TOKENS = 1_000

#: Shares of the context window, in characters, for what one compaction produces and reads.
_SUMMARIZER_INPUT_SHARE = 0.5
_RECENT_SHARE = 0.3
_REQUESTS_SHARE = 0.15

#: How much of one tool call's arguments and one tool result the summarizer sees.
_ARGUMENT_CHARS = 1_000
_RESULT_CHARS = 2_000

_SUMMARY_SOURCE = "compaction-summary"
#: Provenance sources of a task one agent hands another (axio-tools-agents): the delegated
#: agent's instructions, kept verbatim like a person's.
TASK_SOURCES = frozenset({"delegated-task", "local-agent-prompt", "peer"})

DEFAULT_COMPACTION_PROMPT = (
    "You are compacting the working history of an AI agent so that it can continue its task"
    " in a fresh context. You will be given the earlier part of the session as a transcript,"
    " in which long tool arguments and results are clipped. Write a handoff for the agent that"
    " continues the work:\n"
    "- the task, and every constraint or preference the user stated;\n"
    "- what has been done: files read or changed (with paths), commands run and what they"
    " showed, decisions made and why;\n"
    "- facts the rest of the work depends on: names, values, errors, test results;\n"
    "- the current state and the next steps, including approaches that were tried and failed.\n"
    "Keep exact paths, identifiers and numbers. Drop chatter and repeated output. Do not continue"
    " the work and do not address the user. Write at most about 1500 words."
)


@dataclass(frozen=True, slots=True)
class CompactionReport:
    """What one compaction did, for a caller that shows or logs it."""

    reason: Literal["threshold", "overflow", "manual"]
    messages_before: int
    messages_after: int
    estimated_tokens_before: int
    estimated_tokens_after: int


def message_chars(message: Message) -> int:
    """Approximate size of *message* as sent to a provider, in characters."""
    total = 0
    for block in message.content:
        match block:
            case TextBlock(text=text) | ReasoningBlock(text=text):
                total += len(text)
            case ToolUseBlock(name=name, input=args):
                total += len(name) + len(json.dumps(args, ensure_ascii=False, default=str))
            case ToolResultBlock(content=content):
                total += _result_chars(content)
            case ImageBlock() | AudioBlock() | VideoBlock():
                total += _MEDIA_TOKENS * CHARS_PER_TOKEN
            case ProviderBlock(data=data):
                total += len(json.dumps(data, ensure_ascii=False, default=str))
    return total


def estimate_tokens(messages: list[Message]) -> int:
    return sum(message_chars(m) for m in messages) // CHARS_PER_TOKEN


def _result_chars(content: str | list[TextBlock | ImageBlock | AudioBlock | VideoBlock]) -> int:
    if isinstance(content, str):
        return len(content)
    return sum(len(b.text) if isinstance(b, TextBlock) else _MEDIA_TOKENS * CHARS_PER_TOKEN for b in content)


def _result_text(content: str | list[TextBlock | ImageBlock | AudioBlock | VideoBlock]) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b.text if isinstance(b, TextBlock) else f"[{type(b).__name__}]" for b in content)


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n[... {len(text) - limit} characters omitted ...]\n{text[-tail:]}"


def _is_summary(message: Message) -> bool:
    return message.provenance is not None and message.provenance.source == _SUMMARY_SOURCE


def _is_request(message: Message) -> bool:
    """A message giving the agent its work, as opposed to tool results and harness notices."""
    if message.role != "user" or _is_summary(message):
        return False
    if any(isinstance(b, ToolResultBlock) for b in message.content):
        return False
    provenance = message.provenance
    return provenance is None or provenance.human_authored or provenance.source in TASK_SOURCES


def _text(message: Message) -> str:
    return "\n".join(b.text for b in message.content if isinstance(b, TextBlock)).strip()


def _transcript_entry(message: Message, tool_names: dict[str, str]) -> str:
    if _is_summary(message):
        return f"[summary of the history before this point]\n{_text_blocks(message)[0]}"
    lines: list[str] = []
    for block in message.content:
        match block:
            case TextBlock(text=text) if text.strip():
                lines.append(f"[{message.role}] {text}")
            case ToolUseBlock(id=call_id, name=name, input=args):
                tool_names[call_id] = name
                rendered = json.dumps(args, ensure_ascii=False, default=str)
                lines.append(f"[tool call: {name}] {_clip(rendered, _ARGUMENT_CHARS)}")
            case ToolResultBlock(tool_use_id=call_id, content=content, is_error=is_error):
                label = "tool error" if is_error else "tool result"
                name = tool_names.get(call_id, "unknown tool")
                lines.append(f"[{label}: {name}] {_clip(_result_text(content), _RESULT_CHARS)}")
            case ImageBlock() | AudioBlock() | VideoBlock():
                lines.append(f"[{message.role} attached {type(block).__name__.removesuffix('Block').lower()}]")
    return "\n".join(lines)


def _text_blocks(message: Message) -> list[str]:
    return [b.text for b in message.content if isinstance(b, TextBlock)]


def _requests(old: list[Message]) -> list[str]:
    """The user's own messages from *old*, oldest first, carried over from earlier summaries."""
    found: list[str] = []
    for message in old:
        if _is_summary(message):
            found.extend(_text_blocks(message)[1:])
        elif _is_request(message) and (text := _text(message)):
            found.append(text)
    return found


def _fit_requests(requests: list[str], budget: int) -> tuple[list[str], int]:
    """Keep the first request and the most recent ones within *budget* characters."""
    if sum(len(r) for r in requests) <= budget:
        return requests, 0
    first = _clip(requests[0], budget // 3)
    kept: list[str] = []
    used = len(first)
    for request in reversed(requests[1:]):
        if used + len(request) > budget:
            break
        kept.append(request)
        used += len(request)
    kept.reverse()
    return [first, *kept], len(requests) - 1 - len(kept)


def _chunks(entries: list[str], budget: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for entry in entries:
        entry = _clip(entry, budget)
        if current and size + len(entry) > budget:
            chunks.append("\n\n".join(current))
            current, size = [], 0
        current.append(entry)
        size += len(entry) + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks


async def _summarize(chunks: list[str], transport: CompletionTransport, system_prompt: str) -> str:
    """Summarise *chunks* in order, each request carrying the summary of the ones before it."""
    summary = ""
    for chunk in chunks:
        earlier = f"Summary of the session before this part:\n{summary}\n\n" if summary else ""
        request = Message(
            role="user",
            content=[TextBlock(text=f"{earlier}Transcript:\n{chunk}\n\nWrite the handoff now.")],
            provenance=InputProvenance(human_authored=False, source="compaction-request", author="axio"),
        )
        agent = Agent(system=system_prompt, transport=transport, max_iterations=1)
        parts: list[str] = []
        # Detached: run in the caller's context, the summarizer would otherwise drain the
        # notifications queued for the agent whose history it is summarising.
        with notify.detached():
            async for event in agent.run_stream_messages([request], MemoryContextStore()):
                match event:
                    case TextDelta(delta=delta):
                        parts.append(delta)
                    case Refusal():
                        raise ValueError("the summarizer refused")
                    case Error(exception=exc):
                        raise exc
        summary = "".join(parts).strip()
        if not summary:
            raise ValueError("the summarizer returned no text")
    return summary


def _find_safe_boundary(history: list[Message], keep_recent: int) -> int:
    """Return a split index that never separates a tool_use from its tool_result."""
    split = len(history) - keep_recent
    while split > 0 and any(isinstance(b, ToolResultBlock) for b in history[split].content):
        split -= 1
    return split


def _recent_boundary(history: list[Message], keep_recent: int, budget: int) -> int:
    """Split before at most *keep_recent* messages that fit in *budget* characters.

    The last exchange is kept whatever its size: the model needs it to continue.
    """
    split = _find_safe_boundary(history, keep_recent)
    if split <= 0:
        return split
    last = _find_safe_boundary(history, 1)
    while split < last:
        if sum(message_chars(m) for m in history[split:]) <= budget:
            break
        nxt = split + 1
        while nxt < last and any(isinstance(b, ToolResultBlock) for b in history[nxt].content):
            nxt += 1
        split = nxt
    return split


def _context_window(transport: CompletionTransport) -> int:
    model = getattr(transport, "model", None)
    window = getattr(model, "context_window", 0) if model is not None else 0
    return window if isinstance(window, int) and window > 0 else DEFAULT_CONTEXT_WINDOW


async def compact_messages(
    history: list[Message],
    transport: CompletionTransport,
    *,
    keep_recent: int = 6,
    system_prompt: str = DEFAULT_COMPACTION_PROMPT,
    context_window: int | None = None,
) -> list[Message] | None:
    """Replace the older part of *history* with a summary, keeping recent messages verbatim.

    The user's own messages from the summarised part are kept word for word beside the summary,
    so the task statement survives any number of compactions. Returns ``None`` when there is
    nothing old enough to summarise or the summary could not be made.
    """
    window_chars = (context_window or _context_window(transport)) * CHARS_PER_TOKEN
    split = _recent_boundary(history, keep_recent, int(window_chars * _RECENT_SHARE))
    if split <= 0:
        return None
    old, recent = history[:split], history[split:]

    tool_names: dict[str, str] = {}
    entries = [entry for m in old if (entry := _transcript_entry(m, tool_names))]
    if not entries:
        return None
    try:
        summary = await _summarize(
            _chunks(entries, int(window_chars * _SUMMARIZER_INPUT_SHARE)), transport, system_prompt
        )
    except Exception:  # noqa: BLE001 - any failure leaves the history as it was, which still works
        logger.warning("Context compaction failed, keeping original history", exc_info=True)
        return None

    requests, omitted = _fit_requests(_requests(old), int(window_chars * _REQUESTS_SHARE))
    header = "The earlier part of this session was compacted. Summary of it:\n\n" + summary
    if requests:
        header += "\n\nThe user's own messages from that part follow verbatim, one per block, oldest first."
        if omitted:
            header += f" {omitted} of them, between the first and the ones shown, did not fit and are left out."
    compacted = [
        Message(
            role="user",
            content=[TextBlock(text=header), *(TextBlock(text=r) for r in requests)],
            provenance=InputProvenance(human_authored=False, source=_SUMMARY_SOURCE, author="axio"),
        )
    ]
    if recent[0].role == "user":
        # Two user messages in a row are merged or refused, depending on the provider.
        compacted.append(Message(role="assistant", content=[TextBlock(text="Understood, context restored.")]))
    return [*compacted, *recent]


async def compact_context(
    context: ContextStore,
    transport: CompletionTransport,
    *,
    keep_recent: int = 6,
    system_prompt: str = DEFAULT_COMPACTION_PROMPT,
) -> list[Message] | None:
    """Summarize old messages from *context*, keeping recent ones verbatim.

    Returns a compacted message list ready to populate a fresh store, or ``None`` if there is
    nothing to compact or the summary failed. See :func:`compact_messages`.
    """
    return await compact_messages(
        await context.get_history(), transport, keep_recent=keep_recent, system_prompt=system_prompt
    )


CompactionListener = Callable[[CompactionReport], Awaitable[None] | None]


class AutoCompactStore(ContextStore):
    """Delegating ``ContextStore`` wrapper that compacts the inner store before a request
    that would not fit.  Works with any ``ContextStore`` backend - ``MemoryContextStore``,
    ``SQLiteContextStore``, etc.

    The limit defaults to 75 % of ``transport.model.context_window``, read at every check so
    that a model switch moves it (128 000 when the transport has no model). Pass
    ``max_tokens`` to fix it, or ``threshold=None`` to compact only when the provider
    refuses a request or :meth:`compact` is called.

    The agent calls :meth:`make_room` before every request. The store estimates the request
    from the ``input_tokens`` the last response reported plus the messages appended since,
    and compacts when the estimate passes the limit. When the provider rejects a request as
    too long anyway, the agent calls it again with ``overflowed=True`` and retries once.

    Example::

        from axio.compaction import AutoCompactStore
        from axio.context import MemoryContextStore

        store = AutoCompactStore(MemoryContextStore(), transport, keep_recent=6)
        result = await agent.run(task, store)
    """

    def __init__(
        self,
        store: ContextStore,
        transport: CompletionTransport,
        *,
        keep_recent: int = 6,
        max_tokens: int | None = None,
        threshold: float | None = 0.75,
        system_prompt: str = DEFAULT_COMPACTION_PROMPT,
        on_compacted: CompactionListener | None = None,
    ) -> None:
        if threshold is not None and not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self._store = store
        self._transport = transport
        self._keep_recent = keep_recent
        self._threshold = threshold
        self._fixed_max_tokens = max_tokens
        self._system_prompt = system_prompt
        self.on_compacted = on_compacted
        # (input_tokens the provider reported, history length when it reported them)
        self._reported: tuple[int, int] | None = None
        # Tokens a request carries besides the history: system prompt and tool schemas.
        self._overhead = 0
        # History length after the last compaction attempt, which another one waits past.
        self._attempted_length: int | None = None
        #: Successful compactions so far: a turn that remembered a history index re-reads it
        #: when this has moved.
        self.compaction_count = 0

    @property
    def max_tokens(self) -> int | None:
        """The estimated request size past which the history is compacted; ``None`` for never."""
        if self._fixed_max_tokens is not None:
            return self._fixed_max_tokens
        if self._threshold is None:
            return None
        return int(_context_window(self._transport) * self._threshold)

    @property
    def wrapped(self) -> ContextStore:
        """The store this one compacts."""
        return self._store

    @property
    def session_id(self) -> str:
        return self._store.session_id

    async def append(self, message: Message) -> None:
        await self._store.append(message)

    async def append_many(self, messages: list[Message]) -> None:
        await self._store.append_many(messages)

    async def get_history(self) -> list[Message]:
        return await self._store.get_history()

    async def clear(self) -> None:
        await self._store.clear()
        self._reported = None
        self._attempted_length = None

    async def fork(self, *, transport: CompletionTransport | None = None) -> AutoCompactStore:
        """Return an ``AutoCompactStore`` wrapping a fork of the inner store.

        Pass *transport* when the fork serves an agent with a transport of its own, so its
        summaries neither share the parent's connection nor follow the parent's model.
        """
        forked = AutoCompactStore(
            await self._store.fork(),
            transport if transport is not None else self._transport,
            keep_recent=self._keep_recent,
            max_tokens=self._fixed_max_tokens,
            threshold=self._threshold,
            system_prompt=self._system_prompt,
        )
        forked._reported = self._reported
        forked._overhead = self._overhead
        return forked

    async def set_context_tokens(self, input_tokens: int, output_tokens: int) -> None:
        await self._store.set_context_tokens(input_tokens, output_tokens)

    async def get_context_tokens(self) -> tuple[int, int]:
        return await self._store.get_context_tokens()

    async def add_context_tokens(self, input_tokens: int, output_tokens: int) -> None:
        await self._store.add_context_tokens(input_tokens, output_tokens)
        if input_tokens > 0:
            history = await self._store.get_history()
            self._reported = (input_tokens, len(history))
            self._overhead = max(0, input_tokens - estimate_tokens(history))

    async def close(self) -> None:
        await self._store.close()

    async def list_sessions(self) -> list[SessionInfo]:
        return await self._store.list_sessions()

    def estimate(self, history: list[Message]) -> int:
        """Tokens the next request is expected to take, system prompt and tools included
        once a response has reported its size."""
        if self._reported is not None:
            reported, length = self._reported
            if length <= len(history):
                return reported + estimate_tokens(history[length:])
        return self._overhead + estimate_tokens(history)

    async def make_room(self, *, overflowed: bool = False) -> bool:
        history = await self._store.get_history()
        if not overflowed:
            if len(history) == self._attempted_length:
                # Nothing was added since the last attempt, so another one cannot do better.
                return False
            limit = self.max_tokens
            if limit is None or self.estimate(history) <= limit:
                return False
        return await self._compact(history, "overflow" if overflowed else "threshold") is not None

    async def compact(self) -> CompactionReport | None:
        """Compact now, whatever the size. Returns ``None`` when nothing changed."""
        return await self._compact(await self._store.get_history(), "manual")

    async def _compact(
        self, history: list[Message], reason: Literal["threshold", "overflow", "manual"]
    ) -> CompactionReport | None:
        before = self.estimate(history)
        # The history competes for the window with the system prompt and tool schemas.
        room = max(_context_window(self._transport) - self._overhead, _context_window(self._transport) // 4)
        compacted = await compact_messages(
            history,
            self._transport,
            keep_recent=self._keep_recent,
            system_prompt=self._system_prompt,
            context_window=room,
        )
        if compacted is None:
            self._attempted_length = len(history)
            return None

        async def swap() -> None:
            # The token counts are running totals of what was billed, not the context size.
            in_tok, out_tok = await self._store.get_context_tokens()
            await self._store.clear()
            await self._store.append_many(compacted)
            await self._store.set_context_tokens(in_tok, out_tok)

        # Interrupted between clear() and append_many(), the agent would be left with no history.
        _, cancellation = await shield_until_done(swap())
        self._reported = None
        self._attempted_length = len(compacted)
        self.compaction_count += 1
        if cancellation is not None:
            raise cancellation
        report = CompactionReport(
            reason=reason,
            messages_before=len(history),
            messages_after=len(compacted),
            estimated_tokens_before=before,
            estimated_tokens_after=self.estimate(compacted),
        )
        logger.info(
            "Compacted the context (%s): %d messages, ~%d tokens -> %d messages, ~%d tokens",
            reason,
            report.messages_before,
            report.estimated_tokens_before,
            report.messages_after,
            report.estimated_tokens_after,
        )
        if self.on_compacted is not None:
            outcome = self.on_compacted(report)
            if inspect.isawaitable(outcome):
                await outcome
        return report
