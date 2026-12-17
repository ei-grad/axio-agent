"""OpenAI-compatible Chat Completions transport via aiohttp."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Self

import aiohttp
from axio.effort import EFFORT_LEVELS, EffortLevel, EffortMechanism, EffortState, PromptEffortAdapter, parse_effort
from axio.events import StreamEvent
from axio.exceptions import ContextOverflowError, StreamError, is_context_overflow
from axio.messages import Message
from axio.models import Capability, ModelRegistry, ModelSpec
from axio.tool import Tool
from axio.transport import CompletionTransport, EmbeddingTransport
from axio.types import CostSource, StopReason, Usage

logger = logging.getLogger(__name__)


_VT = frozenset({Capability.text, Capability.vision, Capability.tool_use})
_RT = frozenset({Capability.text, Capability.reasoning, Capability.tool_use})
_TT = frozenset({Capability.text, Capability.tool_use})
_VRT = frozenset({Capability.text, Capability.vision, Capability.reasoning, Capability.tool_use})

_OPENAI_REASONING_EFFORTS: tuple[tuple[str, tuple[EffortLevel, ...]], ...] = (
    ("gpt-5.6", ("none", "low", "medium", "high", "xhigh", "max")),
    ("gpt-5.5-pro", ("medium", "high", "xhigh")),
    ("gpt-5.5", ("none", "low", "medium", "high", "xhigh")),
    ("gpt-5.4-pro", ("medium", "high", "xhigh")),
    ("gpt-5.4", ("none", "low", "medium", "high", "xhigh")),
    ("gpt-5.2-pro", ("medium", "high", "xhigh")),
    ("gpt-5.2", ("none", "low", "medium", "high", "xhigh")),
    ("gpt-5.1", ("none", "low", "medium", "high")),
    ("gpt-5", ("low", "medium", "high")),
)


def _openai_reasoning_efforts(model_id: str) -> tuple[EffortLevel, ...]:
    for prefix, efforts in _OPENAI_REASONING_EFFORTS:
        if model_id == prefix or model_id.startswith(f"{prefix}-"):
            return efforts
    return ()


OPENAI_MODELS: ModelRegistry = ModelRegistry(
    {
        # GPT-5.6 family (latest)
        ModelSpec(
            id="gpt-5.6",
            context_window=1_050_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=5,
            output_cost=30,
        ),
        ModelSpec(
            id="gpt-5.6-sol",
            context_window=1_050_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=5,
            output_cost=30,
        ),
        ModelSpec(
            id="gpt-5.6-terra",
            context_window=1_050_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=2,
            output_cost=12,
        ),
        ModelSpec(
            id="gpt-5.6-luna",
            context_window=1_050_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=0.2,
            output_cost=1.2,
        ),
        # GPT-5.5 family
        ModelSpec(
            id="gpt-5.5",
            context_window=1_050_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=5,
            output_cost=30,
        ),
        ModelSpec(
            id="gpt-5.5-pro",
            context_window=1_050_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=30,
            output_cost=180,
        ),
        # GPT-5.4 family
        ModelSpec(
            id="gpt-5.4",
            context_window=1_050_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=2.5,
            output_cost=15,
        ),
        ModelSpec(
            id="gpt-5.4-mini",
            context_window=272_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=0.75,
            output_cost=4.5,
        ),
        ModelSpec(
            id="gpt-5.4-nano",
            context_window=272_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=0.2,
            output_cost=1.25,
        ),
        ModelSpec(
            id="gpt-5.4-pro",
            context_window=1_050_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=30,
            output_cost=180,
        ),
        # GPT-5.x family
        ModelSpec(
            id="gpt-5.2",
            context_window=272_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=1.75,
            output_cost=14,
        ),
        ModelSpec(
            id="gpt-5.2-pro",
            context_window=272_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=21,
            output_cost=168,
        ),
        ModelSpec(
            id="gpt-5.1",
            context_window=272_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=1.25,
            output_cost=10,
        ),
        ModelSpec(
            id="gpt-5",
            context_window=272_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=1.25,
            output_cost=10,
        ),
        ModelSpec(
            id="gpt-5-mini",
            context_window=272_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=0.25,
            output_cost=2,
        ),
        ModelSpec(
            id="gpt-5-nano",
            context_window=272_000,
            max_output_tokens=128_000,
            capabilities=_VRT,
            input_cost=0.05,
            output_cost=0.4,
        ),
        # o-series reasoning models
        ModelSpec(
            id="o3",
            context_window=200_000,
            max_output_tokens=100_000,
            capabilities=_VRT,
            input_cost=2,
            output_cost=8,
        ),
        ModelSpec(
            id="o3-mini",
            context_window=200_000,
            max_output_tokens=100_000,
            capabilities=_RT,
            input_cost=1.1,
            output_cost=4.4,
        ),
        ModelSpec(
            id="o4-mini",
            context_window=200_000,
            max_output_tokens=100_000,
            capabilities=_VRT,
            input_cost=1.1,
            output_cost=4.4,
        ),
        # GPT-4.1 family
        ModelSpec(
            id="gpt-4.1",
            context_window=1_047_576,
            max_output_tokens=32_768,
            capabilities=_VT,
            input_cost=2,
            output_cost=8,
        ),
        ModelSpec(
            id="gpt-4.1-mini",
            context_window=1_047_576,
            max_output_tokens=32_768,
            capabilities=_VT,
            input_cost=0.4,
            output_cost=1.6,
        ),
        ModelSpec(
            id="gpt-4.1-nano",
            context_window=1_047_576,
            max_output_tokens=32_768,
            capabilities=_VT,
            input_cost=0.1,
            output_cost=0.4,
        ),
        # GPT-4o family
        ModelSpec(
            id="gpt-4o",
            context_window=128_000,
            max_output_tokens=16_384,
            capabilities=_VT,
            input_cost=2.5,
            output_cost=10,
        ),
        ModelSpec(
            id="gpt-4o-mini",
            context_window=128_000,
            max_output_tokens=16_384,
            capabilities=_VT,
            input_cost=0.15,
            output_cost=0.6,
        ),
    }
)

_STOP_REASON_MAP: dict[str, StopReason] = {
    "stop": StopReason.end_turn,
    "tool_calls": StopReason.tool_use,
    "length": StopReason.max_tokens,
    "error": StopReason.error,
}


def _strip_title(schema: dict[str, Any]) -> dict[str, Any]:
    """Remove pydantic 'title' keys from a JSON schema recursively."""
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "title":
            continue
        if isinstance(value, dict):
            out[key] = _strip_title(value)
        elif isinstance(value, list):
            out[key] = [_strip_title(item) if isinstance(item, dict) else item for item in value]
        else:
            out[key] = value
    return out


def _convert_messages(messages: list[Message], system: str) -> list[dict[str, Any]]:
    """Use the same message converter as the primary exported chat path."""
    from axio_transport_openai import _chat_messages

    return _chat_messages(messages, system)


def _convert_tools(tools: list[Tool[Any]]) -> list[dict[str, Any]]:
    """Convert axio Tool list to OpenAI tool dicts."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        for tool in tools
    ]


class ThinkTagParser:
    """Splits streaming content into reasoning (<think>...</think>) and text.

    Handles tags split across chunk boundaries via buffering.
    """

    __slots__ = ("_inside", "_buf")
    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._inside = False
        self._buf = ""

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        """Return list of (kind, text) where kind is 'reasoning' or 'text'."""
        self._buf += chunk
        result: list[tuple[str, str]] = []
        while True:
            tag = self._CLOSE if self._inside else self._OPEN
            pos = self._buf.find(tag)
            if pos != -1:
                before = self._buf[:pos]
                self._buf = self._buf[pos + len(tag) :]
                if before:
                    result.append(("reasoning" if self._inside else "text", before))
                self._inside = not self._inside
                continue
            # Check for partial tag prefix at end of buffer
            if self._could_be_partial(tag):
                break
            # No tag found and no partial - emit everything
            if self._buf:
                result.append(("reasoning" if self._inside else "text", self._buf))
                self._buf = ""
            break
        return result

    def flush(self) -> list[tuple[str, str]]:
        """Emit any remaining buffered content."""
        if self._buf:
            result = [("reasoning" if self._inside else "text", self._buf)]
            self._buf = ""
            return result
        return []

    def _could_be_partial(self, tag: str) -> bool:
        """Check if the end of buffer could be the start of *tag*."""
        for i in range(1, len(tag)):
            if self._buf.endswith(tag[:i]):
                return True
        return False


CHARS_PER_TOKEN = 2
"""Characters per token, deliberately pessimistic.

Four is the rule of thumb for English prose, but Cyrillic, CJK and dense code
land near two. Overestimating the prompt only lowers a ceiling the answer rarely
touches; underestimating it gets the whole request rejected, so err upwards.
"""

OUTPUT_FLOOR = 1024
"""Below this an answer is not worth asking for.

Reaching it means the window cannot hold the prompt at all, and the arithmetic
that says so rests on a context length the provider published - which is a claim
like any other. Nebius lists MiniMax-M3 at 8000 tokens and then serves a 20000
token prompt without complaint. So the floor is not a value to send: it is the
point where our own estimate stops being worth trusting.
"""


def _fit_output_limit(payload: dict[str, Any], model: ModelSpec, ceiling: int | None = None) -> int:
    """Ask for the output that still fits beside the prompt, not for the maximum.

    ``max_output_tokens`` is what the model can produce given an empty prompt.
    Sent verbatim it is a reservation, and providers reject the request when the
    reservation plus the prompt exceeds the window - which is guaranteed for the
    many models whose declared output limit is the window itself.

    ``ceiling`` is a caller's own limit. It replaces the model's declared one and
    is fitted beside the prompt the same way.
    """
    limit = ceiling or model.max_output_tokens
    if not model.context_window:
        return limit
    prompt = json.dumps(
        [payload.get("instructions"), payload.get("messages", payload.get("input")), payload.get("tools")],
        ensure_ascii=False,
    )
    remaining = model.context_window - len(prompt) // CHARS_PER_TOKEN
    if remaining < OUTPUT_FLOOR:
        # Asking for a sliver would truncate the answer mid-sentence over a
        # window that may not be real. Ask for the declared maximum and let the
        # provider answer with numbers it actually knows.
        return limit
    return min(limit, remaining)


@dataclass(slots=True)
class _OpenAIHTTPTransport(CompletionTransport, EmbeddingTransport):
    """Shared HTTP, retry, embedding, and configuration implementation."""

    name: str = "OpenAI-compatible"
    api: Literal["chat"] = field(default="chat", kw_only=True)
    base_url: str = field(default_factory=lambda: os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))
    model: ModelSpec = field(default_factory=lambda: OPENAI_MODELS["gpt-5.6-terra"])
    models: ModelRegistry = field(default_factory=lambda: ModelRegistry(OPENAI_MODELS.values()))
    session: aiohttp.ClientSession | None = field(default=None, repr=False, compare=False)
    max_retries: int = 10
    retry_base_delay: float = 5.0
    extra_params: Mapping[str, Any] = field(default=MappingProxyType({}), repr=False)
    reasoning_effort: str | None = field(default=None, repr=False)
    #: The caller's output limit per request, in place of the model's declared one. axio-repl sets
    #: it from ``--max-tokens``, ``runtime.max_tokens`` and ``/max-tokens``.
    max_output_tokens: int | None = field(default=None, repr=False)
    stream_path: ClassVar[str]

    def __post_init__(self) -> None:
        if not isinstance(self.extra_params, MappingProxyType):
            self.extra_params = MappingProxyType(self.extra_params)

    def _get_retry_delay(self, resp: aiohttp.ClientResponse | None, attempt: int) -> float:
        """Return delay in seconds: prefer Retry-After header, fall back to exponential backoff."""
        if resp is not None:
            retry_after: str | None = resp.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    return max(0.0, float(retry_after))
                except (ValueError, TypeError):
                    pass
        return float(self.retry_base_delay * (2 ** (attempt - 1)))

    def build_payload(self, messages: list[Message], tools: list[Tool[Any]], system: str) -> dict[str, Any]:
        raise NotImplementedError

    def output_token_limit(self, messages: list[Message], tools: list[Tool[Any]], system: str) -> int | None:
        """Return the exact output limit produced by this request builder."""

        payload = self.build_payload(messages, tools, system)
        for key in ("max_completion_tokens", "max_output_tokens"):
            value = payload.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
        return None

    def _parse_sse(self, resp: aiohttp.ClientResponse) -> AsyncIterator[StreamEvent]:
        raise NotImplementedError

    def stream(self, messages: list[Message], tools: list[Tool[Any]], system: str) -> AsyncIterator[StreamEvent]:
        request_model_id = self.model.id
        payload = self.build_payload(messages, tools, system)
        return self._do_stream(
            payload,
            request_model_id=request_model_id,
            message_count=len(messages),
            tool_count=len(tools),
        )

    async def _do_stream(
        self,
        payload: dict[str, Any],
        *,
        request_model_id: str,
        message_count: int,
        tool_count: int,
    ) -> AsyncIterator[StreamEvent]:
        assert self.session is not None, "session is required for streaming"
        url = f"{self.base_url.rstrip('/')}/{self.stream_path}"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        logger.info(
            "POST %s model=%s messages=%d tools=%d",
            url,
            request_model_id,
            message_count,
            tool_count,
        )

        if logger.getEffectiveLevel() <= logging.DEBUG:
            dumped = json.dumps(payload, indent=2)
            if len(dumped) > 4000:
                dumped = dumped[:4000] + f"\n... truncated ({len(dumped)} chars total)"
            logger.debug("Request payload:\n%s", dumped)

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            retry_resp: aiohttp.ClientResponse | None = None
            try:
                async with self.session.post(url, json=payload, headers=headers) as resp:
                    if resp.status == 200:
                        async for event in self._parse_sse(resp):
                            yield event
                        return

                    body = await resp.text()
                    if resp.status == 429 or resp.status >= 500:
                        retry_resp = resp
                        last_exc = StreamError(f"OpenAI-compatible API error {resp.status}: {body}")
                        logger.warning(
                            "Retryable HTTP %d (attempt %d/%d): %s",
                            resp.status,
                            attempt,
                            self.max_retries,
                            body,
                        )
                    else:
                        logger.error("HTTP %d from %s: %s", resp.status, url, body)
                        error_type = ContextOverflowError if is_context_overflow(body) else StreamError
                        raise error_type(f"OpenAI-compatible API error {resp.status}: {body}")
            except aiohttp.ClientError as exc:
                last_exc = StreamError(str(exc))
                logger.warning("Connection error (attempt %d/%d): %s", attempt, self.max_retries, exc)

            if attempt < self.max_retries:
                delay = self._get_retry_delay(retry_resp, attempt)
                logger.info("Retrying in %.1fs...", delay)
                await asyncio.sleep(delay)

        raise last_exc or StreamError("Max retries exceeded")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Call the OpenAI-compatible /v1/embeddings endpoint."""
        assert self.session is not None, "session is required for embedding"
        url = f"{self.base_url.rstrip('/')}/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload: dict[str, Any] = {"model": self.model.id, "input": texts}

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            retry_resp: aiohttp.ClientResponse | None = None
            try:
                async with self.session.post(url, json=payload, headers=headers) as resp:
                    if resp.status == 200:
                        data: dict[str, Any] = await resp.json()
                        items = sorted(data["data"], key=lambda d: d["index"])
                        return [item["embedding"] for item in items]

                    body = await resp.text()
                    if resp.status == 429 or resp.status >= 500:
                        retry_resp = resp
                        last_exc = StreamError(f"Embedding API error {resp.status}: {body}")
                        logger.warning(
                            "Embedding retryable HTTP %d (attempt %d/%d): %s",
                            resp.status,
                            attempt,
                            self.max_retries,
                            body,
                        )
                    else:
                        raise StreamError(f"Embedding API error {resp.status}: {body}")
            except aiohttp.ClientError as exc:
                last_exc = StreamError(str(exc))
                logger.warning("Embedding connection error (attempt %d/%d): %s", attempt, self.max_retries, exc)

            if attempt < self.max_retries:
                delay = self._get_retry_delay(retry_resp, attempt)
                logger.info("Embedding retrying in %.1fs...", delay)
                await asyncio.sleep(delay)

        raise last_exc or StreamError("Embedding max retries exceeded")

    async def fetch_models(self) -> None:
        self.models = ModelRegistry(OPENAI_MODELS.values())

    def to_dict(self) -> dict[str, Any]:
        serialized_models = [model for model in self.models.values() if model.id != self.model.id]
        serialized_models.append(self.model)
        result: dict[str, Any] = {
            "name": self.name,
            "api": self.api,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "model": self.model.id,
            "models": [
                {
                    "id": m.id,
                    "context_window": m.context_window,
                    "max_output_tokens": m.max_output_tokens,
                    "capabilities": sorted(c.value for c in m.capabilities),
                    "input_cost": m.input_cost,
                    "output_cost": m.output_cost,
                    "pricing_available": m.pricing_available,
                }
                for m in serialized_models
            ],
        }
        if self.extra_params:
            result["extra_params"] = dict(self.extra_params)
        if self.reasoning_effort is not None:
            result["reasoning_effort"] = self.reasoning_effort
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, session: aiohttp.ClientSession | None = None) -> Self:
        models = ModelRegistry(
            [
                ModelSpec(
                    id=str(m["id"]),
                    context_window=int(m.get("context_window", 128_000)),
                    max_output_tokens=int(m.get("max_output_tokens", 8_000)),
                    capabilities=frozenset(
                        Capability(c) for c in m.get("capabilities", []) if c in Capability.__members__
                    ),
                    input_cost=float(m.get("input_cost", 0.0)),
                    output_cost=float(m.get("output_cost", 0.0)),
                    pricing_available=bool(m.get("pricing_available", True)),
                )
                for m in data.get("models", [])
            ]
        )
        kwargs: dict[str, Any] = {
            "name": str(data.get("name", "")),
            "base_url": str(data.get("base_url", ""))
            or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            "api_key": str(data.get("api_key", "")) or os.environ.get("OPENAI_API_KEY", ""),
            "models": models,
            "extra_params": dict(data.get("extra_params") or {}),
            "reasoning_effort": (str(data["reasoning_effort"]) if data.get("reasoning_effort") is not None else None),
            "session": session,
        }
        model_id = data.get("model")
        if isinstance(model_id, str) and model_id in models:
            kwargs["model"] = models[model_id]
        return cls(**kwargs)


@dataclass(slots=True)
class ChatCompletionsTransport(_OpenAIHTTPTransport):
    """Transport for the OpenAI-compatible ``/chat/completions`` protocol."""

    name: str = "Chat Completions"

    def configure_effort(self, requested: str | None) -> EffortState:
        level = parse_effort(requested)
        if level is None:
            self.reasoning_effort = None
            return EffortState(None, EffortMechanism.prompt_fallback, allowed=EFFORT_LEVELS)
        self.reasoning_effort = None
        return PromptEffortAdapter().configure_effort(level)

    def build_payload(self, messages: list[Message], tools: list[Tool[Any]], system: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model.id,
            "messages": _convert_messages(messages, system),
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        if tools:
            payload["tools"] = _convert_tools(tools)

        payload["max_completion_tokens"] = _fit_output_limit(payload, self.model, self.max_output_tokens)

        if self.extra_params:
            payload.update(self.extra_params)

        return payload

    def _provider_cost_usd(self, usage: Mapping[str, Any]) -> float | None:
        return None

    def _parse_usage(self, raw_usage: object, previous: Usage) -> Usage:
        if not isinstance(raw_usage, Mapping):
            logger.warning("Ignoring non-object usage payload from %s", self.name)
            return previous
        provider_cost = self._provider_cost_usd(raw_usage)
        cost_usd = previous.cost_usd if provider_cost is None else provider_cost
        cost_source = previous.cost_source if provider_cost is None else CostSource.provider
        return Usage(
            input_tokens=raw_usage.get("prompt_tokens", 0),
            output_tokens=raw_usage.get("completion_tokens", 0),
            cost_usd=cost_usd,
            cost_source=cost_source,
        )

    async def _parse_sse(self, resp: aiohttp.ClientResponse) -> AsyncIterator[StreamEvent]:
        # Reuse the canonical chat reader added upstream while retaining this
        # transport's request fitting, effort controls, and provider-cost hooks.
        from axio_transport_openai import OpenAITransport

        async for event in OpenAITransport._parse_chat(self, resp):  # type: ignore[arg-type]
            yield event

    stream_path: ClassVar[str] = "chat/completions"


class ThinkingMixin:
    """Mixin for OpenAI-compatible transports whose providers support enable_thinking.

    Providers like Nebius (Qwen models) and OpenRouter require an explicit
    ``enable_thinking: true`` request parameter to activate chain-of-thought
    reasoning.  Declare ``thinking: bool = False`` in the concrete dataclass
    and mix this in to get automatic payload injection and to_dict/from_dict
    round-trip support.
    """

    __slots__ = ()

    thinking: bool  # declared in the concrete dataclass subclass

    def build_payload(self, messages: list[Message], tools: list[Tool[Any]], system: str) -> dict[str, Any]:
        payload: dict[str, Any] = super().build_payload(messages, tools, system)  # type: ignore[misc]
        if self.thinking and Capability.reasoning in self.model.capabilities and "enable_thinking" not in payload:  # type: ignore[attr-defined]
            payload["enable_thinking"] = True
        return payload

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = super().to_dict()  # type: ignore[misc]
        if self.thinking:
            d["thinking"] = True
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, session: aiohttp.ClientSession | None = None) -> Self:
        obj = super().from_dict(data, session=session)  # type: ignore[misc]
        return dataclasses.replace(obj, thinking=bool(data.get("thinking", False)))  # type: ignore[no-any-return]
