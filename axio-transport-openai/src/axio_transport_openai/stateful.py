"""Explicit opt-in to server-side conversation storage."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import aiohttp
from axio.events import IterationEnd, StreamEvent
from axio.messages import Message
from axio.models import Capability, ModelSpec
from axio.tool import Tool
from axio_responses import Responses, ResponsesAPIError, request_id

from . import OpenAITransport
from ._continuation import Continuation, ResponseOutput


@dataclass(slots=True)
class StatefulResponsesTransport(OpenAITransport):
    display_name: ClassVar[str] = "OpenAI Stateful Responses"
    env_vars: ClassVar[tuple[str, ...]] = ()
    api_key: str = field(default="", repr=False)
    auto_select: ClassVar[bool] = False
    api: Literal["responses", "chat"] | None = field(default="responses", kw_only=True)
    _previous: Continuation | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        reserved = {"store", "input", "previous_response_id", "conversation"}
        if self.api != "responses" or self.extra_params.keys() & reserved:
            raise ValueError("Stateful Responses requires control of the Responses input and storage")
        super(StatefulResponsesTransport, self).__post_init__()

    def resolve_model(self, model_id: str) -> ModelSpec:
        # Compatible proxies can serve models outside the OpenAI catalogue.
        return self.models.get(model_id) or ModelSpec(
            id=model_id, capabilities=frozenset({Capability.text, Capability.tool_use}), pricing_available=False
        )

    def build_responses_payload(self, messages: list[Message], tools: list[Tool[Any]], system: str) -> dict[str, Any]:
        payload = super(StatefulResponsesTransport, self).build_responses_payload(messages, tools, system)
        payload["store"] = True
        return payload

    async def _do_stream(
        self, messages: list[Message], tools: list[Tool[Any]], system: str
    ) -> AsyncIterator[StreamEvent]:
        # Fit the output budget against the entire context before shortening the wire request.
        full = self.build_payload(messages, tools, system)
        endpoint = (self.base_url, hash(self.api_key))
        previous = self._previous
        payload = previous.shorten(full, endpoint) if previous else full

        async def parse(resp: aiohttp.ClientResponse) -> AsyncIterator[StreamEvent]:
            turn = Responses(status=resp.status, request_id=request_id(resp.headers))
            output = ResponseOutput()
            async for event in self._read_responses(resp, turn):
                output.observe(event)
                if isinstance(event, IterationEnd) and turn.terminal_event is not None:
                    self._previous = output.finish(turn.terminal_event, full, endpoint)
                yield event

        sent = False
        try:
            async with aclosing(self._post_stream(payload, len(messages), len(tools), parse)) as stream:
                async for event in stream:
                    sent = True
                    yield event
        except ResponsesAPIError as exc:
            missing = exc.code == "previous_response_not_found" or (
                exc.param == "previous_response_id" and exc.status in (400, 404, 422)
            )
            if sent or payload is full or not missing:
                raise
            if self._previous is previous:
                self._previous = None
            async with aclosing(self._post_stream(full, len(messages), len(tools), parse)) as replay:
                async for event in replay:
                    yield event
