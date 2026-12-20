from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from axio.events import (
    IterationStart,
    ProviderOutput,
    ReasoningSignature,
    Refusal,
    StreamEvent,
    TextDelta,
    ToolInputDelta,
    ToolUseStart,
)
from axio_sse import Payload


def _digest(items: list[dict[str, Any]]) -> bytes:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).digest()


@dataclass(frozen=True, slots=True)
class Continuation:
    response_id: str
    endpoint: tuple[str, int]
    model: str
    length: int
    digest: bytes

    def shorten(self, payload: dict[str, Any], endpoint: tuple[str, int]) -> dict[str, Any]:
        items = payload["input"]
        if self.endpoint != endpoint or self.model != payload["model"] or len(items) <= self.length:
            return payload
        if _digest(items[: self.length]) != self.digest:
            return payload
        return {**payload, "previous_response_id": self.response_id, "input": items[self.length :]}


@dataclass(slots=True)
class ResponseOutput:
    """Match the streamed answer even when the terminal event omits its output array."""

    created_id: str | None = None
    text: list[str] = field(default_factory=list)
    items: list[dict[str, Any]] = field(default_factory=list)
    calls: dict[str, tuple[str, list[str]]] = field(default_factory=dict)

    def _flush_text(self) -> None:
        if self.text:
            self.items.append({"role": "assistant", "content": "".join(self.text)})
            self.text.clear()

    def observe(self, event: StreamEvent) -> None:
        match event:
            case IterationStart(id=response_id):
                self.created_id = response_id
            case TextDelta(delta=text) | Refusal(text=text):
                self.text.append(text)
            case ReasoningSignature(id=item_id, signature=proof) if item_id:
                self._flush_text()
                self.items.append({"type": "reasoning", "id": item_id, "encrypted_content": proof, "summary": []})
            case ProviderOutput(data=data):
                self._flush_text()
                self.items.append(dict(data))
            case ToolUseStart(tool_use_id=key, name=name):
                self.calls[key] = (name, [])
            case ToolInputDelta(tool_use_id=key, partial_json=chunk) if key in self.calls:
                self.calls[key][1].append(chunk)

    def finish(self, terminal: Payload, payload: dict[str, Any], endpoint: tuple[str, int]) -> Continuation | None:
        response = terminal.obj("response")
        response_id = response.string("id") or self.created_id
        if not response_id or response.string("status") != "completed" or response.get("store") is False:
            return None
        self._flush_text()
        items = [*payload["input"], *self.items]
        for key, (name, chunks) in self.calls.items():
            try:
                arguments = json.loads("".join(chunks) or "{}")
            except json.JSONDecodeError:
                return None
            items.append(
                {
                    "type": "function_call",
                    "call_id": key,
                    "name": name,
                    "arguments": json.dumps(arguments),
                    "status": "completed",
                }
            )
        if len(items) == len(payload["input"]):
            return None
        return Continuation(response_id, endpoint, payload["model"], len(items), _digest(items))
