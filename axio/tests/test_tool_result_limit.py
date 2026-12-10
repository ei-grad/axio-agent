"""Tests for bounding what a tool returns before the model reads it."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from axio.agent import Agent
from axio.blocks import ImageBlock, TextBlock, ToolResultBlock
from axio.context import MemoryContextStore
from axio.events import ToolResult
from axio.testing import StubTransport, make_text_response, make_tool_use_response
from axio.tool import Tool
from axio.tool_result_limit import ToolResultLimit

_BIG = "HEAD-MARK " + "x" * 100_000 + " TAIL-MARK"


async def _run(agent: Agent) -> tuple[ToolResultBlock, list[ToolResult]]:
    context = MemoryContextStore()
    events = [event async for event in agent.run_stream("go", context)]
    results = [b for m in await context.get_history() for b in m.content if isinstance(b, ToolResultBlock)]
    assert len(results) == 1
    return results[0], [e for e in events if isinstance(e, ToolResult)]


def _agent(handler: Any, limit: ToolResultLimit | None) -> Agent:
    transport = StubTransport([make_tool_use_response("dump", "c1", {}), make_text_response("done")])
    return Agent(system="", tools=[Tool(name="dump", handler=handler)], transport=transport, tool_result_limit=limit)


async def _dump() -> str:
    return _BIG


def _saved_path(text: str) -> Path:
    found = re.search(r"saved to (\S+?);", text)
    assert found, text
    return Path(found.group(1))


async def test_a_large_result_is_cut_to_its_ends_and_saved_whole(tmp_path: Path) -> None:
    result, reported = await _run(_agent(_dump, ToolResultLimit(max_chars=2_000, spill_dir=tmp_path)))

    content = str(result.content)
    assert len(content) <= 2_000
    assert content.startswith("HEAD-MARK") and content.endswith("TAIL-MARK")
    assert f"{len(_BIG)} chars" in content
    saved = _saved_path(content)
    assert saved.parent == tmp_path
    assert saved.read_text(encoding="utf-8") == _BIG
    # The caller sees what the model sees.
    assert [e.content for e in reported] == [content]


async def test_a_streaming_tool_is_bounded_too(tmp_path: Path) -> None:
    async def stream() -> AsyncIterator[tuple[str, str]]:
        for _ in range(100):
            yield "stdout", "y" * 1_000 + "\n"

    async def handler() -> str:
        return ""

    handler.stream = stream  # type: ignore[attr-defined]

    result, _ = await _run(_agent(handler, ToolResultLimit(max_chars=2_000, spill_dir=tmp_path)))

    assert len(str(result.content)) <= 2_000
    assert _saved_path(str(result.content)).stat().st_size > 100_000


async def test_without_a_place_to_save_the_cut_says_so(tmp_path: Path) -> None:
    result, _ = await _run(_agent(_dump, ToolResultLimit(max_chars=2_000)))

    content = str(result.content)
    assert len(content) <= 2_000
    assert "not saved" in content
    assert list(tmp_path.iterdir()) == []


async def test_an_unwritable_spill_dir_still_bounds_the_result(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    result, _ = await _run(_agent(_dump, ToolResultLimit(max_chars=2_000, spill_dir=missing)))

    assert len(str(result.content)) <= 2_000
    assert "not saved" in str(result.content)


async def test_text_beside_media_is_bounded_and_the_media_kept(tmp_path: Path) -> None:
    image = ImageBlock(media_type="image/png", data=b"\x89PNG")

    async def handler() -> list[TextBlock | ImageBlock]:
        return [TextBlock(text=_BIG), image]

    result, _ = await _run(_agent(handler, ToolResultLimit(max_chars=2_000, spill_dir=tmp_path)))

    assert isinstance(result.content, list)
    text, kept = result.content
    assert isinstance(text, TextBlock) and len(text.text) <= 2_000
    assert kept == image


async def test_a_result_within_the_limit_is_untouched(tmp_path: Path) -> None:
    async def handler() -> str:
        return "small"

    result, _ = await _run(_agent(handler, ToolResultLimit(max_chars=2_000, spill_dir=tmp_path)))

    assert result.content == "small"
    assert list(tmp_path.iterdir()) == []


async def test_no_limit_leaves_results_as_the_tool_returned_them() -> None:
    result, _ = await _run(_agent(_dump, None))

    assert result.content == _BIG


def test_a_limit_too_small_for_its_own_notice_is_refused() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        ToolResultLimit(max_chars=100)
