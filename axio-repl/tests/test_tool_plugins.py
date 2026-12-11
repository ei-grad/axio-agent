"""Third-party tool providers and plain tools reach the REPL's agent through entry points."""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from axio.blocks import ToolResultBlock
from axio.events import StreamEvent
from axio.instructions import Instruction, LoadedInstruction
from axio.messages import Message
from axio.models import Capability, ModelRegistry, ModelSpec
from axio.plugins import discover_tool_providers, discover_tools
from axio.testing import make_text_response, make_tool_use_response
from axio.tool import Tool

import axio_repl as repl
from axio_repl import _plugins
from axio_repl._plugins import ToolPlugins

pytestmark = pytest.mark.asyncio


class EntryPoint:
    def __init__(self, name: str, target: object, distribution: str = "third-party-tools") -> None:
        self.name = name
        self.value = f"fixture:{name}"
        self.dist = SimpleNamespace(name=distribution)
        self.target = target

    def load(self) -> object:
        if isinstance(self.target, BaseException):
            raise self.target
        return self.target


async def ext_echo(text: str) -> str:
    """Echo text from a third-party package."""
    return f"ext: {text}"


async def provider_answer(message: str) -> str:
    return "provider tool answer"


class Guide(Instruction):
    def __init__(self, id: str, tools: tuple[Tool[Any], ...] = ()) -> None:
        super().__init__(id, "Fixture guide summary")
        self.tools = tools

    async def load(self) -> LoadedInstruction:
        return LoadedInstruction("Full fixture guide", self.tools)


class Provider:
    instances: list[Provider] = []

    def __init__(self) -> None:
        self.config: Any = None
        self.closed = False
        self.refreshed = 0
        self.items = (Guide("fixture:tools", (Tool("provider_answer", provider_answer),)),)
        Provider.instances.append(self)

    async def init(self, config: Any = None, global_config: Any = None) -> None:
        self.config = config

    async def refresh(self, *, config: Any = None) -> None:
        self.refreshed += 1

    @property
    def all_tools(self) -> list[Tool[Any]]:
        return []

    def get_instructions(self) -> tuple[Instruction, ...]:
        return self.items

    async def close(self) -> None:
        self.closed = True


class BrokenProvider(Provider):
    async def init(self, config: Any = None, global_config: Any = None) -> None:
        raise RuntimeError("provider cannot start")


class ClashingProvider(Provider):
    @property
    def all_tools(self) -> list[Tool[Any]]:
        return [Tool("read_file", provider_answer)]


def install(monkeypatch: pytest.MonkeyPatch, providers: list[EntryPoint], tools: list[EntryPoint]) -> None:
    # The loader reads only name, value, dist and load() from an entry point.
    provider_points = cast(list[metadata.EntryPoint], providers)
    tool_points = cast(list[metadata.EntryPoint], tools)
    monkeypatch.setattr(_plugins, "discover_tool_providers", lambda: discover_tool_providers(points=provider_points))
    monkeypatch.setattr(_plugins, "discover_tools", lambda: discover_tools(points=tool_points))


async def test_one_shot_run_uses_a_provider_instruction_tool_and_a_plain_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    Provider.instances.clear()
    install(
        monkeypatch,
        [
            EntryPoint("fixture", Provider),
            EntryPoint("broken", BrokenProvider, "broken-tools"),
            EntryPoint("missing", ImportError("x"), "missing-tools"),
        ],
        [EntryPoint("ext_echo", ext_echo), EntryPoint("generate_image", ext_echo, "axio-transport-google")],
    )
    offered: list[set[str]] = []
    results: list[str] = []
    script = [
        make_tool_use_response("load_instruction", "load", {"id": "fixture:tools"}),
        make_tool_use_response("provider_answer", "answer", {"message": "hi"}),
        make_tool_use_response("ext_echo", "echo", {"text": "hi"}),
        make_text_response("done"),
    ]

    class Transport:
        name = "stub"

        def __init__(self, **kwargs: object) -> None:
            self.model = ModelSpec(id="stub/model", capabilities=frozenset({Capability.text, Capability.tool_use}))
            self.models = ModelRegistry([self.model])
            self.max_output_tokens: int | None = None

        async def fetch_models(self) -> None:
            pass

        async def stream(
            self, messages: list[Message], tools: list[Tool[Any]], system: str
        ) -> AsyncIterator[StreamEvent]:
            offered.append({tool.name for tool in tools})
            results.extend(str(block.content) for block in messages[-1].content if isinstance(block, ToolResultBlock))
            for event in script[len(offered) - 1]:
                yield event

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AXIO_PEER_DIR", str(tmp_path / "peers"))
    monkeypatch.setattr(repl, "_select_transport", lambda name, credential_override=False: (Transport, ""))
    monkeypatch.setattr(
        sys, "argv", ["axio-repl", "--transport", "stub", "--sandbox", "none", "--no-session-log", "go"]
    )

    await repl.main()

    assert "ext_echo" in offered[0] and "provider_answer" not in offered[0]
    # A transport package's tools stay out when another transport is active.
    assert "generate_image" not in offered[0]
    assert "provider_answer" in offered[1]
    assert results[1:] == ["provider tool answer", "ext: hi"]
    [started, broken] = Provider.instances
    assert started.config["application"] == "repl" and started.closed
    assert broken.closed
    err = capsys.readouterr().err
    assert "Provider 'broken' failed: provider cannot start" in err
    assert "Provider 'missing' unavailable" in err


async def test_a_provider_shadowing_a_builtin_tool_is_disabled(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    Provider.instances.clear()
    install(
        monkeypatch,
        [EntryPoint("clash", ClashingProvider, "clashing-tools")],
        [EntryPoint("read_file", ext_echo)],
    )
    plugins = ToolPlugins()
    async with AsyncExitStack() as stack:
        await plugins.start(stack, {}, reserved={"read_file"}, transport_name=None)
        assert plugins.providers == {} and plugins.tools == []
        assert Provider.instances[0].closed
    err = capsys.readouterr().err
    assert "Provider 'clash' failed: tool names already in use: read_file" in err
    assert "Tool 'read_file' from third-party-tools skipped" in err


async def test_native_distributions_stay_with_the_repl(monkeypatch: pytest.MonkeyPatch) -> None:
    install(
        monkeypatch,
        [EntryPoint("local", Provider, "axio-tools-local"), EntryPoint("mcp", Provider, "axio_tools_mcp")],
        [EntryPoint("shell", ext_echo, "axio-tools-local"), EntryPoint("spawn_agent", ext_echo, "axio-tools-agents")],
    )
    plugins = ToolPlugins()
    async with AsyncExitStack() as stack:
        await plugins.start(stack, {}, reserved=(), transport_name=None)
    assert plugins.providers == {} and plugins.tools == []


async def test_transport_package_tools_follow_the_active_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, [], [EntryPoint("generate_image", ext_echo, "axio-transport-google")])
    monkeypatch.setattr(
        _plugins,
        "transport_distributions",
        lambda: {"google": "axio-transport-google", "openai": "axio-transport-openai"},
    )
    for transport, expected in (("google", ["generate_image"]), ("openai", []), (None, [])):
        plugins = ToolPlugins()
        async with AsyncExitStack() as stack:
            await plugins.start(stack, {}, reserved=(), transport_name=transport)
        assert [tool.name for tool in plugins.tools] == expected


async def test_skills_reload_refreshes_providers_and_lists_their_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from axio_tools_local.provider import LocalOptions

    from axio_repl._local import WorkspaceInstructions

    Provider.instances.clear()
    install(monkeypatch, [EntryPoint("fixture", Provider)], [])
    plugins = ToolPlugins()
    local = WorkspaceInstructions()
    await local.init(config={"local": LocalOptions(tmp_path, (tmp_path,), True)})
    async with AsyncExitStack() as stack:
        await plugins.start(stack, {}, reserved=(), transport_name=None)
        with repl._capture_command_output() as output:
            await repl._run_skills_command(local, None, "reload", plugins, {"application": "repl"})
    assert Provider.instances[0].refreshed == 1
    assert "fixture:tools: Fixture guide summary" in "".join(output)
