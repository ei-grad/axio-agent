"""Exercise skill discovery, lazy reads and REPL lifecycle through MCP."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from aiohttp_tiny_mcp.testing import serving
from axio.events import StreamEvent
from axio.messages import Message
from axio.models import Capability, ModelRegistry, ModelSpec
from axio.testing import make_text_response
from axio.tool import Tool
from axio_tools_local.paths import LocalPaths as Workspace
from axio_tools_mcp.config import MCPServerConfig
from axio_tools_mcp.runtime import MCPRuntime

import axio_repl as repl
from axio_repl import _mcp
from axio_repl._local import WorkspaceInstructions
from axio_repl.configuration import ConfigError, connection_configs, load_mcp_config
from axio_repl.presentation import describe_mcp_skills

from .instruction_helpers import instruction_text
from .skills_server import INSTRUCTIONS, REFERENCE, SKILL_URI, skill_registry

pytestmark = pytest.mark.asyncio


def configurations(root: Path, entries: dict[str, Any]) -> tuple[MCPServerConfig, ...]:
    path = root / ".mcp.json"
    path.write_text(json.dumps({"mcpServers": entries}))
    return connection_configs(load_mcp_config(Workspace.discover(root, root), files=[path], isolated=True))


async def test_http_lazy_reads_namespace_reload_and_cleanup(tmp_path: Path) -> None:
    reads: list[str] = []
    runtime = MCPRuntime()
    async with serving(skill_registry(reads)) as url:
        projects = configurations(tmp_path, {name: {"url": url} for name in ("first", "second")})
        try:
            await runtime.reload(projects, reserved=set())
            assert reads == []
            assert "first:planning" in describe_mcp_skills(runtime)
            assert "second:planning" in describe_mcp_skills(runtime)
            assert INSTRUCTIONS not in (await instruction_text(runtime, "skills"))
            tools = {tool.name: tool for tool in runtime.tools}
            for name in ("first", "second"):
                result = json.loads(await tools[f"{name}__read_skill"](uri=SKILL_URI))
                assert result["server"] == name
                assert result["text"] == INSTRUCTIONS
                result = json.loads(await tools[f"{name}__read_skill"](uri=SKILL_URI, path="references/details.md"))
                assert result["text"] == REFERENCE
            assert reads == ["SKILL.md", "references/details.md"] * 2
            await runtime.reload(configurations(tmp_path, {"first": {"enabled": False}}), reserved=set())
            assert (await instruction_text(runtime, "skills")) == ""
            assert describe_mcp_skills(runtime) == "No MCP skills available."
            assert not runtime.tools
        finally:
            await runtime.close()


async def test_stdio_skill_and_tool_requests_share_connection(tmp_path: Path) -> None:
    runtime = MCPRuntime()
    try:
        await runtime.reload(
            configurations(
                tmp_path,
                {"s": {"command": sys.executable, "args": [str(Path(__file__).with_name("skills_server.py"))]}},
            ),
            reserved=set(),
        )
        tools = {tool.name: tool for tool in runtime.tools}
        results = await asyncio.gather(
            tools["s__read_skill"](uri=SKILL_URI),
            tools["s__ping"](),
            tools["s__read_skill"](uri=SKILL_URI, path="references/details.md"),
        )
        assert json.loads(results[0])["text"] == INSTRUCTIONS
        assert results[1] == "pong"
        assert json.loads(results[2])["text"] == REFERENCE
        session = runtime.servers[0].session
        assert session is not None and session.process is not None
        process = session.process
    finally:
        await runtime.close()
    assert process.returncode is not None


async def test_bad_skill_catalog_keeps_server_tools(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runtime = MCPRuntime()
    async with serving(skill_registry([], broken=True)) as url:
        try:
            await runtime.reload(configurations(tmp_path, {"s": {"url": url}}), reserved=set())
            assert runtime.servers[0].state == "connected"
            assert {tool.name for tool in runtime.tools} == {"s__ping", "s__list_resources", "s__read_resource"}
            assert await runtime.tools[0]() == "pong"
            assert "skill discovery failed" in describe_mcp_skills(runtime)
            assert "skill discovery failed" in capsys.readouterr().err
            assert "notes://guide" in (await instruction_text(runtime, "resources"))
        finally:
            await runtime.close()


@pytest.mark.parametrize("name", ["read_skill", "read_resource", "list_resources"])
async def test_reader_name_collision_closes_connections(tmp_path: Path, name: str) -> None:
    runtime = MCPRuntime()
    async with serving(skill_registry([])) as url:
        with pytest.raises(ConfigError, match="Duplicate MCP tool"):
            await runtime.reload(configurations(tmp_path, {"s": {"url": url}}), reserved={f"s__{name}"})
        assert not runtime.tools
        assert not (await instruction_text(runtime, "skills"))
        assert not (await instruction_text(runtime, "resources"))


async def test_resource_cancellation_removes_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = MCPRuntime()
    async with serving(skill_registry([])) as url:
        try:
            await runtime.reload(configurations(tmp_path, {"s": {"url": url}}), reserved=set())
            session = runtime.servers[0].session
            assert session is not None and session.client is not None
            monkeypatch.setattr(session.client, "read_resource", AsyncMock(side_effect=asyncio.CancelledError))
            with pytest.raises(asyncio.CancelledError):
                await session.read_resource(SKILL_URI)
            assert runtime.servers[0].state == "error"
            assert not runtime.tools
            assert not (await instruction_text(runtime, "skills"))
        finally:
            await runtime.close()


def write_local_skill(root: Path) -> Path:
    source = root / "skills/local-plan/SKILL.md"
    source.parent.mkdir(parents=True)
    source.write_text("---\nname: local-plan\ndescription: Plan locally\n---\nLocal workflow.\n")
    return source


async def test_one_shot_run_offers_local_and_mcp_skill_catalogs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[str] = []
    systems: list[str] = []
    offered: list[set[str]] = []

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
            systems.append(system)
            offered.append({tool.name for tool in tools})
            for event in make_text_response("done"):
                yield event

    async with serving(skill_registry(reads)) as url:
        configurations(tmp_path, {"s": {"url": url}})
        write_local_skill(tmp_path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("AXIO_PEER_DIR", str(tmp_path / "peers"))
        monkeypatch.setattr(repl, "_select_transport", lambda name, credential_override=False: (Transport, ""))
        arguments = ["--skills-dir", "skills", "--sandbox", "none", "--no-session-log", "plan"]
        monkeypatch.setattr(sys, "argv", ["axio-repl", "--transport", "stub", *arguments])
        await repl.main()

    system = systems[0]
    assert "s:planning" in system and "local-plan" in system
    assert SKILL_URI in system and INSTRUCTIONS not in system and "Local workflow." not in system
    assert {"load_instruction", "s__read_skill"} <= offered[0]
    # Skills load lazily: listing the catalog reads nothing.
    assert reads == []


async def test_skills_command_lists_and_reloads_both_catalogs(tmp_path: Path) -> None:
    from axio_tools_local.provider import LocalOptions

    reads: list[str] = []
    local = WorkspaceInstructions()
    await local.init(config={"local": LocalOptions(tmp_path, (tmp_path,), True, (), (Path("skills"),))})
    async with serving(skill_registry(reads)) as url:
        path = tmp_path / "extra.json"
        path.write_text(json.dumps({"mcpServers": {"s": {"url": url}}}))
        servers = _mcp.MCPServers(Workspace.discover(tmp_path, tmp_path), [path], isolated=True)
        servers.load()
        try:
            await servers.start()
            with repl._capture_command_output() as output:
                assert await repl._run_skills_command(local, servers, "") is None
            assert "local:local-plan" not in "".join(output)
            assert "s:planning" in "".join(output)

            write_local_skill(tmp_path)
            with repl._capture_command_output() as output:
                assert await repl._run_skills_command(local, servers, "reload") == ["local-plan"]
            assert "local:local-plan" in "".join(output)
            assert local.all_tools == []
            assert [tool.name for tool in (await local.get_instructions()[0].load()).tools] == ["read_local_skill"]
        finally:
            await servers.close()
