"""MCP servers for the REPL: configuration layers, connection lifecycle and status text.

Imported only when ``axio-tools-mcp`` is installed (the ``mcp`` extra).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from axio_tools_mcp import provider as mcp_provider

from .configuration import MCPConfiguration, connection_configs, load_mcp_config
from .paths import ConfigurationPaths
from .presentation import describe_mcp, explain_config

if TYPE_CHECKING:
    from axio_tools_local.instructions import Instructions
    from axio_tools_local.paths import LocalPaths

#: Agent tool names that MCP servers must not shadow in an explain-only check.
EXPLAIN_RESERVED = frozenset({"load_instruction", "read_local_skill"})


class MCPServers:
    """One REPL session's MCP provider and the configuration it was started from."""

    def __init__(self, workspace: ConfigurationPaths, files: Iterable[Path] = (), *, isolated: bool = False) -> None:
        self.workspace = workspace
        self.files = tuple(files)
        self.isolated = isolated
        # Looked up at call time so a test can substitute the provider class.
        self.provider = mcp_provider.MCPToolProvider()
        self.projects: tuple[MCPConfiguration, ...] = ()

    def load(self) -> None:
        """Read every configuration layer; a ConfigError names the file and leaves state unchanged."""
        self.projects = load_mcp_config(self.workspace, files=self.files, isolated=self.isolated)

    def set_status_callback(self, callback: Callable[[str], None]) -> None:
        self.provider.set_status_callback(callback)

    async def start(self, reserved: Iterable[str] = ()) -> None:
        await self.provider.reload(connection_configs(self.projects), reserved=set(reserved))

    async def reload(self, reserved: Iterable[str] = ()) -> None:
        """Reread configuration and reconnect; an invalid file keeps the running servers."""
        projects = load_mcp_config(self.workspace, files=self.files, isolated=self.isolated)
        await self.provider.reload(connection_configs(projects), reserved=set(reserved))
        self.projects = projects

    @property
    def configured(self) -> bool:
        return bool(self.provider.runtime.servers)

    def describe(self) -> str:
        return describe_mcp(self.provider.runtime, self.projects)

    def state(self) -> list[dict[str, Any]]:
        """JSON-ready connection state for the session journal."""
        return [
            {"server": server.alias, "state": server.state, "tools": len(server.tools)}
            for server in self.provider.runtime.servers
        ]

    def summary(self) -> str:
        servers = self.provider.runtime.servers
        connected = sum(server.state == "connected" for server in servers)
        return f"MCP: {connected}/{len(servers)} servers connected, {len(self.provider.runtime.tools)} tools"

    async def close(self) -> None:
        await self.provider.close()


async def explain(
    workspace: ConfigurationPaths,
    files: Iterable[Path],
    *,
    isolated: bool,
    instructions: Instructions | None = None,
    local_paths: LocalPaths | None = None,
) -> str:
    """Describe configuration and check every enabled server, without a model or a transport."""
    servers = MCPServers(workspace, files, isolated=isolated)
    servers.load()
    lines = [explain_config(workspace, servers.projects, instructions, local_paths)]
    try:
        await servers.start(EXPLAIN_RESERVED)
        lines.extend(["", "MCP connection check:", servers.describe()])
    finally:
        await servers.close()
    return "\n".join(lines)
