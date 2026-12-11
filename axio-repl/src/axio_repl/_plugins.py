"""Third-party tool providers and plain tools from the ``axio.tools.providers`` and ``axio.tools`` entry points."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterable
from contextlib import AsyncExitStack
from importlib.metadata import entry_points
from typing import Any

from axio.instructions import Instruction
from axio.plugins import (
    PluginCatalog,
    PluginSource,
    RefreshableToolProvider,
    ToolProvider,
    discover_tool_providers,
    discover_tools,
    standalone_tools,
)
from axio.tool import Tool

#: Distributions whose tools the REPL builds itself: the sandbox-aware local tools, the agent tools and MCP.
NATIVE_DISTRIBUTIONS = frozenset({"axio-tools-local", "axio-tools-mcp", "axio-tools-agents"})


def _distribution(source: PluginSource | None) -> str | None:
    return re.sub(r"[-_.]+", "-", source.distribution).lower() if source is not None else None


def transport_distributions() -> dict[str, str]:
    """Map each installed transport entry point to its distribution."""
    result: dict[str, str] = {}
    for point in entry_points(group="axio.transport"):
        dist = getattr(point, "dist", None)
        if dist is not None:
            result.setdefault(point.name, re.sub(r"[-_.]+", "-", dist.name).lower())
    return result


def _report(message: str) -> None:
    print(message, file=sys.stderr)


class ToolPlugins:
    """Started third-party providers and the plain tools the REPL adds beside its own."""

    def __init__(self) -> None:
        self.providers: dict[str, ToolProvider] = {}
        self.tools: list[Tool[Any]] = []

    async def start(
        self,
        stack: AsyncExitStack,
        configuration: dict[str, Any],
        *,
        reserved: Iterable[str],
        transport_name: str | None,
    ) -> None:
        """Initialize providers and collect plain tools; a failing plugin is reported and skipped.

        A transport package's plain tools (Google's media and search tools)
        are offered only when the active transport comes from that package.
        """
        taken = set(reserved)
        catalog = discover_tool_providers()
        for name, load_error in catalog.errors.items():
            if _distribution(catalog.sources.get(name)) not in NATIVE_DISTRIBUTIONS:
                _report(f"Provider {name!r} unavailable: {load_error}")
        for name, provider in catalog.entries.items():
            if _distribution(catalog.sources.get(name)) in NATIVE_DISTRIBUTIONS:
                continue
            provider_stack = await stack.enter_async_context(AsyncExitStack())
            provider_stack.push_async_callback(provider.close)
            try:
                await provider.init(config=configuration)
                clashes = sorted(taken.intersection(tool.name for tool in provider.all_tools))
                if clashes:
                    raise ValueError(f"tool names already in use: {', '.join(clashes)}")
            # Provider code is third-party; any failure disables only that provider.
            except Exception as error:
                _report(f"Provider {name!r} failed: {error}")
                await provider_stack.aclose()
                catalog.errors[name] = str(error)
                continue
            taken.update(tool.name for tool in provider.all_tools)
            self.providers[name] = provider

        plain = discover_tools()
        for name, load_error in plain.errors.items():
            if _distribution(plain.sources.get(name)) not in NATIVE_DISTRIBUTIONS:
                _report(f"Tool {name!r} unavailable: {load_error}")
        started = PluginCatalog(dict(self.providers), catalog.errors, catalog.sources)
        transports = transport_distributions()
        active = transports.get(transport_name) if transport_name else None
        for tool in standalone_tools(plain, started):
            distribution = _distribution(plain.sources.get(tool.name))
            if distribution in NATIVE_DISTRIBUTIONS:
                continue
            if distribution in transports.values() and distribution != active:
                continue
            if tool.name in taken:
                _report(f"Tool {tool.name!r} from {distribution} skipped: the name is already in use")
                continue
            taken.add(tool.name)
            self.tools.append(tool)

    async def refresh(self, configuration: dict[str, Any], report: Callable[[str], None] = _report) -> None:
        for name, provider in self.providers.items():
            if isinstance(provider, RefreshableToolProvider):
                try:
                    await provider.refresh(config=configuration)
                # Provider code is third-party; a failed refresh keeps its previous state.
                except Exception as error:
                    report(f"Provider {name!r} reload failed: {error}")

    def bind(self, agent: Any) -> None:
        """Let providers attach per-agent hooks, as the local provider does."""
        for provider in self.providers.values():
            bind = getattr(provider, "bind", None)
            if callable(bind):
                bind(agent)

    def instructions(self) -> list[Instruction]:
        return [item for provider in self.providers.values() for item in provider.get_instructions()]
