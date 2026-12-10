"""Scoped AGENTS.md instructions and local skills for the REPL's own tool set."""

from __future__ import annotations

from typing import Any

from axio.tool import Tool
from axio_tools_local.provider import LocalSkillInstruction, LocalToolProvider


class WorkspaceInstructions(LocalToolProvider):
    """A local provider that contributes instructions and skills but no tools.

    The REPL keeps its own sandbox-aware file and shell tools, and ``--tools``
    must stay the only way to widen them, so a loaded skill brings only its
    reader. Bind every agent separately with :meth:`bind`, child agents included.
    """

    @property
    def all_tools(self) -> list[Tool[Any]]:
        return []

    async def reload(self) -> None:
        await self.skills.reload()
        tools = (self.skills.reader,)
        self._instructions = tuple(
            LocalSkillInstruction(skill, tools) for skill in self.skills.catalog.skills.values()
        )
