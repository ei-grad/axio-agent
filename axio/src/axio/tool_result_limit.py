"""Bound the text a tool returns before the model reads it."""

from __future__ import annotations

import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

#: Room the notice needs beside the kept text, path excluded.
_NOTICE_RESERVE = 400


@dataclass(frozen=True, slots=True)
class ToolResultLimit:
    """Cut a tool result longer than ``max_chars`` down to its first and last parts.

    Every result passes through here, whatever tool produced it, so one tool with no limit of
    its own (a search over minified files, a directory listing, an MCP call) cannot overflow the
    context window in a single step. With ``spill_dir`` set the whole text is saved to a file
    there first, and the notice in the cut names it, so the model can read the rest in parts.
    The directory has to be one the model's tools can read.
    """

    max_chars: int = 32_768
    spill_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.max_chars < 2 * _NOTICE_RESERVE:
            raise ValueError(f"max_chars must be at least {2 * _NOTICE_RESERVE}")

    def apply(self, tool_name: str, text: str) -> str:
        """Return ``text`` itself if it fits, otherwise its ends around a notice.

        Blocking: it may write the whole text to a file.
        """
        if len(text) <= self.max_chars:
            return text
        saved = self._save(tool_name, text)
        if saved is not None:
            where = (
                f"The full output is saved to {saved}; read it in parts (read_file with"
                " start_line/end_line or max_chars) or search it."
            )
        else:
            where = "The full output was not saved; call the tool again with narrower arguments to see the rest."
        budget = max(0, self.max_chars - _NOTICE_RESERVE - (len(str(saved)) if saved is not None else 0))
        head = budget // 2
        tail = budget - head
        notice = (
            f"\n\n[... tool output truncated: {len(text)} chars, showing the first {head}"
            f" and the last {tail}. {where}]\n\n"
        )
        return text[:head] + notice + text[len(text) - tail :]

    def _save(self, tool_name: str, text: str) -> Path | None:
        if self.spill_dir is None:
            return None
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", tool_name)[:40]
        try:
            fd, path = tempfile.mkstemp(prefix=f".axio-tool-output-{safe_name}-", suffix=".log", dir=self.spill_dir)
            with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as f:
                f.write(text)
        except OSError as exc:
            logger.warning("Could not save the full output of %s to %s: %s", tool_name, self.spill_dir, exc)
            return None
        return Path(path)
