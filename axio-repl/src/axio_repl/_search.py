"""Text search over a directory tree, in one file so it can run in two places.

On the host :func:`search` is called directly. Inside a Docker sandbox the tools
execute in a container that shares nothing but the workspace, so the same logic
is shipped there as source and run through the sandbox's ``run_python``. Keeping
it importable *and* self-contained is what lets both paths behave identically —
same walk order, same skip list, same Python regex dialect, same output format.

Nothing here may import from the rest of axio-repl: in the container only the
standard library exists.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules"}

#: A matching line longer than this is shown as a window around its match. Minified code and
#: one-line DDL otherwise put tens of kilobytes into the result per hit.
MAX_LINE_CHARS = 400
_CONTEXT_BEFORE = 120


def clip_line(line: str, start: int, end: int) -> str:
    if len(line) <= MAX_LINE_CHARS:
        return line
    begin = max(0, min(start - _CONTEXT_BEFORE, len(line) - MAX_LINE_CHARS))
    stop = min(len(line), begin + max(MAX_LINE_CHARS, end - start + _CONTEXT_BEFORE))
    head = "…" if begin else ""
    tail = "…" if stop < len(line) else ""
    return (
        f"{head}{line[begin:stop]}{tail} [line is {len(line)} chars, showing {begin + 1}-{stop};"
        " read_file with start_line/end_line and max_chars reads it whole]"
    )


def iter_files(base: Path, skip: set[str]) -> Iterator[Path]:
    for current_dir, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in skip and not d.startswith(".")]
        for name in sorted(files):
            if not name.startswith("."):
                yield Path(current_dir) / name


def search(query: str, path: str = ".", regex: bool = False, max_results: int = 100) -> str:
    base = Path(path).resolve()
    if not base.exists():
        return f"error: path not found: {path}"

    try:
        pattern = re.compile(query) if regex else None
    except re.error as exc:
        return f"error: invalid regex: {exc}"

    matches: list[str] = []
    files = [base] if base.is_file() else list(iter_files(base, SKIP_DIRS))
    for file_path in files:
        if len(matches) >= max_results:
            break
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for idx, line in enumerate(text.splitlines(), start=1):
            if pattern:
                found = pattern.search(line)
                span = found.span() if found else None
            else:
                at = line.find(query)
                span = (at, at + len(query)) if at >= 0 else None
            if span is not None:
                matches.append(f"{file_path}:{idx}: {clip_line(line, *span)}")
                if len(matches) >= max_results:
                    break

    if not matches:
        return f"No matches for {query!r}"
    return "\n".join(matches)


if __name__ == "__main__":
    # Entry point for the sandboxed copy. The sandbox runs the script with no
    # arguments, so parameters arrive as a JSON object on stdin — which also
    # keeps regexes clear of shell quoting.
    print(search(**json.loads(sys.stdin.read())), end="")
