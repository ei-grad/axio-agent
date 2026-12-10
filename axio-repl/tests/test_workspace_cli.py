from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import aiohttp
import pytest
from axio.events import StreamEvent
from axio.messages import Message
from axio.models import Capability, ModelRegistry, ModelSpec
from axio.testing import make_text_response, make_tool_use_response
from axio.tool import Tool

import axio_repl as repl


@pytest.fixture
def cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    directory = root / "service"
    directory.mkdir(parents=True)
    (root / ".git").write_text("gitdir: elsewhere\n")
    (root / "AGENTS.md").write_text("project instructions")
    (directory / "AGENTS.md").write_text("service instructions")
    monkeypatch.chdir(directory)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return directory


@pytest.mark.asyncio
async def test_explain_needs_no_transport_or_history(
    cwd: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["axio-repl", "--instructions-explain", "new.py"])
    forbidden = Mock(side_effect=AssertionError("must not start the REPL"))
    monkeypatch.setattr(repl, "_select_transport", forbidden)
    monkeypatch.setattr(aiohttp, "ClientSession", forbidden)
    await repl.main()
    output = capsys.readouterr().out
    assert f"Working directory: {cwd}" in output
    assert f"Workspace root: {cwd.parent}" in output
    assert f"Target: {cwd / 'new.py'}" in output
    assert f"Scope: {cwd}" in output
    assert f"1. {cwd.parent / 'AGENTS.md'}" in output
    assert f"2. {cwd / 'AGENTS.md'}" in output
    assert "project instructions" not in output
    forbidden.assert_not_called()


@pytest.mark.asyncio
async def test_explain_other_workspace_and_isolated(
    cwd: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    other = cwd.parent.parent / "other"
    other.mkdir()
    (other / "AGENTS.md").write_text("other instructions")
    explicit = cwd / "custom.md"
    explicit.write_text("session instructions")
    args = ["axio-repl", "--workspace-root", str(other), "--instructions-explain", str(other / "file.py")]
    monkeypatch.setattr(sys, "argv", args)
    await repl.main()
    output = capsys.readouterr().out
    assert f"1. {other / 'AGENTS.md'}" in output
    assert str(cwd / "AGENTS.md") not in output
    monkeypatch.setattr(sys, "argv", [*args, "--isolated", "--instructions-file", "custom.md"])
    await repl.main()
    output = capsys.readouterr().out
    assert f"1. {explicit}" in output
    assert str(other / "AGENTS.md") not in output


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["limit", "encoding", "missing", "overlap"])
async def test_instruction_error_precedes_transport_selection(
    cwd: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], bad: str
) -> None:
    args = ["axio-repl"]
    if bad == "limit":
        args += ["--instructions-max-bytes", "1"]
    elif bad == "encoding":
        (cwd / "AGENTS.md").write_bytes(b"\xff")
    elif bad == "missing":
        args += ["--instructions-file", "missing.md"]
    else:
        args += ["--workspace-root", str(cwd)]
    monkeypatch.setattr(sys, "argv", args)
    forbidden = Mock(side_effect=AssertionError("must not select a transport"))
    monkeypatch.setattr(repl, "_select_transport", forbidden)
    with pytest.raises(SystemExit) as error:
        await repl.main()
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
    forbidden.assert_not_called()


def recording_transport(responses: list[list[StreamEvent]], systems: list[str]) -> type[Any]:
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
            for event in responses[min(len(systems), len(responses)) - 1]:
                yield event

    return Transport


@pytest.mark.asyncio
async def test_one_shot_run_sends_scoped_instructions_and_refreshes_them_for_accessed_paths(
    cwd: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nested = cwd / "nested"
    nested.mkdir()
    (nested / "AGENTS.md").write_text("NESTED_RULE")
    (nested / "data.txt").write_text("data")
    systems: list[str] = []
    transport = recording_transport(
        [
            make_tool_use_response("read_file", "read1", {"path": "nested/data.txt"}),
            make_tool_use_response("read_file", "read2", {"path": "nested/data.txt"}),
            make_text_response("done"),
        ],
        systems,
    )
    monkeypatch.setenv("AXIO_PEER_DIR", str(tmp_path / "peers"))
    monkeypatch.setattr(repl, "_select_transport", lambda name, credential_override=False: (transport, ""))
    monkeypatch.setattr(
        sys, "argv", ["axio-repl", "--transport", "stub", "--sandbox", "none", "--no-session-log", "read it"]
    )

    await repl.main()

    first = systems[0]
    assert first.count("project instructions") == 1 and first.count("service instructions") == 1
    assert 'scope: "' + str(cwd) + '"' in first
    assert f"Workspace root: {cwd.parent}" in first
    assert "NESTED_RULE" not in first
    # The first read reaches a directory with its own AGENTS.md: the batch waits for the model to see it.
    assert "NESTED_RULE" in systems[1] and f'scope: "{nested}"' in systems[1]
    assert len(systems) == 3


@pytest.mark.asyncio
async def test_isolated_one_shot_run_uses_only_explicit_instruction_files(
    cwd: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (cwd / "session.md").write_text("SESSION_RULE")
    systems: list[str] = []
    transport = recording_transport([make_text_response("done")], systems)
    monkeypatch.setenv("AXIO_PEER_DIR", str(tmp_path / "peers"))
    monkeypatch.setattr(repl, "_select_transport", lambda name, credential_override=False: (transport, ""))
    arguments = ["--isolated", "--instructions-file", "session.md", "--no-session-log", "hello"]
    monkeypatch.setattr(sys, "argv", ["axio-repl", "--transport", "stub", "--sandbox", "none", *arguments])

    await repl.main()

    assert "SESSION_RULE" in systems[0]
    assert "project instructions" not in systems[0] and "service instructions" not in systems[0]
