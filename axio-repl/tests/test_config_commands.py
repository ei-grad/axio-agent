"""MCP diagnostics and explicit import preserve scope, secrets and source files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from axio_tools_local.paths import LocalPaths as Workspace
from axio_tools_mcp.import_formats import convert

from axio_repl.configuration import ConfigError, load_mcp_config
from axio_repl.mcp_import import plan_import


def write(path: Path, data: dict[str, Any]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data).encode()
    path.write_bytes(content)
    return content


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return Workspace.discover(root, root)


def test_claude_user_and_project_local_scopes_are_separate(workspace: Workspace, tmp_path: Path) -> None:
    home = tmp_path / "home"
    user = {"type": "http", "url": "https://user.test/mcp"}
    local = {"type": "http", "url": "https://local.test/mcp"}
    source = home / ".claude.json"
    original = write(
        source,
        {"mcpServers": {"same": user}, "projects": {str(workspace.project_root): {"mcpServers": {"same": local}}}},
    )
    first = plan_import(workspace, "claude", "user", "private", home=home)
    second = plan_import(workspace, "claude", "local", "private", home=home)
    assert first.data["mcpServers"]["same"]["url"] == user["url"]
    assert second.data["mcpServers"]["same"]["url"] == local["url"]
    assert not first.destination.parent.exists()
    second.write()
    assert source.read_bytes() == original
    assert second.destination.stat().st_mode & 0o777 == 0o600
    assert load_mcp_config(workspace)[0].effective["same"].url == local["url"]


def test_cursor_paths_environment_refs_and_copy(workspace: Workspace, tmp_path: Path) -> None:
    source = workspace.project_root / ".cursor/mcp.json"
    original = write(
        source,
        {
            "mcpServers": {
                "local": {
                    "command": "./bin/tool",
                    "args": ["scripts/server.py"],
                    "env": {"TOKEN": "${env:SOURCE_TOKEN}"},
                }
            }
        },
    )
    with pytest.raises(ConfigError, match="server-cwd"):
        plan_import(workspace, "cursor", "project", "private")
    plan = plan_import(workspace, "cursor", "project", "private", server_cwd=Path("."))
    item = plan.data["mcpServers"]["local"]
    assert item["command"] == str(workspace.cwd / "bin/tool")
    assert item["cwd"] == str(workspace.cwd)
    assert item["args"] == ["scripts/server.py"]
    assert item["envFrom"] == {"TOKEN": "SOURCE_TOKEN"}
    plan.write()
    assert source.read_bytes() == original
    loaded = load_mcp_config(workspace)[0].effective["local"]
    assert loaded.cwd == str(workspace.cwd) and loaded.env_from == {"TOKEN": "SOURCE_TOKEN"}


def test_project_scope_is_not_guessed_from_home_path(workspace: Workspace, tmp_path: Path) -> None:
    home = workspace.cwd
    write(home / ".cursor/mcp.json", {"mcpServers": {"server": {"url": "https://example.test"}}})
    plan = plan_import(workspace, "cursor", "project", "private", home=home)
    assert plan.scope == "project"
    with pytest.raises(ValueError, match="Cursor has user and project"):
        plan_import(workspace, "cursor", "local", "private", home=home)


def test_conflicts_require_explicit_replacement_and_preserve_other_entries(workspace: Workspace) -> None:
    source = workspace.cwd / ".cursor/mcp.json"
    write(source, {"mcpServers": {"same": {"url": "https://new.test"}}})
    destination = workspace.cwd / ".axio/mcp.local.json"
    original = write(destination, {"mcpServers": {"same": {"enabled": False}, "keep": {"enabled": False}}})
    plan = plan_import(workspace, "cursor", "project", "private")
    assert plan.conflicts == ("same",) and '"same": replace' in plan.describe()
    with pytest.raises(ValueError, match="--replace"):
        plan.write()
    assert destination.read_bytes() == original
    plan.write(replace=True)
    result = json.loads(destination.read_text())
    assert result["mcpServers"]["keep"] == {"enabled": False}
    assert result["mcpServers"]["same"] == {"type": "http", "url": "https://new.test"}


def test_destination_changed_after_preview_is_not_overwritten(workspace: Workspace) -> None:
    write(workspace.cwd / ".cursor/mcp.json", {"mcpServers": {"s": {"url": "https://example.test"}}})
    plan = plan_import(workspace, "cursor", "project", "private")
    changed = write(plan.destination, {"mcpServers": {"changed": {"enabled": False}}})
    with pytest.raises(ValueError, match="changed after preview"):
        plan.write(replace=True)
    assert plan.destination.read_bytes() == changed


@pytest.mark.parametrize(
    "entry",
    [
        {"type": "sse", "url": "https://example.test"},
        {"command": "tool", "envFile": ".env"},
        {"url": "https://example.test", "auth": {"CLIENT_SECRET": "secret"}},
        {"command": "tool", "args": ["${workspaceFolder}/secret"]},
        {"command": "tool", "env": {"TOKEN": "${VAR:-secret}"}},
        {"url": "https://example.test", "headers": {"Authorization": "Bearer ${env:TOKEN}"}},
    ],
)
def test_unsupported_features_fail_without_exposing_values(workspace: Workspace, entry: dict[str, Any]) -> None:
    source = workspace.cwd / ".cursor/mcp.json"
    write(source, {"mcpServers": {"bad": entry}})
    with pytest.raises(ConfigError) as error:
        plan_import(workspace, "cursor", "project", "private", server_cwd=workspace.cwd)
    assert "bad" in str(error.value) and "secret" not in str(error.value)


def test_claude_exact_refs_and_http_alias(workspace: Workspace) -> None:
    result = convert(
        "server",
        {
            "type": "streamable-http",
            "url": "https://example.test",
            "headers": {"Authorization": "${AUTHORIZATION}"},
        },
        "claude",
        workspace.cwd / ".claude.json",
        None,
    )
    assert result == {"type": "http", "url": "https://example.test", "headersFrom": {"authorization": "AUTHORIZATION"}}
    with pytest.raises(ConfigError, match="must specify type"):
        convert("s", {"url": "https://example.test"}, "claude", workspace.cwd / ".claude.json", None)


def test_secret_values_use_private_destination_and_stay_out_of_preview(workspace: Workspace) -> None:
    source = workspace.cwd / ".cursor/mcp.json"
    original = write(
        source,
        {
            "mcpServers": {
                "s": {
                    "url": "https://example.test/secret-path?key=secret-query",
                    "headers": {"Authorization": "secret-header"},
                }
            }
        },
    )
    with pytest.raises(ConfigError, match="--target private or user"):
        plan_import(workspace, "cursor", "project", "project")
    plan = plan_import(workspace, "cursor", "project", "private")
    assert all(value not in plan.describe() + repr(plan) for value in ("secret-path", "secret-query", "secret-header"))
    plan.write()
    assert source.read_bytes() == original
    assert json.loads(plan.destination.read_bytes())["mcpServers"]["s"]["headers"]["authorization"] == "secret-header"


def test_source_destination_alias_is_rejected(workspace: Workspace) -> None:
    write(workspace.cwd / ".mcp.json", {"mcpServers": {"s": {"type": "http", "url": "https://example.test"}}})
    with pytest.raises(ValueError, match="must differ"):
        plan_import(workspace, "claude", "project", "project")
