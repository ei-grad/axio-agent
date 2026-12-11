"""Installed entry points work without importing optional transport packages."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest


@pytest.fixture
def plugin_install(tmp_path: Path) -> Path:
    """Install the independent fixture's files and metadata without a build backend."""
    source = Path(__file__).parent / "fixtures" / "transport-plugin"
    project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
    target = tmp_path / "site-packages"
    shutil.copytree(source / "src", target)
    metadata = target / "axio_fixture_transport-0.0.1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {project['name']}\nVersion: {project['version']}\n"
    )
    (metadata / "entry_points.txt").write_text(
        "\n".join(
            f"[{group}]\n" + "".join(f"{name} = {value}\n" for name, value in entries.items())
            for group, entries in project["entry-points"].items()
        )
    )
    return target


_BOOTSTRAP = """
import sys
from importlib.abc import MetaPathFinder
from pathlib import Path
# Import failures simulate an environment with no installed built-in providers.
# Discovery itself uses real importlib metadata, including the fixture package.
class NoBuiltins(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith('axio_transport_'):
            raise ModuleNotFoundError('optional provider is not installed')
sys.meta_path.insert(0, NoBuiltins())
sys.path.insert(0, sys.argv[1])
"""


def test_external_package_runs_tui(plugin_install: Path, tmp_path: Path) -> None:
    script = (
        _BOOTSTRAP
        + """
import asyncio
from axio import MemoryContextStore
from axio_tui.options import StartupOptions
from axio_tools_local.paths import LocalPaths as Workspace
import axio_tui.app as ui
from fixture_transport import plugin, instructions
from axio.testing import StubTransport, make_tool_use_response, make_text_response
from axio.permission_policy import Approval
from unittest.mock import AsyncMock
ui.DB_PATH = Path.cwd() / 'tui.db'
ui.discover_tools_plugins = lambda: {}
ui.discover_guards = lambda: {}
async def run():
    app = ui.AgentApp(paths=Workspace.discover(Path.cwd()), options=StartupOptions(isolated=True))
    async with app.run_test():
        await asyncio.wait_for(app.ready.wait(), 10)
        assert app._agent is not None
        assert app._transports.available == ['fixture-plugin']
        assert app._transports.display_name('fixture-plugin') == 'Independent fixture'
        await app._reconfigure_transport('fixture-plugin')
        assert app._role_bindings[ui.ModelRole.CHAT].transport == 'fixture-plugin'
        assert await app._agent.run('hello', MemoryContextStore()) == 'fixture reply from fixture-first'
        assert any(i.id == 'fixture:plain' for i in app._agent._catalog())
        app._permissions.prompt = AsyncMock(return_value=Approval('allow'))
        app._agent.transport = StubTransport([
            make_tool_use_response('load_instruction', tool_input={'id': 'fixture:plain'}),
            make_tool_use_response('load_instruction', tool_input={'id': 'fixture:tools'}),
            make_tool_use_response('fixture_answer', tool_input={'message': 'fixture'}),
            make_text_response('loaded'),
        ])
        context = MemoryContextStore()
        assert await app._agent.run('load', context) == 'loaded'
        assert any('fixture tool answer' in str(m.content) for m in await context.get_history())
        selected = app._transports.make_transport('fixture-plugin', plugin.opened[0].models['fixture-second'])
        assert selected.session is plugin.opened[0].session
    assert plugin.opened[0].closed and plugin.opened[0].session.closed
    assert instructions.opened and instructions.opened[0].closed
asyncio.run(run())
"""
    )
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), str(plugin_install)],
        cwd=tmp_path,
        env={**os.environ, "AXIO_FIXTURE_API_KEY": "fixture", "XDG_CONFIG_HOME": str(tmp_path / "config")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_repl_import_and_help_without_any_transport(tmp_path: Path) -> None:
    script = (
        _BOOTSTRAP
        + """
import axio_repl
sys.argv = ['axio-repl', '--help']
axio_repl.main_sync()
"""
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--transport" in result.stdout


class _FixtureEntryPoint:
    name = "fixture-plugin"

    @staticmethod
    def load() -> object:
        from fixture_transport import plugin

        return plugin


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [False, True])
async def test_plugin_transport_runs_a_one_shot_prompt_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], explicit: bool
) -> None:
    import axio_repl

    monkeypatch.syspath_prepend(str(Path(__file__).parent / "fixtures" / "transport-plugin" / "src"))
    from fixture_transport import plugin

    monkeypatch.setattr(plugin, "opened", [])
    monkeypatch.setattr(axio_repl, "entry_points", lambda *, group: [_FixtureEntryPoint()])
    monkeypatch.setenv("AXIO_FIXTURE_API_KEY", "fixture")
    monkeypatch.setenv("AXIO_PEER_DIR", str(tmp_path / "peers"))
    monkeypatch.chdir(tmp_path)
    transport = ["--transport", "fixture-plugin"] if explicit else []
    arguments = ["--model", "fixture-second", "--sandbox", "none", "--no-session-log", "hello"]
    monkeypatch.setattr(sys, "argv", ["axio-repl", *transport, *arguments])

    await axio_repl.main()

    assert "fixture reply from fixture-second" in capsys.readouterr().out
    # The plugin opened one transport; the model switch cloned it, and exit closed the opened one.
    assert len(plugin.opened) == 1 and plugin.opened[0].closed
    assert plugin.opened[0].session.closed


@pytest.mark.asyncio
async def test_plugin_transport_rejects_settings_it_does_not_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import axio_repl

    monkeypatch.syspath_prepend(str(Path(__file__).parent / "fixtures" / "transport-plugin" / "src"))
    from fixture_transport import plugin

    monkeypatch.setattr(plugin, "opened", [])
    monkeypatch.setattr(axio_repl, "entry_points", lambda *, group: [_FixtureEntryPoint()])
    monkeypatch.setenv("AXIO_FIXTURE_API_KEY", "fixture")
    monkeypatch.chdir(tmp_path)
    for flags in (["--temperature", "0.5"], ["--account", "x"]):
        monkeypatch.setattr(
            sys, "argv", ["axio-repl", "--transport", "fixture-plugin", *flags, "--no-session-log", "hi"]
        )
        with pytest.raises(SystemExit) as raised:
            await axio_repl.main()
        assert raised.value.code == 2
    assert plugin.opened == []
