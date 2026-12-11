"""Account transports keep the REPL's one-transport contract across models, effort and accounts."""

from __future__ import annotations

import copy
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import aiohttp
import pytest
from axio.effort import EffortMechanism
from axio.events import StreamEvent
from axio.messages import Message
from axio.models import Capability, ModelSpec
from axio.testing import make_text_response
from axio.tool import Tool
from axio.transport import TransportEntry
from axio_transport_openai import ChatGPTTransport, accounts, app_auth
from axio_transport_openai.credential_stores import FileCredentialStore
from axio_transport_openai.credentials import save_account
from axio_transport_openai.oauth import ChatGPTAccount, ChatGPTOAuth
from axio_transport_openai.session import ChatGPTSession
from axio_transport_openai.subscription import ChatGPTResponses

import axio_repl as repl
from axio_repl._accounts import LOGIN_HINT, AccountCommands, ManagedTransport

CATALOG = {
    "models": [
        {
            "slug": name,
            "display_name": name,
            "visibility": "list",
            "input_modalities": ["text", "image"],
            "supports_parallel_tool_calls": True,
            "supported_reasoning_levels": [{"effort": "low"}],
            "context_window": 500_000,
        }
        for name in ("gpt-6-luna", "gpt-6.1-sol")
    ]
}


@pytest.mark.asyncio
@pytest.mark.parametrize("first_login", [False, True])
async def test_one_shot_chatgpt_run_uses_the_selected_account_model_and_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], first_login: bool
) -> None:
    path = tmp_path / "credentials"
    opened: list[ChatGPTTransport] = []
    closed: list[bool] = []
    requests: list[tuple[ChatGPTTransport, str]] = []
    login = AsyncMock()
    if first_login:

        async def sign_in(*, credentials: Path) -> ChatGPTAccount:
            assert credentials == path
            result = ChatGPTAccount("chosen", "host", "https://auth.openai.com", "subject")
            await save_account(FileCredentialStore(credentials), result)
            return result

        login.side_effect = sign_in
    monkeypatch.setattr(app_auth, "sign_in", login)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(app_auth, "_confirm_chatgpt_login", AsyncMock(return_value=True))

    @asynccontextmanager
    async def open_account(
        store: FileCredentialStore, http: aiohttp.ClientSession, *, client_id: str | None
    ) -> AsyncIterator[ChatGPTTransport]:
        assert store.path == path
        if first_login:
            assert client_id is None and await store.selected_account() == "chosen"
        else:
            assert client_id == "chosen"
        account = ChatGPTSession(store, ChatGPTOAuth(http, "host"), "chosen")
        transport = ChatGPTTransport(account=account, session=http)
        with patch.object(ChatGPTResponses, "fetch_models", AsyncMock(return_value=CATALOG)):
            await transport.fetch_models()
        opened.append(transport)
        try:
            yield transport
        finally:
            await account.close()
            closed.append(True)

    async def stream(
        self: ChatGPTTransport, messages: list[Message], tools: list[Tool[Any]], system: str
    ) -> AsyncIterator[StreamEvent]:
        requests.append((self, system))
        for event in make_text_response("done"):
            yield event

    monkeypatch.setattr(accounts, "open_chatgpt", open_account)
    monkeypatch.setattr(ChatGPTTransport, "stream", stream)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AXIO_PEER_DIR", str(tmp_path / "peers"))
    account = [] if first_login else ["--account", "chosen"]
    arguments = ["--credentials", str(path), "--model", "gpt-6.1-sol", "--effort", "low"]
    monkeypatch.setattr(
        sys,
        "argv",
        ["axio-repl", "--transport", "chatgpt", *account, *arguments, "--sandbox", "none", "--no-session-log", "hi"],
    )

    await repl.main()

    [(current, system)] = requests
    # The model change cloned the transport; the account session stays the one that was opened.
    assert current is not opened[0] and current.account is opened[0].account
    assert current.model is not None and current.model.id == "gpt-6.1-sol"
    assert current.reasoning_effort == "low"
    assert "gpt-6.1-sol" in system
    assert closed == [True]
    assert login.await_count == int(first_login)
    assert "done" in capsys.readouterr().out


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flags",
    [
        ["--account", "id"],
        ["--transport", "chatgpt", "--temperature", "0.5"],
        ["--transport", "chatgpt", "--max-tokens", "50"],
        ["--transport", "chatgpt", "--debug"],
        ["--transport", "chatgpt", "--transport-base-url", "http://127.0.0.1:1/v1"],
        ["--transport", "llama-cpp", "--account", "id"],
    ],
)
async def test_invalid_account_options_fail_before_any_account_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    opened = AsyncMock()
    monkeypatch.setattr(accounts, "open_chatgpt", opened)
    monkeypatch.setattr(app_auth, "_offer_chatgpt_login", opened)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["axio-repl", *flags, "--no-session-log", "hi"])
    with pytest.raises(SystemExit) as raised:
        await repl.main()
    assert raised.value.code == 2
    opened.assert_not_called()


class Inner:
    """A plugin transport that pins its model and counts reasoning levels per model."""

    def __init__(self, model: ModelSpec, account: str = "a") -> None:
        self.model = model
        self.account = account
        self.reasoning_effort: str | None = None
        self.last_usage: object = "used"

    @staticmethod
    def supported_thinking_levels(model: ModelSpec) -> tuple[str, ...]:
        return ("low", "high") if Capability.reasoning in model.capabilities else ()


class Plugin:
    display_name = "Fixture"
    auth = None

    @staticmethod
    def select_model(transport: Inner, model: ModelSpec) -> Inner:
        selected = copy.copy(transport)
        selected.model = model
        return selected


REASONING = ModelSpec("thinker", frozenset({Capability.text, Capability.reasoning}))
PLAIN = ModelSpec("plain", frozenset({Capability.text}))


def test_model_assignment_selects_through_the_plugin_and_copies_stay_independent() -> None:
    first = Inner(REASONING)
    transport = ManagedTransport(TransportEntry.from_target("fixture", Plugin), first)

    transport.model = PLAIN
    assert transport.inner is not first and transport.model is PLAIN and first.model is REASONING

    child = copy.copy(transport)
    child.last_usage = None
    assert transport.last_usage == "used"
    child.model = REASONING
    assert transport.model is PLAIN


def test_effort_maps_to_the_models_reasoning_levels() -> None:
    transport = ManagedTransport(TransportEntry.from_target("fixture", Plugin), Inner(REASONING))

    state = transport.configure_effort("high")
    assert (state.mechanism, transport.reasoning_effort, state.allowed) == (
        EffortMechanism.native_effort,
        "high",
        ("low", "high"),
    )
    with pytest.raises(ValueError, match="Valid values: low, high"):
        transport.configure_effort("max")
    assert transport.configure_effort(None).requested is None and transport.reasoning_effort is None

    transport.model = PLAIN
    assert transport.configure_effort("high").mechanism is EffortMechanism.prompt_fallback


class FakeAuth:
    def __init__(self) -> None:
        self.selected: list[str] = []
        self.logged_out: list[Inner] = []

    async def describe_accounts(self, credentials: Path | None, transport: Inner) -> str:
        return f"a  active\nb  ({credentials})"

    async def select_account(self, credentials: Path | None, account: str) -> None:
        if account == "unselectable":
            raise RuntimeError("store is read-only")
        self.selected.append(account)

    async def logout(self, transport: Inner) -> None:
        self.logged_out.append(transport)

    def account_id(self, transport: Inner) -> str:
        return transport.account

    @staticmethod
    def format_error(error: Exception) -> str:
        return f"formatted: {error}"


@pytest.mark.asyncio
async def test_account_commands_list_switch_and_log_out() -> None:
    auth = FakeAuth()
    plugin = type("AuthPlugin", (Plugin,), {"auth": auth, "format_error": FakeAuth.format_error})
    transport = ManagedTransport(TransportEntry.from_target("fixture", plugin), Inner(PLAIN))
    output: list[str] = []
    events: list[str] = []

    async def open_account(account: str) -> Inner:
        if account == "broken":
            raise RuntimeError("no such account")
        return Inner(REASONING, account)

    async def switched() -> None:
        events.append("switch")

    async def cleared() -> None:
        events.append("clear")

    commands = AccountCommands(transport, Path("creds"), open_account, switched, cleared, output.append)

    assert await commands.run("/account") is None
    assert output.pop() == "a  active\nb  (creds)"
    assert await commands.run("/account b") == "b"
    assert (commands.account_id, transport.model, auth.selected, events) == ("b", REASONING, ["b"], ["switch"])
    assert output.pop() == "Fixture account ready. Model: thinker. History cleared."
    assert await commands.run("/account broken") is None
    assert output.pop() == "formatted: no such account" and commands.account_id == "b"
    assert await commands.run("/account unselectable") is None
    assert output.pop() == "formatted: store is read-only" and commands.account_id == "b"
    assert await commands.run("/login") is None
    assert output.pop() == LOGIN_HINT
    assert await commands.run("/logout") == ""
    assert auth.logged_out == [transport.inner] and events == ["switch", "clear"]


class EntryPoint:
    def __init__(self, name: str, target: object) -> None:
        self.name = name
        self.target = target

    def load(self) -> object:
        return self.target


def test_auto_selection_follows_catalogue_metadata(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    subscription = type("Subscription", (), {"env_vars": ("SUB_KEY",), "auto_select": False, "auth": FakeAuth()})
    keyed = type("Keyed", (), {"env_vars": ("KEYED_KEY",)})
    entries = [EntryPoint("subscription", subscription), EntryPoint("keyed", keyed)]
    monkeypatch.setattr(repl, "entry_points", lambda *, group: entries)
    monkeypatch.setenv("SUB_KEY", "set")
    monkeypatch.delenv("KEYED_KEY", raising=False)

    with pytest.raises(SystemExit):
        repl._select_transport(None)
    error = capsys.readouterr().err
    assert "KEYED_KEY  (keyed)" in error and "SUB_KEY" not in error
    assert "--transport subscription" in error

    monkeypatch.setenv("KEYED_KEY", "set")
    assert repl._select_transport(None) == (keyed, "keyed")
    assert repl._select_transport("subscription") == (subscription, "subscription")


def test_registered_account_transports_are_listed() -> None:
    names = {entry.name for entry in repl._discover_transports().available.values() if entry.auth is not None}
    assert {"chatgpt", "antigravity"} <= names
