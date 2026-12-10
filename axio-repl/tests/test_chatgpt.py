"""The REPL owns one account session across prompts and model changes."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from axio_transport_openai import app_auth
from axio_transport_openai.accounts import list_accounts
from axio_transport_openai.credential_stores import FileCredentialStore
from axio_transport_openai.credentials import CredentialError, save_account
from axio_transport_openai.oauth import ChatGPTAccount, OAuthDenied


@pytest.mark.asyncio
async def test_declined_login_does_not_authorize_or_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = FileCredentialStore(tmp_path / "credentials")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    with (
        patch.object(app_auth, "_confirm_chatgpt_login", AsyncMock(return_value=False)),
        patch.object(app_auth, "sign_in", AsyncMock()) as login,
    ):
        with pytest.raises(CredentialError, match="cancelled"):
            await app_auth._offer_chatgpt_login(store, None)
    login.assert_not_awaited()
    assert not store.path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer,expected",
    [(b"yes\n", True), (b" Y \n", True), (b"n\n", False), (b"\n", False), (b"maybe\n", False), (b"", False)],
)
async def test_confirmation_input_and_eof(monkeypatch: pytest.MonkeyPatch, answer: bytes, expected: bool) -> None:
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd) as stream:
        monkeypatch.setattr(sys, "stdin", stream)
        os.write(write_fd, answer)
        os.close(write_fd)
        assert await app_auth._confirm_chatgpt_login() is expected


@pytest.mark.asyncio
async def test_confirmation_cancellation_removes_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    read_fd, write_fd = os.pipe()
    try:
        with os.fdopen(read_fd) as stream:
            monkeypatch.setattr(sys, "stdin", stream)
            loop = asyncio.get_running_loop()
            with patch.object(loop, "remove_reader", wraps=loop.remove_reader) as remove:
                task = asyncio.create_task(app_auth._confirm_chatgpt_login())
                await asyncio.sleep(0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                remove.assert_called_once_with(read_fd)
    finally:
        os.close(write_fd)


@pytest.mark.asyncio
async def test_noninteractive_empty_store_never_reads_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with (
        patch.object(app_auth, "_confirm_chatgpt_login", AsyncMock()) as prompt,
        patch.object(app_auth, "sign_in", AsyncMock()) as login,
    ):
        with pytest.raises(CredentialError, match="terminal"):
            await app_auth._offer_chatgpt_login(FileCredentialStore(tmp_path / "credentials"), None)
    prompt.assert_not_called()
    login.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [OAuthDenied("Declined."), asyncio.CancelledError()])
async def test_failed_login_keeps_empty_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    store = FileCredentialStore(tmp_path / "credentials")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    with (
        patch.object(app_auth, "_confirm_chatgpt_login", AsyncMock(return_value=True)),
        patch.object(app_auth, "sign_in", AsyncMock(side_effect=error)),
    ):
        with pytest.raises(type(error)):
            await app_auth._offer_chatgpt_login(store, None)
    assert await store.selected_account() is None and not await list_accounts(store)


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 2])
async def test_existing_registrations_never_trigger_first_run_login(tmp_path: Path, count: int) -> None:
    store = FileCredentialStore(tmp_path / "credentials")
    for index in range(count):
        await save_account(store, ChatGPTAccount(f"client-{index}", "host", "https://auth.openai.com", "subject"))
    with (
        patch.object(app_auth, "_confirm_chatgpt_login", AsyncMock()) as prompt,
        patch.object(app_auth, "sign_in", AsyncMock()) as login,
    ):
        await app_auth._offer_chatgpt_login(store, None)
    prompt.assert_not_called()
    login.assert_not_awaited()
    assert await store.selected_account() is None
