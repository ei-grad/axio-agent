"""Plugin-opened and account transports behind the REPL's single mutable transport handle."""

from __future__ import annotations

import copy
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from axio.effort import (
    EFFORT_LEVELS,
    EffortControl,
    EffortLevel,
    EffortMechanism,
    EffortState,
    PromptEffortAdapter,
    parse_effort,
)
from axio.transport import TransportEntry

LOGIN_HINT = (
    "Sign-in needs the terminal, which the REPL is using. Sign in from another shell with the "
    "transport's login command (axio-chatgpt login, axio-antigravity login), then run /account ID."
)


class ManagedTransport:
    """Keep one object for the session while the plugin-opened transport underneath changes.

    The REPL changes models by assigning ``transport.model`` and keeps the same
    transport object in its commands, effort control and agent. Plugin-opened
    transports may pin a model per instance, and account transports switch
    accounts by opening a new transport, so assignments here go through the
    plugin's model selection and account switches replace ``inner``. Other
    attributes pass through.
    """

    def __init__(self, entry: TransportEntry, inner: Any) -> None:
        object.__setattr__(self, "entry", entry)
        object.__setattr__(self, "inner", inner)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in {"entry", "inner"}:
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "model":
            object.__setattr__(self, "inner", self.entry.select_model(self.inner, value))
        else:
            setattr(self.inner, name, value)

    def __copy__(self) -> ManagedTransport:
        # A child agent resets usage and per-turn state on its copy; the account session stays shared.
        return ManagedTransport(self.entry, copy.copy(self.inner))

    def switch(self, inner: Any) -> None:
        object.__setattr__(self, "inner", inner)

    def configure_effort(self, requested: str | None) -> EffortState:
        inner = self.inner
        if isinstance(inner, EffortControl):
            return inner.configure_effort(requested)
        level = parse_effort(requested)
        levels_for = getattr(inner, "supported_thinking_levels", None)
        levels = tuple(levels_for(inner.model)) if callable(levels_for) else ()
        if not levels or not hasattr(inner, "reasoning_effort"):
            return PromptEffortAdapter().configure_effort(level)
        allowed: tuple[EffortLevel, ...] = tuple(value for value in EFFORT_LEVELS if value in levels)
        if level is None:
            inner.reasoning_effort = None
            return EffortState(None, EffortMechanism.native_effort, allowed=allowed)
        if level not in levels:
            raise ValueError(
                f"Effort {level!r} is not supported by {inner.model.id}. Valid values: {', '.join(levels)}"
            )
        inner.reasoning_effort = level
        return EffortState(level, EffortMechanism.native_effort, provider_value=level, allowed=allowed)


class AccountCommands:
    """/account, /login and /logout for one account transport."""

    def __init__(
        self,
        transport: ManagedTransport,
        credentials: Path | None,
        open_account: Callable[[str], Awaitable[Any]],
        on_switch: Callable[[], Awaitable[None]],
        on_logout: Callable[[], Awaitable[None]],
        output: Callable[[str], None],
    ) -> None:
        self.transport = transport
        self.credentials = credentials
        self.open_account = open_account
        self.on_switch = on_switch
        self.on_logout = on_logout
        self.output = output

    @staticmethod
    def handles(lowered: str) -> bool:
        return lowered in {"/account", "/login", "/logout"} or lowered.startswith("/account ")

    @property
    def account_id(self) -> str:
        auth = self.transport.entry.auth
        assert auth is not None
        return str(auth.account_id(self.transport.inner))

    async def run(self, user_input: str) -> str | None:
        """Run one command; return the new account id after a switch or a logout."""
        entry = self.transport.entry
        auth = entry.auth
        assert auth is not None
        command, _, argument = user_input.strip().partition(" ")
        command = command.lower()
        argument = argument.strip()
        try:
            if command == "/login":
                self.output(LOGIN_HINT)
                return None
            if command == "/logout":
                await auth.logout(self.transport.inner)
                await self.on_logout()
                self.output("Local credentials cleared; history cleared. Sign in again, then run /account ID.")
                return ""
            if not argument:
                self.output(await auth.describe_accounts(self.credentials, self.transport.inner))
                return None
            opened = await self.open_account(argument)
            await auth.select_account(self.credentials, argument)
        # Plugin auth and catalog errors are arbitrary; the plugin formats its own recovery text.
        except Exception as error:
            self.output(entry.format_error(error))
            return None
        self.transport.switch(opened)
        await self.on_switch()
        self.output(f"{entry.display_name} account ready. Model: {self.transport.model.id}. History cleared.")
        return argument
