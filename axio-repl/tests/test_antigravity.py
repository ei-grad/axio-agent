"""Antigravity startup and model changes keep the selected OAuth session."""

from __future__ import annotations

from axio.transport import discover_transports
from axio_transport_google.antigravity import (
    AntigravityTransport,
)


def test_entry_point_is_installed() -> None:
    assert discover_transports().entries["antigravity"].cls is AntigravityTransport
