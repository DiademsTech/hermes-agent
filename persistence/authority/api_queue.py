"""Diadems api-queue-controls: queue order and revisions of API admissions in the canonical FIFO.

There is no second scheduler. An admission's ``seq`` and original ``payload_digest`` remain its immutable
acceptance identity, so replaying the original submission still returns the same admission. An explicit
edit or reorder of a still-queued API admission changes only its executable payload: ``text``, and the
``api_queue_v1`` metadata (``order`` overrides ``seq`` as its FIFO position, ``revision`` counts changes).
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from persistence.core.canonical import canonical_json


def order_key(row: Mapping[str, Any]) -> int:
    """The FIFO position of an admission row dict: its ``api_queue_v1.order`` override, else its ``seq``."""
    if row.get('queue_order') is not None:
        return row['queue_order']
    payload = row.get('payload') or {}
    return (payload.get('api_queue_v1') or {}).get('order', row['seq'])


def revision(row: Mapping[str, Any]) -> str:
    """The compare-and-set token of a row's current executable payload."""
    return hashlib.sha256(canonical_json(row['payload']).encode()).hexdigest()


def owns(row: Mapping[str, Any], scope: Any) -> bool:
    """True when ``scope`` is the run owner scope that submitted this API admission."""
    data = (row.get('payload') or {}).get('api_turn_v1') or {}
    stored = data.get('run_owner_scope')
    return (row.get('principal_id') == 'api' and isinstance(stored, str)
            and isinstance(scope, str) and hmac.compare_digest(stored, scope))


@dataclass(frozen=True, slots=True)
class ApiQueueCheck:
    """A queued API admission as its owner last read it: checked again inside the write that acts on it,
    so an edit committed in between refuses with ``queue_conflict`` instead of acting on the old text."""

    admission_id: str
    scope: str
    expected_revision: str
