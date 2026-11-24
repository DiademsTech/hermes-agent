"""Diadems message-scan-slices: whole-table ``messages`` passes read in id slices.

Diadems runs ``state.db`` with the rollback journal (``journal_mode: delete``). There a reader holds
the file's SHARED lock for its whole statement, and the holder serves every read from the writer
connection under its lock, so one pass over a large ``messages`` table stalled every gateway write
behind it (69 s on a 13 GB store under virtiofs). Each slice is read by its own short statement under
its own ``_read_ctx``, and nothing is yielded while a read context is held.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Optional, TypeVar

MESSAGE_SCAN_SLICE = 1000

T = TypeVar("T")


def max_message_id(holder: Any) -> int:
    with holder._read_ctx() as conn:
        return conn.execute("SELECT coalesce(max(id), 0) FROM messages").fetchone()[0]


def sliced_reads(holder: Any, read_slice: Callable[[Any, int, int], T], *, after_id: int = 0,
                 upto: Optional[int] = None, size: int = MESSAGE_SCAN_SLICE) -> Iterator[T]:
    """``read_slice(conn, low, high)`` for each ``(low, high]`` id range covering ``(after_id, upto]``,
    then, without ``upto``, every row inserted while the caller read (``messages.id`` is AUTOINCREMENT,
    so ids only grow and a slice already read never gains a row)."""
    low = after_id
    while True:
        top = max_message_id(holder)
        if upto is not None:
            top = min(top, upto)
        if top <= low:
            return
        while low < top:
            high = min(low + size, top)
            with holder._read_ctx() as conn:
                result = read_slice(conn, low, high)
            yield result
            low = high
        if upto is not None:
            return
