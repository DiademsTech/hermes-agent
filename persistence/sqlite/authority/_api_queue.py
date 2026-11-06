"""Diadems api-queue-controls: the SQLite transactions behind ``persistence.authority.api_queue``."""

from __future__ import annotations

import hmac
from typing import Any

from persistence.authority.api_queue import ApiQueueCheck, order_key, owns, revision
from persistence.core.errors import AuthorityRefusal

from ._runtime import _admission, _epoch, _row, _sqlite_payload_json

# The FIFO position in SQL: ``order_key`` of a stored row.
ORDER_SQL = "COALESCE(json_extract(payload_json, '$.api_queue_v1.order'), seq)"

_MAX_TEXT = 250_000


def check_row(conn, check: ApiQueueCheck, *, queued: bool = True) -> dict[str, Any]:
    """The admission ``check`` names, as its owner read it, inside the caller's transaction."""
    row = _row(_admission(conn, check.admission_id))
    if not owns(row, check.scope):
        raise AuthorityRefusal('not_found')
    if queued and row['status'] != 'queued':
        raise AuthorityRefusal('admission_started')
    expected = check.expected_revision
    if not isinstance(expected, str) or not hmac.compare_digest(revision(row), expected):
        raise AuthorityRefusal('queue_conflict')
    return row


def check_input(holder, *, check: ApiQueueCheck, queued: bool = True) -> dict[str, Any]:
    return holder._execute_write(lambda conn: check_row(conn, check, queued=queued))


def edit_input(holder, *, epoch: int, check: ApiQueueCheck, text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip() or len(text) > _MAX_TEXT:
        raise AuthorityRefusal('invalid_params')

    def write(conn):
        _epoch(conn, epoch)
        row = check_row(conn, check)
        payload = row['payload']
        if not isinstance(payload.get('text'), str):
            raise AuthorityRefusal('unsupported_control')
        # Media, authenticated authors, route and original acceptance identity stay intact.
        payload['text'] = text
        meta = payload.setdefault('api_queue_v1', {})
        meta['revision'] = meta.get('revision', 0) + 1
        conn.execute('UPDATE session_admissions SET payload_json=? WHERE admission_id=?',
                     (_sqlite_payload_json(payload), check.admission_id))
        return _row(_admission(conn, check.admission_id))
    return holder._execute_write(write)


def reorder_inputs(holder, *, epoch: int, session_id: str, scope: str, expected_order: list, order: list) -> None:
    if (not isinstance(order, list) or not isinstance(expected_order, list)
            or not all(isinstance(item, str) for item in order + expected_order)
            or len(order) != len(set(order)) or len(expected_order) != len(set(expected_order))
            or set(order) != set(expected_order)):
        raise AuthorityRefusal('invalid_params')

    def write(conn):
        _epoch(conn, epoch)
        rows = [_row(row) for row in conn.execute(
            "SELECT * FROM session_admissions WHERE target_session_id=? AND status='queued' ORDER BY " + ORDER_SQL,
            (session_id,))]
        if any(not owns(row, scope) for row in rows):
            raise AuthorityRefusal('unsupported_control')
        if [row['request_id'] for row in rows] != expected_order:
            raise AuthorityRefusal('queue_conflict')
        positions = sorted(order_key(row) for row in rows)
        by_id = {row['request_id']: row for row in rows}
        for run_id, position in zip(order, positions):
            row = by_id[run_id]
            meta = row['payload'].setdefault('api_queue_v1', {})
            meta.update(order=position, revision=meta.get('revision', 0) + 1)
            conn.execute('UPDATE session_admissions SET payload_json=? WHERE admission_id=?',
                         (_sqlite_payload_json(row['payload']), row['admission_id']))
    holder._execute_write(write)
