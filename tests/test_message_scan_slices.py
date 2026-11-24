"""Whole-table message passes read in id slices (Diadems ``message-scan-slices``).

In rollback-journal mode (``journal_mode: delete``, how Diadems runs ``state.db``) one reader statement
holds the file's SHARED lock for its whole duration, and the holder serves reads from the writer
connection under its lock, so a single pass over a large ``messages`` table blocked every gateway
write behind it (69 s on a 13 GB store under virtiofs).
"""

import sqlite3
from contextlib import contextmanager

import pytest

from persistence.sqlite.conversation._store.message_slices import sliced_reads


class _Holder:
    """The holder call ``sliced_reads`` makes, over one plain connection; counts open read contexts."""

    def __init__(self, conn):
        self.conn, self.open_reads = conn, 0

    @contextmanager
    def _read_ctx(self):
        self.open_reads += 1
        try:
            yield self.conn
        finally:
            self.open_reads -= 1


def _table(rows, path=":memory:"):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, content TEXT)")
    conn.executemany("INSERT INTO messages(content) VALUES (?)", [("m",)] * rows)
    conn.commit()
    return conn


def _bounds(conn, low, high):
    return low, high


def test_slices_cover_every_row_once():
    assert list(sliced_reads(_Holder(_table(2500)), _bounds, size=1000)) == [(0, 1000), (1000, 2000), (2000, 2500)]


def test_slices_reach_rows_inserted_during_the_pass():
    holder = _Holder(_table(1500))
    seen = []
    for low, high in sliced_reads(holder, _bounds, size=1000):
        assert holder.open_reads == 0  # nothing is yielded under a read context
        seen.append((low, high))
        if len(seen) == 1:
            holder.conn.executemany("INSERT INTO messages(content) VALUES (?)", [("late",)] * 700)
    assert seen[-1][1] == 2200
    assert sum(high - low for low, high in seen) == 2200


def test_slices_stop_at_upto():
    assert list(sliced_reads(_Holder(_table(3000)), _bounds, after_id=500, upto=1700, size=1000)) == [
        (500, 1500), (1500, 1700)]


def test_empty_table_has_no_slice():
    assert list(sliced_reads(_Holder(_table(0)), _bounds)) == []


def test_a_writer_commits_between_slices(tmp_path):
    path = tmp_path / "rollback.db"
    setup = _table(30, str(path))
    setup.execute("PRAGMA journal_mode=DELETE")
    setup.close()
    holder = _Holder(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=0))
    writer = sqlite3.connect(path, timeout=0)

    def read(conn, low, high):
        return conn.execute("SELECT content FROM messages WHERE id>? AND id<=?", (low, high)).fetchall()

    for index, _rows in enumerate(sliced_reads(holder, read, size=10)):
        writer.execute("INSERT INTO messages(content) VALUES ('w')")
        writer.commit()  # would raise "database is locked" if the reader still held SHARED
        if index >= 5:
            break


@pytest.fixture
def store(tmp_path, monkeypatch):
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = open_persistence(profile_scope(home=tmp_path))
    db.sessions.create(NewSession(session_id="s1", source="cli"))
    try:
        yield db
    finally:
        db.close()


def _append(store, role, content):
    from persistence.conversation.messages import NewMessage

    store.messages.append("s1", NewMessage(role=role, content=content))


def _small_slices(monkeypatch):
    import persistence.sqlite.conversation._store.message_slices as slices

    real = slices.sliced_reads
    monkeypatch.setattr(slices, "sliced_reads", lambda *a, **kw: real(*a, **{**kw, "size": 7}))


def test_spillover_rows_match_a_single_pass(store, monkeypatch):
    names = [f"call_{i:04d}.txt" for i in range(30)]
    for i, name in enumerate(names):
        _append(store, "tool", f"saved to cache/spillover/{name}")
        _append(store, "assistant", f"plain reply {i}")
    _small_slices(monkeypatch)
    contents = [content for content, _api in store.messages.spillover_reference_rows()]
    assert sorted(c.rsplit("/", 1)[1] for c in contents) == names


def test_history_mentions_match_a_single_pass(store, monkeypatch):
    digest = "a" * 64
    references = [{"path": f"/media/{digest}/doc-{i}.pdf", "sha256": digest} for i in range(20)]
    for i in range(20):
        _append(store, "user", f"filler {i}")
        if i % 2 == 0:
            _append(store, "user", f"see {digest}/doc-{i}.pdf")
    _small_slices(monkeypatch)
    last_id, seen = store.admissions.history_mentions(references)
    assert last_id >= 30
    assert seen == {f"/media/{digest}/doc-{i}.pdf" for i in range(0, 20, 2)}
