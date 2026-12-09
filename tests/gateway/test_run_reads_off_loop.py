"""Run control reads leave the event loop (Diadems): Diadems runs state.db with the rollback journal
(``journal_mode: delete``), where the holder serves reads from the writer connection under its lock, so
a run poll that read the store on the loop froze every request and platform while a long write (a large
session delete) held it."""

import asyncio
import threading
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

import gateway.platforms.api_server_authority_runs as runs
from persistence import AuthorityRefusal


@dataclass
class _Row:
    admission_id: str
    status: str


class _Admissions:
    def __init__(self, log, rows, *, gate=None, error=None):
        self.log, self.rows, self.gate, self.error = log, rows, gate, error

    def match(self, **_query):
        if self.gate is not None:
            self.gate.wait(5)
        self.log.append(threading.get_ident())
        if self.error is not None:
            raise self.error
        return list(self.rows)


def _adapter(monkeypatch, admissions):
    authority = SimpleNamespace(name="authority")
    store = SimpleNamespace(admissions=admissions)
    monkeypatch.setattr(runs, "_authority", lambda adapter: authority)
    monkeypatch.setattr("gateway.platforms.api_server_store.authority_store", lambda owner: store)
    monkeypatch.setattr(runs, "admission_result", lambda store, admission_id: {"result": {"final_response": "ok"}})
    return SimpleNamespace(gateway_runner=SimpleNamespace(), _run_admission_aliases={})


def test_read_ahead_reads_in_a_worker_thread_and_serves_the_loop(monkeypatch):
    log = []
    adapter = _adapter(monkeypatch, _Admissions(log, [_Row("adm-1", "queued")]))

    async def scenario():
        loop_thread = threading.get_ident()
        with await runs.read_ahead(adapter, "run-1"):
            reads_before = len(log)
            _authority, row = runs.run_admission(adapter, "run-1")
            assert len(log) == reads_before  # served from the read-ahead, not the store
        assert log and all(ident != loop_thread for ident in log)
        return row

    assert asyncio.run(scenario())["admission_id"] == "adm-1"


def test_read_ahead_replays_a_store_error(monkeypatch):
    adapter = _adapter(monkeypatch, _Admissions([], [], error=AuthorityRefusal("storage_unavailable")))

    async def scenario():
        with await runs.read_ahead(adapter, "run-1"):
            with pytest.raises(AuthorityRefusal):
                runs.run_admission(adapter, "run-1")

    asyncio.run(scenario())


def test_outside_the_block_run_admission_reads_the_store_again(monkeypatch):
    log = []
    adapter = _adapter(monkeypatch, _Admissions(log, [_Row("adm-1", "queued")]))

    async def scenario():
        with await runs.read_ahead(adapter, "run-1"):
            pass
        before = len(log)
        runs.run_admission(adapter, "run-1")
        assert len(log) == before + 1

    asyncio.run(scenario())


def test_the_loop_keeps_running_while_the_store_is_slow(monkeypatch):
    release = threading.Event()
    adapter = _adapter(monkeypatch, _Admissions([], [], gate=release))

    async def scenario():
        reader = asyncio.create_task(runs.read_ahead(adapter, "run-1"))
        ticks = 0
        for _ in range(5):
            await asyncio.sleep(0.01)
            ticks += 1
        release.set()
        await reader
        return ticks

    assert asyncio.run(scenario()) == 5
