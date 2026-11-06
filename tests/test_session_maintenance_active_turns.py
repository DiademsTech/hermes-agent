"""Automatic retention must never hold the database while live turns need heartbeats.

Pinned for the Diadems patch ``session-auto-prune-idle-guard``: ``run_auto_prune_and_vacuum`` defers
(``deferred: active_turn``, no throttle stamp) while any turn lease is live or an admission is started,
checked inside each prune write transaction; an explicit ``prune_sessions`` keeps its contract.
"""

import time

import pytest

from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from session_retention import run_auto_prune_and_vacuum

OLD = time.time() - 100 * 86400


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = open_persistence(profile_scope(home=tmp_path))
    assert db.maintenance.import_sessions([{
        "id": "old", "source": "cli", "started_at": OLD, "ended_at": OLD + 2, "end_reason": "done",
        "model": "model-a", "messages": [{"role": "user", "content": "Expired synthetic transcript", "timestamp": OLD}],
    }]).ok
    db.sessions.create(NewSession(session_id="live", source="api_server"))
    try:
        yield db
    finally:
        close = getattr(db, "close", None)
        if callable(close):
            close()


def _auto_prune(store, tmp_path):
    return run_auto_prune_and_vacuum(store, None, store_home=tmp_path, media_root=str(tmp_path / "media"),
                                     vacuum=False)


def test_auto_prune_defers_while_a_turn_is_live_then_runs_when_idle(store, tmp_path):
    assert store.coordination.try_acquire_turn_lease(session_id="live", holder="writer")
    result = _auto_prune(store, tmp_path)
    assert result["skipped"] is True
    assert result["deferred"] == "active_turn"
    assert result["pruned"] == 0
    assert store.sessions.get("old") is not None
    assert store.state_meta.get("last_auto_prune") is None
    assert store.coordination.refresh_turn_lease(session_id="live", holder="writer")
    store.coordination.release_turn_lease(session_id="live", holder="writer")

    result = _auto_prune(store, tmp_path)
    assert result["pruned"] == 1
    assert store.sessions.get("old") is None
    assert store.sessions.get("live") is not None
    assert store.state_meta.get("last_auto_prune") is not None


def test_auto_prune_rechecks_activity_inside_the_write_transaction(store, tmp_path, monkeypatch):
    import persistence.sqlite.housekeeping.maintenance as sqlite_maintenance

    scanned = sqlite_maintenance._group_lineage_batches

    def admit_after_the_read_scan(*args, **kwargs):
        # A turn is admitted between the candidate scan and the delete transaction.
        assert store.coordination.try_acquire_turn_lease(session_id="live", holder="new-writer")
        return scanned(*args, **kwargs)

    monkeypatch.setattr(sqlite_maintenance, "_group_lineage_batches", admit_after_the_read_scan)
    result = _auto_prune(store, tmp_path)
    assert result["deferred"] == "active_turn"
    assert store.sessions.get("old") is not None
    assert store.state_meta.get("last_auto_prune") is None


def test_an_expired_lease_does_not_disable_retention(store, tmp_path):
    assert store.coordination.try_acquire_turn_lease(session_id="live", holder="dead-writer", ttl_seconds=0.1)
    time.sleep(0.3)
    result = _auto_prune(store, tmp_path)
    assert result["pruned"] == 1
    assert store.sessions.get("old") is None


def test_explicit_prune_keeps_its_existing_contract(store, tmp_path):
    assert store.coordination.try_acquire_turn_lease(session_id="live", holder="writer")
    assert store.maintenance.prune_sessions(older_than_days=90, media_root=str(tmp_path / "media")).count == 1
    assert store.coordination.refresh_turn_lease(session_id="live", holder="writer")


def test_claimed_admission_defers_prune_before_turn_lease_exists(store, tmp_path):
    epoch = store.runtime.begin_epoch(instance_id="maintenance-contract")
    row, _ = store.admissions.admit(epoch=epoch, principal_id="test", session_id="live",
                                    request_id="first", payload={"text": "Starting"})
    claimed = store.admissions.claim(epoch=epoch, session_id="live")
    assert claimed.admission_id == row.admission_id
    result = _auto_prune(store, tmp_path)
    assert result["deferred"] == "active_turn" and store.sessions.get("old") is not None
    assert store.state_meta.get("last_auto_prune") is None
    store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=claimed.generation,
                            outcome="completed")
    assert _auto_prune(store, tmp_path)["pruned"] == 1
