"""Exercise simultaneous native API reads/writes in an isolated DELETE-mode home.

Run with the candidate image's Python, no network and no agent volume or secrets.
The HTTP server binds only to loopback; every session/message is synthetic.
"""

import asyncio
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path

# Config schema of each approved release line (Hermes bumps it on a required field).
CONFIG_VERSIONS = {"0.23.0": 52, "0.23.1": 53, "0.23.2": 53, "1.0.0": 57}
BASE_VERSION = os.environ.get("EXPECTED_BASE_VERSION") or "0.23.0"
CONFIG_VERSION = CONFIG_VERSIONS[BASE_VERSION]
# From v1.0 sessions live behind the storage interface (``persistence_assembly``); ``hermes_state``
# is a stand-in that no longer reaches the connection.
STORAGE_INTERFACE = int(BASE_VERSION.split(".")[0]) >= 1
STAMP = Path(os.environ.get("DIADEMS_INSTALL_STAMP") or "/opt/hermes/install-stamp.json")


class _File:
    """Read-only checks and the fixture seed, on the state.db file itself."""

    def __init__(self, path: Path):
        self.path = path

    def pragma(self, name: str):
        with sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=30) as conn:
            return conn.execute(f"PRAGMA {name}").fetchone()[0]

    def seed(self, rows):
        conn = sqlite3.connect(self.path, timeout=30)
        try:
            prompt_hash = conn.execute("SELECT system_prompt_hash FROM sessions WHERE id='live'").fetchone()[0]
            conn.executemany(
                "INSERT INTO sessions(id, source, started_at, system_prompt_hash, title) VALUES (?, ?, ?, ?, ?)",
                [(sid, source, started, prompt_hash, title) for sid, source, started, title in rows])
            conn.commit()
        finally:
            conn.close()

    def messages(self, session_id: str) -> int:
        with sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=30) as conn:
            return conn.execute("SELECT COUNT(*) FROM messages WHERE session_id=?", (session_id,)).fetchone()[0]


class _Sessions:
    """A session and its messages written the way the release under test writes them."""

    def __init__(self, home: Path):
        if STORAGE_INTERFACE:
            from persistence_assembly import open_persistence, profile_scope
            self.store = open_persistence(profile_scope(home=home))
        else:
            from hermes_state import SessionDB
            self.store = SessionDB(home / "state.db")

    def create(self, session_id: str, prompt: str) -> None:
        if STORAGE_INTERFACE:
            from persistence.conversation.sessions import NewSession
            self.store.sessions.create(NewSession(session_id=session_id, source="api_server", system_prompt=prompt))
        else:
            self.store.create_session(session_id, "api_server", system_prompt=prompt)

    def append(self, session_id: str, role: str, text: str) -> None:
        if STORAGE_INTERFACE:
            from persistence.conversation.messages import NewMessage
            self.store.messages.append(session_id, NewMessage(role=role, content=text))
        else:
            self.store.append_message(session_id, role, text)

    def adapter(self):
        from gateway.config import PlatformConfig
        from gateway.platforms.api_server import APIServerAdapter
        adapter = APIServerAdapter(PlatformConfig(enabled=True))
        if not STORAGE_INTERFACE:
            adapter._session_db = self.store
        return adapter  # v1.0: the adapter opens the profile's store itself, as in a capsule

    def close(self) -> None:
        self.store.close()


async def verify(home: Path) -> None:
    import importlib
    stamp = json.loads(STAMP.read_text())
    assert stamp['commit'] == os.environ['EXPECTED_SOURCE_COMMIT'], stamp['commit']
    assert stamp['baseVersion'] == BASE_VERSION, stamp['baseVersion']
    for name in ('docx', 'openpyxl', 'pptx', 'firecrawl'):
        importlib.import_module(name)
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    assert DEFAULT_CONFIG['_config_version'] == CONFIG_VERSION
    from tools.skills_sync import sync_skills
    from tools import skill_usage
    sync_skills(quiet=True)
    assert skill_usage.set_locked('microsoft-office', True)
    assert skill_usage.is_locked('microsoft-office')

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from plugins.web.firecrawl.provider import _load_firecrawl_cls

    assert _load_firecrawl_cls()
    db, file = _Sessions(home), _File(home / "state.db")
    try:
        db.create("live", "synthetic prompt " * 5000)  # v1.0 creates state.db at its first write
        db.append("live", "user", "Synthetic conversation")
        assert file.pragma("journal_mode") == "delete"
        # Seed scale without thousands of fsyncs; all schema/indices are native.
        file.seed([(f"fixture-{i}", "api_server" if i % 10 == 0 else "webhook", i, f"Fixture {i}")
                   for i in range(8000)])
        adapter = db.adapter()
        app = web.Application()
        app.router.add_get("/health", adapter._handle_health)
        app.router.add_get("/v1/capabilities", adapter._handle_capabilities)
        app.router.add_get("/api/sessions", adapter._handle_list_sessions)
        app.router.add_get("/api/sessions/{session_id}/messages", adapter._handle_session_messages)
        app.router.add_get("/v1/skills", adapter._handle_skills)
        samples = []

        async with TestClient(TestServer(app)) as client:
            async with client.get('/health') as response:
                assert response.status == 200 and (await response.json())['status'] == 'ok'
            async with client.get('/v1/capabilities') as response:
                assert response.status == 200
                features = (await response.json())['features']
                for name in ('run_submission', 'run_queue', 'run_queue_controls', 'run_clarify',
                             'run_controls_generation_bound', 'run_inline_delegations',
                             'run_status_subagents', 'webhook_execution_model', 'webhook_result_session',
                             'session_messages_include_compacted', 'skills_api'):
                    assert features.get(name) is True, name

            async def reader(index: int) -> None:
                for source in ("", "&source=api_server"):
                    started = time.monotonic()
                    async with client.get("/api/sessions?limit=200" + source) as response:
                        assert response.status == 200, (index, response.status)
                        rows = (await response.json())["data"]
                        assert len(rows) == 200
                        assert any(row["id"] == "live" for row in rows)
                        assert all(row["has_system_prompt"] for row in rows)
                        assert all("system_prompt" not in row for row in rows)
                    samples.append(time.monotonic() - started)
                async with client.get("/api/sessions/live/messages") as response:
                    assert response.status == 200

            async def writer() -> None:
                for index in range(20):
                    await asyncio.to_thread(db.append, "live", "assistant", f"Synthetic output {index}")
                    await asyncio.sleep(0.005)

            started = time.monotonic()
            await asyncio.wait_for(asyncio.gather(*(reader(i) for i in range(10)), writer()), timeout=20)
            duration = time.monotonic() - started
            async with client.get("/v1/skills") as response:
                assert response.status == 200
                assert any(skill['name'] == 'microsoft-office' for skill in (await response.json())['data'])
        assert file.messages("live") == 21
        assert file.pragma("integrity_check") == "ok"
        assert file.pragma("journal_mode") == "delete"
    finally:
        db.close()
    print(json.dumps({"clients": 10, "index_reads": len(samples), "message_reads": 10,
                      "writes": 20, "sessions": 8001, "journal_mode": "delete",
                      "elapsed_seconds": round(duration, 3), "max_read_seconds": round(max(samples), 3),
                      "integrity": "ok", "skills": "ok", "firecrawl_import": "ok",
                      "office_imports": "ok", "office_inventory": "ok", "curator_lock": "ok",
                      "storage_interface": STORAGE_INTERFACE, "source_commit": stamp['commit']}))


with tempfile.TemporaryDirectory(prefix="diadems-session-concurrency-") as directory:
    home = Path(directory)
    os.environ["HERMES_HOME"] = str(home)
    (home / "config.yaml").write_text(f"_config_version: {CONFIG_VERSION}\ndatabase:\n  journal_mode: delete\nsecurity:\n  allow_lazy_installs: false\n", encoding="utf-8")
    asyncio.run(verify(home))
