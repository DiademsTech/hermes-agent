"""POST /v1/runs ``cwd``: a run works in a validated sub-folder of its profile's terminal.cwd.

The folder becomes the run's logical session cwd (context files, system prompt, agent cwd) and
its terminal start folder, for THIS run only; anything outside ``terminal.cwd`` is refused.
"""

import os
import threading

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from unittest.mock import MagicMock, patch

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter, _STATIC_FEATURE_FLAGS
from tests.waiting import async_wait_until


def _adapter() -> APIServerAdapter:
    return APIServerAdapter(PlatformConfig(enabled=True, extra={}))


def _app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app["api_server_adapter"] = adapter
    app.router.add_post("/v1/runs", adapter._handle_runs)
    app.router.add_get("/v1/runs/{run_id}", adapter._handle_get_run)
    return app


def _observing_agent(seen: list, gate: threading.Event | None = None, arrived: threading.Event | None = None):
    """A mock agent whose run records the cwd views a real turn would read, from its own thread."""
    from agent.runtime_cwd import resolve_agent_cwd, resolve_context_cwd
    from terminal_backends.terminal_scope import terminal_env

    agent = MagicMock()
    agent.session_prompt_tokens = agent.session_completion_tokens = agent.session_total_tokens = 0

    def _run(**_kwargs):
        if arrived is not None:
            arrived.set()
        if gate is not None:
            gate.wait(timeout=10)
        context = resolve_context_cwd()
        seen.append({
            "agent": str(resolve_agent_cwd()),
            "context": str(context) if context is not None else None,
            "terminal": terminal_env("TERMINAL_CWD"),
        })
        return {"final_response": "done"}

    agent.run_conversation.side_effect = _run
    return agent


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    (root / "projects" / "appel-offres").mkdir(parents=True)
    (root / "projects" / "compta").mkdir(parents=True)
    monkeypatch.setenv("TERMINAL_CWD", str(root))
    return root


def test_capability_is_advertised():
    assert _STATIC_FEATURE_FLAGS["run_session_cwd"] is True


@pytest.mark.asyncio
async def test_run_works_in_the_requested_project_folder(workspace):
    adapter, seen = _adapter(), []
    project = os.path.realpath(workspace / "projects" / "appel-offres")
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent", return_value=_observing_agent(seen)):
            resp = await cli.post("/v1/runs", json={"input": "hello", "cwd": project})
            assert resp.status == 202
            await async_wait_until(lambda: seen, what="run executed")
    assert seen[0] == {"agent": project, "context": project, "terminal": project}


@pytest.mark.asyncio
async def test_run_without_cwd_keeps_the_profile_folder(workspace):
    adapter, seen = _adapter(), []
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent", return_value=_observing_agent(seen)):
            resp = await cli.post("/v1/runs", json={"input": "hello"})
            assert resp.status == 202
            await async_wait_until(lambda: seen, what="run executed")
    assert seen[0]["terminal"] == str(workspace)
    assert os.path.realpath(seen[0]["agent"]) == os.path.realpath(workspace)


@pytest.mark.asyncio
async def test_a_later_turn_without_cwd_keeps_the_session_folder(workspace, tmp_path):
    """A wake, a voice turn or a queued message names no folder: the session's stored one applies."""
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    adapter, seen = _adapter(), []
    store = open_persistence(profile_scope(home=tmp_path / "store"))
    adapter._session_db = store
    store.sessions.create(NewSession(session_id="dia-project", source="api_server"))
    project = os.path.realpath(workspace / "projects" / "compta")
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent", side_effect=lambda *a, **k: _observing_agent(seen)):
            first = await cli.post("/v1/runs", json={"input": "hi", "cwd": project, "session_id": "dia-project"})
            assert first.status == 202
            await async_wait_until(lambda: len(seen) == 1, what="first run")
            await async_wait_until(
                lambda: getattr(store.sessions.get("dia-project"), "cwd", None) == project,
                what="folder stored on the session")
            second = await cli.post("/v1/runs", json={"input": "wake", "session_id": "dia-project"})
            assert second.status == 202
            await async_wait_until(lambda: len(seen) == 2, what="second run")
    store.close()
    assert seen[1]["terminal"] == project


@pytest.mark.asyncio
async def test_concurrent_runs_keep_their_own_folders(workspace):
    adapter, seen = _adapter(), []
    gate, first, second = threading.Event(), threading.Event(), threading.Event()
    folders = [os.path.realpath(workspace / "projects" / name) for name in ("appel-offres", "compta")]
    agents = iter([_observing_agent(seen, gate, first), _observing_agent(seen, gate, second)])
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent", side_effect=lambda *a, **k: next(agents)):
            for index, folder in enumerate(folders):
                resp = await cli.post(
                    "/v1/runs", json={"input": "hi", "cwd": folder, "session_id": f"dia-{index}"})
                assert resp.status == 202
            await async_wait_until(lambda: first.is_set() and second.is_set(), what="both runs started")
            gate.set()
            await async_wait_until(lambda: len(seen) == 2, what="both runs finished")
    assert sorted(entry["terminal"] for entry in seen) == sorted(folders)
    assert all(entry["agent"] == entry["terminal"] == entry["context"] for entry in seen)


@pytest.mark.asyncio
@pytest.mark.parametrize("make_cwd", [
    lambda root: str(root.parent),                       # outside terminal.cwd
    lambda root: str(root / "projects" / "absent"),      # does not exist
    lambda root: "projects/appel-offres",                # relative
    lambda root: 42,                                     # not a string
])
async def test_invalid_cwd_is_refused_before_any_run(workspace, make_cwd):
    adapter = _adapter()
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent") as create:
            resp = await cli.post("/v1/runs", json={"input": "hello", "cwd": make_cwd(workspace)})
            body = await resp.json()
    assert resp.status == 400
    assert body["error"]["code"] == "invalid_cwd"
    create.assert_not_called()


@pytest.mark.asyncio
async def test_symlink_out_of_the_workspace_is_refused(workspace, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    link = workspace / "projects" / "escape"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable here")
    adapter = _adapter()
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await cli.post("/v1/runs", json={"input": "hello", "cwd": str(link)})
        body = await resp.json()
    assert resp.status == 400
    assert body["error"]["code"] == "invalid_cwd"


@pytest.mark.asyncio
async def test_cwd_without_a_configured_working_directory_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    adapter = _adapter()
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await cli.post("/v1/runs", json={"input": "hello", "cwd": str(tmp_path)})
        body = await resp.json()
    assert resp.status == 409
    assert body["error"]["code"] == "cwd_unavailable"


def test_bound_profile_scope_pins_the_run_folder_as_its_own_policy(tmp_path):
    """v1.0.0 refuses a terminal policy without an owner inside a bound profile scope."""
    from agent.runtime_scope import bind_profile_scope
    from gateway.platforms.api_server_runs import _bind_run_terminal_cwd
    from terminal_backends.terminal_scope import terminal_env

    home = tmp_path / "profile"
    project = tmp_path / "work" / "project"
    project.mkdir(parents=True)
    home.mkdir()
    with bind_profile_scope(home, hydrate_secrets=False):
        pinned = _bind_run_terminal_cwd(str(project))
        assert pinned is not None
        token, reset = pinned
        try:
            assert terminal_env("TERMINAL_CWD") == str(project)
        finally:
            reset(token)


# --- The session authority path: a run admitted to the canonical FIFO executes elsewhere ----------


def test_the_admission_keeps_the_folder_in_its_settings():
    from gateway.session_api_turn import _SETTING_KEYS

    # Settings are the only admission field the executing turn reads back (and the session keeps
    # them for its later payload-less turns): the folder must be one of them.
    assert "cwd" in _SETTING_KEYS


def test_an_executing_admission_binds_its_folder_as_session_vars():
    from gateway.session_api_turn import api_execution, api_session_vars

    token = api_execution.set({"settings": {"cwd": "/w/projects/x", "session_history_delivery": "1"}})
    try:
        assert api_session_vars() == {"session_history_delivery": "1", "cwd": "/w/projects/x"}
    finally:
        api_execution.reset(token)
    token = api_execution.set({"settings": {"session_history_delivery": ""}})
    try:
        assert api_session_vars()["cwd"] == ""
    finally:
        api_execution.reset(token)
    assert api_session_vars() == {}


def test_the_terminal_starts_in_the_folder_and_keeps_a_cd_inside_it():
    from gateway.session_api_turn import seed_api_terminal_cwd
    from tools.terminal_tool import clear_session_cwd, get_session_cwd, record_session_cwd

    key = "agent:main:api_server:dia-seed"
    try:
        seed_api_terminal_cwd(key, "/w/projects/x")
        assert get_session_cwd(key) == "/w/projects/x"
        record_session_cwd(key, "/w/projects/x/src")       # the agent cd'ed inside the project
        seed_api_terminal_cwd(key, "/w/projects/x")
        assert get_session_cwd(key) == "/w/projects/x/src"
        record_session_cwd(key, "/w")                       # left the project: the next turn starts back in it
        seed_api_terminal_cwd(key, "/w/projects/x")
        assert get_session_cwd(key) == "/w/projects/x"
        seed_api_terminal_cwd(key, "")                      # no folder: untouched
        assert get_session_cwd(key) == "/w/projects/x"
    finally:
        clear_session_cwd(key)


def test_a_turn_admitted_to_the_authority_carries_its_folder():
    import asyncio
    from contextlib import nullcontext
    from types import SimpleNamespace

    from gateway.platforms import api_server_runs

    captured = {}

    async def admit(adapter, **kwargs):
        captured.update(kwargs)
        return ("authority", SimpleNamespace(session_id="dia-x"), {"status": "queued"})

    launch = SimpleNamespace(
        request_profile="", user_message="hi", conversation_history=[], turn_author=None,
        session_history_delivery=False, walked_from=None, agent_kwargs={"requested_model": "m"},
        cwd="/w/projects/x", admission=None)
    adapter = SimpleNamespace(_profile_scope=lambda _profile: nullcontext(), _run_owners={"r1": None})
    with patch("gateway.session_api_turn.admit_api_turn_async", admit):
        refused = asyncio.run(api_server_runs._admit_run_to_authority(
            adapter, launch, "r1", True, False, "scope", None, None))
    assert refused is None
    assert captured["cwd"] == "/w/projects/x" and captured["requested_model"] == "m"
    assert launch.admission[1].session_id == "dia-x"
