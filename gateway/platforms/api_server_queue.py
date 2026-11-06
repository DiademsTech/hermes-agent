"""HTTP queue controls over the gateway's canonical admissions."""
import asyncio
import sqlite3
from dataclasses import asdict
from functools import partial
from types import SimpleNamespace

from aiohttp import web

from gateway.platforms.api_server_authority_runs import (
    _authority, run_admission, run_projection, store_error_response,
)
from gateway.platforms.api_server_store import authority_store
from gateway.session_contract import SessionActor, SessionRef
from gateway.session_runtime_workers import tracked_write
from persistence import STORE_FAILURES, AuthorityRefusal
from persistence.authority.api_queue import ApiQueueCheck, owns, revision


def _owner(adapter):
    authority = _authority(adapter)
    if authority is None or getattr(authority, 'retiring', False):
        raise AuthorityRefusal('runtime_draining')
    return authority


def _project(adapter, row):
    projection = run_projection(adapter, row['request_id'])
    if projection is None:
        raise AuthorityRefusal('not_found')
    if row['status'] == 'queued':
        projection.update(queued_input=row['payload']['text'], queue_revision=revision(row))
    return projection


async def handle(adapter, request, *, action, _api_server):
    # Queue bodies contain user text. Room grants never authorize this surface.
    error = adapter._check_auth(request)
    if error is not None:
        return error
    try:
        if adapter._room_grant_token(request):
            raise AuthorityRefusal('permission_denied')
        authority = _owner(adapter)
        scope = adapter._run_idempotency_scope(request)
        if action == 'list':
            session_id = request.query.get('session_id')
            if not session_id:
                raise AuthorityRefusal('invalid_params')
            requested_session = session_id
            session_id = await asyncio.to_thread(authority.logical_owner, session_id)
            key = request.query.get('idempotency_key')

            def read():
                if key:
                    run_id = adapter._run_idempotency_store.run_for_key(scope, key)
                    found = run_admission(adapter, run_id) if run_id else None
                    rows = [found[1]] if found else []
                    if not rows and run_id:
                        saved = adapter._durable_run_status(request, run_id)
                        return [saved] if saved and saved.get('session_id') == session_id else []
                else:
                    rows = [asdict(r) for r in authority_store(authority).admissions.list(session_id=session_id)]
                return [{**_project(adapter, row), 'session_id': requested_session} for row in rows
                        if owns(row, scope) and row['target_session_id'] == session_id]
            return web.json_response({'runs': await asyncio.to_thread(read)})

        if action == 'cancel':
            found = await asyncio.to_thread(run_admission, adapter, request.match_info['run_id'])
            if found is None or not owns(found[1], scope):
                raise AuthorityRefusal('not_found')
            authority, row = found
            ref = SessionRef(authority.profile_id, row['target_session_id'])
            actor = SessionActor('api', authority.profile_id,
                frozenset({'session:read', 'session:submit', 'session:control'}), 'api-cancel:' + row['request_id'])
            await authority.cancel_queued(actor, ref, row['admission_id'])
            return web.json_response({'accepted': True, 'run_id': row['request_id'], 'status': 'cancelled'})

        body, error = await adapter._read_json_body(request)
        if error is not None:
            return error
        if not isinstance(body, dict):
            raise AuthorityRefusal('invalid_params')
        if action == 'reorder':
            if set(body) != {'session_id', 'expected_order', 'order'} or not isinstance(body['session_id'], str):
                raise AuthorityRefusal('invalid_params')
            body['session_id'] = await asyncio.to_thread(authority.logical_owner, body['session_id'])
            await tracked_write(authority, partial(authority_store(authority).admissions.api_queue_reorder,
                epoch=authority.epoch, scope=scope, **body))
            ref = SessionRef(authority.profile_id, body['session_id'])
            authority._publish_pending(ref)
            authority._schedule(ref)
            return web.json_response({'accepted': True})

        run_id = request.match_info['run_id']
        found = await asyncio.to_thread(run_admission, adapter, run_id)
        if found is None or not owns(found[1], scope):
            raise AuthorityRefusal('not_found')
        authority, row = found
        ref = SessionRef(authority.profile_id, row['target_session_id'])
        check = ApiQueueCheck(row['admission_id'], scope, body.get('expected_revision'))
        admissions = authority_store(authority).admissions
        if action == 'edit':
            if set(body) != {'expected_revision', 'input'}:
                raise AuthorityRefusal('invalid_params')
            changed = await tracked_write(authority, partial(admissions.api_queue_edit, epoch=authority.epoch,
                check=check, text=body['input']))
            authority._publish_pending(ref)
            return web.json_response({'accepted': True, 'queue_revision': revision(asdict(changed))})
        if action == 'steer':
            if set(body) != {'expected_revision'}:
                raise AuthorityRefusal('invalid_params')
            # Check again inside the transfer transaction: an edit between this read and the
            # commit must not deliver the old text. Shared native transfer fences settle observers.
            await asyncio.to_thread(admissions.api_queue_check, check, queued=False)
            from gateway.session_queued_controls import steer_queued
            actor = SessionActor('api', authority.profile_id,
                frozenset({'session:read', 'session:submit', 'session:control'}), 'api-queue:' + run_id)
            receipt = await steer_queued(SimpleNamespace(authority=authority, actor=actor), ref,
                {'admission_id': row['admission_id']}, queue_check=check)
            return web.json_response({'accepted': True, 'receipt': receipt})
        raise AuthorityRefusal('invalid_params')
    except (AuthorityRefusal, OSError, sqlite3.Error, *STORE_FAILURES) as exc:
        return store_error_response(_api_server._openai_error, exc)
