"""The history of a conversation as it stood just before one of its user turns.

``POST /api/sessions/{id}/fork`` with ``before_message_id`` (Diadems patch
``api-session-fork-before-message``) copies this prefix into the new conversation: the
carrier-aware prefix ``/undo`` keeps (a compaction carrier keeps its hidden handoff
scaffold), read from the compression segment that holds the row, so a row before a
rotation forks with that segment's own context. A pure read: nothing is rewound.
"""

from __future__ import annotations

from typing import Any

from persistence.conversation.messages import ConversationRequest


class ForkPointUnavailable(ValueError):
    """The row is not an active user-originated turn of this conversation (compacted away, a tool row,
    another conversation)."""


def history_before_message(store, session_id: str, message_id: int) -> list[dict[str, Any]]:
    """The model-fed history just before user row ``message_id`` of the conversation holding ``session_id``."""
    from session_rules.turns import history_before_user_originated_turn

    tip = store.lineage.resolve_resume_target(session_id) or session_id
    request = ConversationRequest(include_row_ids=True, repair_alternation=True)
    for segment in reversed(store.lineage.resume_lineage_ids(tip) or (tip,)):
        durable = [m.as_openai_message() for m in store.messages.read_conversation(segment, request)]
        index = next((i for i, m in enumerate(durable) if m.get("_row_id") == message_id), None)
        if index is None:
            continue
        try:
            prefix, _ = history_before_user_originated_turn(durable, index)
        except ValueError as exc:
            raise ForkPointUnavailable(str(exc)) from exc
        return prefix
    raise ForkPointUnavailable("message is not an active turn of this conversation")
