"""Persistent session state, conversation compaction, and async memory consolidation.

Provides:
- ``SlidingWindowCompactor``: Sliding window and token-budget conversation compaction.
- ``build_adk_compaction_config``: ADK ``EventsCompactionConfig`` builder with safe fallback.
- ``SessionStore``: Persistent session storage backed by Google Cloud Firestore and
  Vertex AI Search (Discovery Engine) with graceful local JSON fallback.
- Non-blocking async memory consolidation via ``asyncio.create_task`` so the UI
  never blocks, with mandatory ``scrub_pii`` enforcement before every memory write.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from observability import get_logger, scrub_pii, start_traced_span, trace_span

logger = get_logger("agentops.session_store")


@dataclass(frozen=True)
class CompactionConfig:
    """Configuration for sliding-window and token-budget conversation compaction."""

    compaction_interval: int = 8
    overlap_size: int = 2
    max_turns: int = 12
    max_tokens: int = 6000
    preserve_system_messages: bool = True


def estimate_token_count(text: str) -> int:
    """Estimate token count conservatively (~4 characters per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class SlidingWindowCompactor:
    """Compact conversation history using sliding-window and token-budget truncation."""

    def __init__(self, config: Optional[CompactionConfig] = None) -> None:
        self.config = config or CompactionConfig()

    @trace_span("session_store.compact_history")
    def compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Compact conversation turns while preserving pinned system messages and recent context.

        Args:
            messages: Ordered list of conversation turn dictionaries (with ``role`` and
                ``content`` keys).

        Returns:
            Compacted list of messages respecting ``max_turns`` and ``max_tokens``.
        """
        if not messages:
            return []

        system_messages: list[dict[str, Any]] = []
        conversational: list[dict[str, Any]] = []

        for msg in messages:
            clean_msg = scrub_pii(msg)
            if (
                self.config.preserve_system_messages
                and str(clean_msg.get("role", "")).lower() == "system"
            ):
                system_messages.append(clean_msg)
            else:
                conversational.append(clean_msg)

        # Sliding window turn truncation, preserving overlap summary when trimmed.
        dropped_count = 0
        if len(conversational) > self.config.max_turns:
            dropped_count = len(conversational) - self.config.max_turns
            window_start = max(0, dropped_count - self.config.overlap_size)
            conversational = conversational[window_start:]

        # Enforce token budget from newest to oldest.
        token_budget = self.config.max_tokens
        for sys_msg in system_messages:
            token_budget -= estimate_token_count(str(sys_msg.get("content", "")))

        kept_reversed: list[dict[str, Any]] = []
        used_tokens = 0
        for msg in reversed(conversational):
            content_str = str(msg.get("content", ""))
            msg_tokens = estimate_token_count(content_str)
            if kept_reversed and (used_tokens + msg_tokens > max(256, token_budget)):
                dropped_count += 1
                continue
            kept_reversed.append(msg)
            used_tokens += msg_tokens

        kept = list(reversed(kept_reversed))
        if dropped_count > 0:
            summary_marker = {
                "role": "system",
                "content": (
                    f"[Compacted {dropped_count} earlier turn(s) via sliding-window "
                    f"compaction; retained {len(kept)} recent turn(s) within "
                    f"{self.config.max_tokens} token budget.]"
                ),
            }
            return [*system_messages, summary_marker, *kept]
        return [*system_messages, *kept]


def build_adk_compaction_config(
    compaction_interval: int = 8,
    overlap_size: int = 2,
) -> Any:
    """Build an ADK ``EventsCompactionConfig`` when supported by installed ``google-adk``.

    Falls back to local ``CompactionConfig`` dataclass if the ADK version does not
    expose ``EventsCompactionConfig``.
    """
    for module_path in ("google.adk.apps.app", "google.adk.apps.compaction"):
        try:
            module = __import__(module_path, fromlist=["EventsCompactionConfig"])
            cfg_cls = getattr(module, "EventsCompactionConfig", None)
            if cfg_cls is not None:
                return cfg_cls(
                    compaction_interval=compaction_interval,
                    overlap_size=overlap_size,
                )
        except Exception:
            continue
    return CompactionConfig(
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
    )


class SessionStore:
    """Persistent session state store with Firestore + Vertex AI Search and local fallback."""

    def __init__(
        self,
        *,
        project_id: Optional[str] = None,
        collection_name: str = "agentops_raci_sessions",
        datastore_id: Optional[str] = None,
        local_dir: str | Path = ".local_sessions",
        compactor: Optional[SlidingWindowCompactor] = None,
    ) -> None:
        self.project_id = (project_id or os.getenv("GCP_PROJECT_ID", "")).strip()
        self.collection_name = collection_name
        self.datastore_id = (
            datastore_id or os.getenv("VERTEX_AI_SEARCH_DATASTORE_ID", "")
        ).strip()
        self.local_dir = Path(local_dir)
        self.compactor = compactor or SlidingWindowCompactor()

        self._memory_cache: dict[str, dict[str, Any]] = {}
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._firestore_client: Any = None
        self._firestore_checked = False
        self._search_client: Any = None
        self._search_checked = False

    def _get_firestore_client(self) -> Any:
        """Lazily initialize Google Cloud Firestore client when configured."""
        if self._firestore_checked:
            return self._firestore_client
        self._firestore_checked = True

        if not self.project_id:
            return None
        try:
            from google.cloud import firestore  # type: ignore[import-untyped]

            database_id = os.getenv("FIRESTORE_DATABASE", "(default)")
            self._firestore_client = firestore.Client(
                project=self.project_id,
                database=database_id,
            )
        except Exception as exc:
            logger.warning(
                "firestore_unavailable_using_local_fallback",
                project_id=self.project_id,
                error=str(exc),
            )
            self._firestore_client = None
        return self._firestore_client

    def _get_vertex_search_client(self) -> Any:
        """Lazily initialize Vertex AI Search (Discovery Engine) client when configured."""
        if self._search_checked:
            return self._search_client
        self._search_checked = True

        if not (self.project_id and self.datastore_id):
            return None
        try:
            from google.cloud import discoveryengine_v1  # type: ignore[import-untyped]

            self._search_client = discoveryengine_v1.SearchServiceClient()
        except Exception as exc:
            logger.warning(
                "vertex_ai_search_unavailable_using_local_fallback",
                project_id=self.project_id,
                error=str(exc),
            )
            self._search_client = None
        return self._search_client

    def _local_session_path(self, session_id: str) -> Path:
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)
        return self.local_dir / f"{safe_id}.json"

    @trace_span("session_store.save_session")
    def save_session(self, session_id: str, state: dict[str, Any]) -> dict[str, Any]:
        """Persist session state after mandatory PII redaction and history compaction.

        Args:
            session_id: Unique conversation/session identifier.
            state: Session dictionary (messages, discovery inputs, RACI state, etc.).

        Returns:
            The sanitized and persisted session payload.
        """
        scrubbed_state: dict[str, Any] = scrub_pii(state)
        if isinstance(scrubbed_state.get("messages"), list):
            scrubbed_state["messages"] = self.compactor.compact(
                scrubbed_state["messages"]
            )
        scrubbed_state["session_id"] = session_id
        scrubbed_state["updated_at"] = datetime.now(timezone.utc).isoformat()

        self._memory_cache[session_id] = scrubbed_state

        fs_client = self._get_firestore_client()
        if fs_client is not None:
            try:
                doc_ref = fs_client.collection(self.collection_name).document(session_id)
                doc_ref.set(scrubbed_state, merge=True)
                logger.info(
                    "session_saved_firestore",
                    session_id=session_id,
                    collection=self.collection_name,
                )
                return scrubbed_state
            except Exception as exc:
                logger.warning(
                    "firestore_write_failed_falling_back_local",
                    session_id=session_id,
                    error=str(exc),
                )

        # Graceful local disk fallback
        try:
            self.local_dir.mkdir(parents=True, exist_ok=True)
            path = self._local_session_path(session_id)
            path.write_text(json.dumps(scrubbed_state, indent=2), encoding="utf-8")
            logger.info("session_saved_local_fallback", session_id=session_id)
        except Exception as exc:
            logger.warning(
                "local_session_disk_write_failed",
                session_id=session_id,
                error=str(exc),
            )
        return scrubbed_state

    @trace_span("session_store.load_session")
    def load_session(self, session_id: str) -> dict[str, Any]:
        """Load session state from Firestore, local fallback, or fresh default."""
        fs_client = self._get_firestore_client()
        if fs_client is not None:
            try:
                doc = fs_client.collection(self.collection_name).document(session_id).get()
                if doc.exists:
                    data = scrub_pii(doc.to_dict() or {})
                    self._memory_cache[session_id] = data
                    return data
            except Exception as exc:
                logger.warning(
                    "firestore_read_failed_falling_back_local",
                    session_id=session_id,
                    error=str(exc),
                )

        if session_id in self._memory_cache:
            return self._memory_cache[session_id]

        path = self._local_session_path(session_id)
        if path.exists():
            try:
                data = scrub_pii(json.loads(path.read_text(encoding="utf-8")))
                self._memory_cache[session_id] = data
                return data
            except Exception as exc:
                logger.warning(
                    "local_session_read_failed",
                    session_id=session_id,
                    error=str(exc),
                )

        return {"session_id": session_id, "messages": [], "consolidated_memories": []}

    @trace_span("session_store.search_prior_engagements")
    def search_prior_engagements(
        self, query: str, page_size: int = 3
    ) -> list[dict[str, Any]]:
        """Query Vertex AI Search for synthetic prior RACI patterns, with local fallback."""
        clean_query = str(scrub_pii(query))
        client = self._get_vertex_search_client()
        if client is not None and self.project_id and self.datastore_id:
            try:
                location = os.getenv("VERTEX_AI_SEARCH_LOCATION", "global")
                serving_config = (
                    f"projects/{self.project_id}/locations/{location}/collections/"
                    f"default_collection/dataStores/{self.datastore_id}/servingConfigs/"
                    "default_search"
                )
                response = client.search(
                    request={
                        "serving_config": serving_config,
                        "query": clean_query,
                        "page_size": page_size,
                    }
                )
                results: list[dict[str, Any]] = []
                for item in response.results:
                    doc_data = dict(item.document.derived_struct_data)
                    results.append(scrub_pii(doc_data))
                return results
            except Exception as exc:
                logger.warning(
                    "vertex_ai_search_query_failed",
                    error=str(exc),
                )

        # Local fallback: keyword scan over cached sessions
        matches: list[dict[str, Any]] = []
        lowered = clean_query.lower()
        for sess_id, payload in self._memory_cache.items():
            serialized = json.dumps(payload).lower()
            if any(tok in serialized for tok in lowered.split() if len(tok) > 2):
                matches.append(
                    {
                        "session_id": sess_id,
                        "consolidated_memories": payload.get("consolidated_memories", []),
                    }
                )
            if len(matches) >= page_size:
                break
        return matches

    async def consolidate_memory_async(
        self,
        session_id: str,
        new_events: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Asynchronously consolidate and scrub session memory without blocking the UI.

        Args:
            session_id: Target session ID.
            new_events: New conversational/tool events to consolidate into long-term memory.

        Returns:
            Updated session state dictionary.
        """
        with start_traced_span(
            "session_store.consolidate_memory_async",
            {"session_id": session_id, "event_count": len(new_events)},
        ):
            # Yield immediately so caller/UI loop remains responsive.
            await asyncio.sleep(0)
            current = self.load_session(session_id)
            clean_events = scrub_pii(new_events)

            messages = list(current.get("messages", []))
            messages.extend(clean_events)
            compacted = self.compactor.compact(messages)

            consolidated = list(current.get("consolidated_memories", []))
            for event in clean_events:
                summary_text = str(event.get("content", "")).strip()
                if summary_text:
                    consolidated.append(
                        {
                            "role": event.get("role", "assistant"),
                            "summary": summary_text[:400],
                            "recorded_at": datetime.now(timezone.utc).isoformat(),
                        }
                    )

            current["messages"] = compacted
            current["consolidated_memories"] = consolidated[-20:]
            saved = self.save_session(session_id, current)
            logger.info(
                "async_memory_consolidation_completed",
                session_id=session_id,
                retained_messages=len(compacted),
                consolidated_count=len(current["consolidated_memories"]),
            )
            return saved

    def schedule_memory_consolidation(
        self,
        session_id: str,
        new_events: list[dict[str, Any]],
    ) -> Optional[asyncio.Task[dict[str, Any]]]:
        """Schedule non-blocking background memory consolidation using ``asyncio.create_task``.

        Args:
            session_id: Session identifier to update.
            new_events: List of newly produced events/messages.

        Returns:
            The created ``asyncio.Task`` if an event loop is running, else ``None`` after
            synchronous fallback save.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No active event loop (e.g., sync CLI call) — perform safe sync save.
            current = self.load_session(session_id)
            messages = list(current.get("messages", []))
            messages.extend(scrub_pii(new_events))
            current["messages"] = messages
            self.save_session(session_id, current)
            return None

        task = loop.create_task(
            self.consolidate_memory_async(session_id, new_events),
            name=f"memory-consolidate-{session_id}",
        )
        self._background_tasks.add(task)

        def _on_done(completed: asyncio.Task[dict[str, Any]]) -> None:
            self._background_tasks.discard(completed)
            if not completed.cancelled() and completed.exception() is not None:
                logger.error(
                    "async_memory_consolidation_failed",
                    session_id=session_id,
                    error=str(completed.exception()),
                )

        task.add_done_callback(_on_done)
        return task


DEFAULT_SESSION_STORE = SessionStore()
