import time
import uuid
import logging
import json
import re
from collections.abc import Generator

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage

from ask_agent.config.llm import get_llm
from ask_agent.knowledge.indexing import index_manager
from ask_agent.knowledge.retriever import retrieve_chunks
from ask_agent.primary.graph import graph
from ask_agent.primary.prompts import fallback_html, grounded_answer_prompt
from ask_agent.shared.agent_state import AgentState
from ask_agent.api.schemas import AskRequest, AskResponse, SyncResponse

app = FastAPI(title="WhiteCarrot ASK Agent", version="0.1.0")
logger = logging.getLogger("uvicorn.error")


def _normalize_page_id(candidate: str) -> str | None:
    compact = re.sub(r"[^0-9a-fA-F]", "", candidate)
    if len(compact) != 32:
        return None
    return (
        f"{compact[0:8]}-{compact[8:12]}-{compact[12:16]}-"
        f"{compact[16:20]}-{compact[20:32]}"
    )


def _extract_page_id_from_notion_link(notion_link: str) -> str | None:
    # Supports raw UUID, compact 32-char IDs, and Notion URLs containing page IDs.
    match = re.search(r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{32})", notion_link)
    if not match:
        return None
    return _normalize_page_id(match.group(1))


def _strip_html_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text)


def _is_followup_like_query(message: str) -> bool:
    normalized = message.strip().lower()
    if not normalized:
        return False

    token_count = len(re.findall(r"[a-z0-9]+", normalized))
    if token_count <= 4:
        return True

    followup_markers = (
        "is that",
        "is this",
        "are you sure",
        "can we",
        "correct",
        "right",
        "double check",
        "confirm",
        "for now",
        "only",
    )
    if any(marker in normalized for marker in followup_markers):
        return True

    has_reference_pronoun = re.search(r"\b(it|that|this|those|these)\b", normalized)
    return bool(has_reference_pronoun and token_count <= 10)


def _rewrite_query_with_context(
    user_message: str,
    context_window: list[object],
) -> str:
    if not _is_followup_like_query(user_message):
        return user_message

    context_lines: list[str] = []
    for item in context_window[-8:]:
        role = ""
        content = ""
        if isinstance(item, dict):
            role = str(item.get("role", "")).strip().lower()
            content = str(item.get("content", "")).strip()
        else:
            role = str(getattr(item, "role", "")).strip().lower()
            content = str(getattr(item, "content", "")).strip()

        if not content:
            continue
        normalized_content = re.sub(r"\s+", " ", _strip_html_tags(content)).strip()
        if not normalized_content:
            continue
        context_lines.append(f"{role or 'unknown'}: {normalized_content[:300]}")

    if not context_lines:
        return user_message

    llm = get_llm()
    prompt = (
        "Rewrite the follow-up user query into a standalone ATS help query using chat history.\n"
        "Preserve intent. Keep it concise. Do not answer the question.\n"
        "Return only the rewritten query text.\n\n"
        "Conversation history:\n"
        f"{chr(10).join(context_lines)}\n\n"
        f"Follow-up query:\n{user_message}"
    )

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
    except Exception:
        return user_message

    rewritten = (
        response.content if isinstance(response.content, str) else str(response.content)
    ).strip()
    if not rewritten:
        return user_message
    return rewritten


@app.on_event("startup")
def startup_sync() -> None:
    logger.info(
        "startup_sync_disabled. Use manual sync: "
        "POST /sync?notion_link=<notion_page_url> or POST /sync/notion?notion_link=<notion_page_url>",
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/sync", response_model=SyncResponse)
def sync(
    full_reindex: bool = Query(default=False),
    notion_link: str | None = Query(default=None),
) -> SyncResponse:
    started_at_ms = int(time.time() * 1000)
    page_ids_override: list[str] | None = None
    if notion_link:
        page_id = _extract_page_id_from_notion_link(notion_link)
        if not page_id:
            raise HTTPException(
                status_code=400,
                detail="Invalid notion_link. Provide a valid Notion page URL or page ID.",
            )
        page_ids_override = [page_id]

    logger.info(
        "sync_requested full_reindex=%s notion_link=%s page_ids_override=%s",
        full_reindex,
        notion_link,
        page_ids_override,
    )
    try:
        result = index_manager.sync_and_index(
            full_reindex=full_reindex,
            page_ids_override=page_ids_override,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed_ms = int(time.time() * 1000) - started_at_ms
    logger.info(
        "sync_completed reindexed=%s changed_docs=%s notion_docs=%s pages=%s databases=%s blocks=%s errors=%s elapsed_ms=%s",
        result.is_reindexed,
        result.changed_docs_count,
        result.notion_docs_count,
        result.notion_pages_crawled,
        result.notion_databases_crawled,
        result.notion_blocks_processed,
        result.notion_page_errors,
        elapsed_ms,
    )
    return SyncResponse(
        is_reindexed=result.is_reindexed,
        feature_docs_count=result.feature_docs_count,
        notion_docs_count=result.notion_docs_count,
        changed_docs_count=result.changed_docs_count,
        notion_pages_crawled=result.notion_pages_crawled,
        notion_databases_crawled=result.notion_databases_crawled,
        notion_blocks_processed=result.notion_blocks_processed,
        skipped_visited_pages=result.skipped_visited_pages,
        skipped_visited_databases=result.skipped_visited_databases,
        notion_page_errors=result.notion_page_errors,
    )


@app.post("/sync/notion", response_model=SyncResponse)
def sync_notion(
    full_reindex: bool = Query(default=True),
    notion_link: str | None = Query(default=None),
) -> SyncResponse:
    return sync(full_reindex=full_reindex, notion_link=notion_link)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    trace_id = str(uuid.uuid4())
    started_at = int(time.time() * 1000)
    resolved_user_message = _rewrite_query_with_context(
        payload.message,
        list(payload.context_window),
    )
    context_messages = [
        {
            "type": "human" if item.role.lower() == "user" else "ai",
            "role": item.role.lower(),
            "content": item.content,
        }
        for item in payload.context_window
        if item.content.strip()
    ]
    initial_state: AgentState = {
        "messages": context_messages,
        "user_message": resolved_user_message,
        "action": "retrieve",
        "retrieved_chunks": [],
        "citations": [],
        "raw_reply": "",
        "html_reply": "",
        "suggestions": [],
        "is_fallback": False,
        "error": None,
        "metrics": {
            "retrieval_count": 0,
            "processing_ms": started_at,
            "is_fallback": False,
        },
        "response_payload": {},
    }

    try:
        final_state = graph.invoke(initial_state)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    response_payload = final_state["response_payload"]
    logger.info(
        "ask_request_completed",
        extra={
            "trace_id": trace_id,
            "retrieval_count": response_payload["metrics"]["retrieval_count"],
            "processing_ms": response_payload["metrics"]["processing_ms"],
            "is_fallback": response_payload["metrics"]["is_fallback"],
        },
    )

    return AskResponse(**response_payload)


def _smalltalk_html(message: str) -> str | None:
    normalized = message.strip().lower()
    if normalized in {"hi", "hello", "hey", "hola"}:
        return (
            "<p>Hi! I can help with ATS how-to questions based on available knowledge.</p>"
        )
    if normalized in {"how are you", "how are you?", "how r u", "how are u"}:
        return (
            "<p>I'm doing well, thanks.</p>"
            "<p>I can help with ATS product questions from the indexed knowledge base.</p>"
        )
    if normalized in {"thanks", "thank you", "thx"}:
        return "<p>You're welcome! Ask me any ATS process question.</p>"
    return None


def _sse(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _extract_stream_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict):
                text = item.get('text')
                if isinstance(text, str):
                    parts.append(text)
        return ''.join(parts)
    return ''


@app.post("/ask/stream")
def ask_stream(payload: AskRequest) -> StreamingResponse:
    user_message = payload.message.strip()
    resolved_user_message = _rewrite_query_with_context(
        user_message,
        list(payload.context_window),
    ).strip()

    def event_generator() -> Generator[str, None, None]:
        if not user_message:
            reply = "<p>I don't know based on the available context.</p>"
            yield _sse('delta', {'text': reply})
            yield _sse('suggestions', {'suggestions': ['Show available sources']})
            yield _sse('done', {})
            return

        smalltalk_reply = _smalltalk_html(user_message)
        if smalltalk_reply:
            yield _sse('delta', {'text': smalltalk_reply})
            yield _sse(
                'suggestions',
                {'suggestions': ['How to create and publish job', 'Show me source links']},
            )
            yield _sse('done', {})
            return

        chunks = retrieve_chunks(resolved_user_message)
        citations = [
            {
                "title": chunk.get("title", "Untitled source"),
                "url": chunk.get("url", ""),
                "source_type": chunk.get("source_type", "unknown"),
            }
            for chunk in chunks
            if str(chunk.get("url", "")).strip()
        ]
        if not chunks:
            fallback = fallback_html(citations)
            yield _sse('delta', {'text': fallback})
            yield _sse('suggestions', {'suggestions': ['Show available sources']})
            yield _sse('done', {})
            return

        prompt = grounded_answer_prompt(resolved_user_message, chunks)
        llm = get_llm()
        full_reply = ''
        for chunk in llm.stream([HumanMessage(content=prompt)]):
            content = _extract_stream_text(chunk.content)
            if not content:
                continue
            full_reply += content
            yield _sse('delta', {'text': content})

        is_fallback = "i don't know based on the available context" in full_reply.lower()
        suggestions = (
            ['Show available sources', 'Help me rephrase the question']
            if is_fallback
            else ['Show me source links', 'Explain with steps', 'What should I do next?']
        )
        yield _sse('suggestions', {'suggestions': suggestions})
        yield _sse('done', {})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
