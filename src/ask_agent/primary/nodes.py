import time
from html import escape
import re

from langchain_core.messages import AIMessage, HumanMessage

from ask_agent.config.llm import get_llm
from ask_agent.knowledge.citations import build_citations
from ask_agent.knowledge.retriever import retrieve_chunks
from ask_agent.primary.prompts import fallback_html, grounded_answer_prompt
from ask_agent.shared.agent_state import AgentState
from ask_agent.shared.constants import Actions

def _default_metrics() -> dict[str, int | bool]:
    return {
        "retrieval_count": 0,
        "processing_ms": int(time.time() * 1000),
        "is_fallback": False,
    }


def _get_metrics(state: AgentState) -> dict[str, int | bool]:
    metrics = state.get("metrics")
    if not isinstance(metrics, dict):
        return _default_metrics()
    return {
        "retrieval_count": int(metrics.get("retrieval_count", 0)),
        "processing_ms": int(metrics.get("processing_ms", int(time.time() * 1000))),
        "is_fallback": bool(metrics.get("is_fallback", False)),
    }


def _llm_accepts_answer(
    user_message: str,
    raw_reply: str,
    chunks: list[dict[str, object]],
) -> bool:
    llm = get_llm()
    context_titles = ", ".join(str(chunk.get("title", "")) for chunk in chunks[:4])
    prompt = (
        "You are a strict QA judge.\n"
        "Determine if the draft answer directly answers the user's question.\n"
        "Reject if it is off-topic or generic.\n"
        "Reply with exactly one token: YES or NO.\n\n"
        f"User question:\n{user_message}\n\n"
        f"Context titles:\n{context_titles}\n\n"
        f"Draft answer:\n{raw_reply}"
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    content = response.content if isinstance(response.content, str) else str(response.content)
    return content.strip().upper().startswith("YES")


def _get_smalltalk_reply(user_message: str) -> str | None:
    normalized = user_message.strip().lower()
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
        return "<p>You’re welcome! Ask me any ATS process question.</p>"
    return None


def _has_query_anchor_in_reply(user_message: str, raw_reply: str) -> bool:
    query_tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", user_message.lower())
        if len(token) >= 4
    }
    if not query_tokens:
        return True

    normalized_reply = raw_reply.lower()
    return any(token in normalized_reply for token in query_tokens)

def _build_response_state(
    state: AgentState,
    raw_reply: str,
    is_fallback: bool,
) -> AgentState:
    metrics = _get_metrics(state)
    normalized_reply = raw_reply.strip() or "<p>I don't know based on the available context.</p>"

    if "<" not in normalized_reply:
        normalized_reply = f"<p>{escape(normalized_reply)}</p>"

    suggestions = [
        "Show me source links",
        "Explain with steps",
        "What should I do next?",
    ]
    if is_fallback:
        suggestions = [
            "Show available sources",
            "Help me rephrase the question",
            "Where can I find this in ATS docs?",
        ]

    ended_at = int(time.time() * 1000)
    started_at = int(metrics.get("processing_ms", ended_at))
    processing_ms = max(0, ended_at - started_at)

    response_payload = {
        "reply": normalized_reply,
        "suggestions": suggestions,
        "citations": state.get("citations", []),
        "metrics": {
            **metrics,
            "processing_ms": processing_ms,
            "is_fallback": is_fallback,
        },
    }

    return {
        **state,
        "messages": [AIMessage(content=normalized_reply)],
        "raw_reply": normalized_reply,
        "html_reply": normalized_reply,
        "suggestions": suggestions,
        "response_payload": response_payload,
        "is_fallback": is_fallback,
        "metrics": response_payload["metrics"],
    }


def _extract_user_message(state: AgentState) -> str:
    def _extract_text_from_part(item: object) -> str:
        if isinstance(item, str):
            return item

        if not isinstance(item, dict):
            return ""

        text = item.get("text")
        if isinstance(text, str):
            return text

        # LangSmith/LangGraph Studio may send parts as:
        # {"type":"text","text":{"value":"..."}}
        if isinstance(text, dict):
            value = text.get("value")
            if isinstance(value, str):
                return value

        value = item.get("value")
        if isinstance(value, str):
            return value

        content = item.get("content")
        if isinstance(content, str):
            return content

        return ""

    user_message = str(state.get("user_message", "")).strip()
    if user_message:
        return user_message

    message = str(state.get("message", "")).strip()
    if message:
        return message

    for message in reversed(state.get("messages", [])):
        if isinstance(message, dict):
            message_type = str(message.get("type", "")).lower()
            role = str(message.get("role", "")).lower()
            content = message.get("content", "")

            is_user_like = message_type in {"human", "user"} or role in {"human", "user"}
            if not is_user_like:
                continue

            if isinstance(content, str) and content.strip():
                return content.strip()

            # Some UIs send content as a list of parts.
            if isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    text = _extract_text_from_part(item)
                    if text:
                        parts.append(text)
                joined = " ".join(part.strip() for part in parts if part.strip()).strip()
                if joined:
                    return joined
            continue

        message_type = str(getattr(message, "type", "")).lower()
        content = getattr(message, "content", "")
        if message_type in {"human", "user"} and isinstance(content, str) and content.strip():
            return content.strip()

        if message_type in {"human", "user"} and isinstance(content, list):
            parts: list[str] = []
            for item in content:
                text = _extract_text_from_part(item)
                if text:
                    parts.append(text)
            joined = " ".join(part.strip() for part in parts if part.strip()).strip()
            if joined:
                return joined
    return ""


def planner_node(state: AgentState) -> AgentState:
    user_message = _extract_user_message(state)
    if not user_message:
        return {
            **state,
            "action": Actions.FALLBACK,
            "user_message": "",
        }

    return {
        **state,
        # Deterministic planner: always retrieve for non-empty questions.
        # This avoids random fallback routing from tool-choice variability.
        "action": Actions.RETRIEVE,
        "user_message": user_message,
    }


def retrieve_context_node(state: AgentState) -> AgentState:
    metrics = _get_metrics(state)
    user_message = _extract_user_message(state)
    if not user_message:
        return {
            **state,
            "retrieved_chunks": [],
            "citations": [],
            "metrics": {
                **metrics,
                "retrieval_count": 0,
            },
        }

    chunks = retrieve_chunks(user_message)
    citations = build_citations(chunks)
    return {
        **state,
        "retrieved_chunks": chunks,
        "citations": citations,
        "metrics": {
            **metrics,
            "retrieval_count": len(chunks),
        },
    }


def grounded_answer_node(state: AgentState) -> AgentState:
    llm = get_llm()
    user_message = _extract_user_message(state)
    if not user_message:
        return _build_response_state(
            state,
            "I don't know based on the available context.",
            True,
        )

    smalltalk_reply = _get_smalltalk_reply(user_message)
    if smalltalk_reply:
        return _build_response_state(state, smalltalk_reply, False)

    prompt = grounded_answer_prompt(user_message, state["retrieved_chunks"])
    response = llm.invoke([HumanMessage(content=prompt)])
    content = response.content if isinstance(response.content, str) else str(response.content)
    raw_reply = content.strip()
    is_fallback = "i don't know based on the available context" in raw_reply.lower()

    return _build_response_state(state, raw_reply, is_fallback)


def guardrail_node(state: AgentState) -> AgentState:
    raw = state.get("raw_reply", "").strip()
    user_message = _extract_user_message(state)
    has_context = len(state.get("retrieved_chunks", [])) > 0
    is_fallback = not has_context or "i don't know based on the available context" in raw.lower()
    if not is_fallback and user_message:
        has_anchor = _has_query_anchor_in_reply(user_message, raw)
        llm_accepts = _llm_accepts_answer(
            user_message,
            raw,
            state.get("retrieved_chunks", []),
        )
        is_fallback = not (has_anchor and llm_accepts)
    if is_fallback == bool(state.get("is_fallback")):
        return state

    return _build_response_state(state, raw, is_fallback)


def fallback_node(state: AgentState) -> AgentState:
    return _build_response_state(
        state,
        fallback_html(state.get("citations", [])),
        True,
    )
