from typing import Annotated, Any, TypedDict

from langgraph.graph.message import AnyMessage, add_messages


class IRetrievedChunk(TypedDict):
    text: str
    score: float
    source_type: str
    title: str
    url: str
    feature_key: str


class ICitation(TypedDict):
    title: str
    url: str
    source_type: str


class IAgentMetrics(TypedDict):
    retrieval_count: int
    processing_ms: int
    is_fallback: bool


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_message: str
    action: str
    retrieved_chunks: list[IRetrievedChunk]
    citations: list[ICitation]
    raw_reply: str
    html_reply: str
    suggestions: list[str]
    is_fallback: bool
    error: str | None
    metrics: IAgentMetrics
    response_payload: dict[str, Any]
