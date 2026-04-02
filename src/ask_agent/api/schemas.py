from typing import Literal

from pydantic import BaseModel, Field


class AskContextMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=6000)


class AskRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    context_window: list[AskContextMessage] = Field(default_factory=list)


class CitationResponse(BaseModel):
    title: str
    url: str
    source_type: str


class MetricsResponse(BaseModel):
    retrieval_count: int
    processing_ms: int
    is_fallback: bool


class AskResponse(BaseModel):
    reply: str
    suggestions: list[str]
    citations: list[CitationResponse]
    metrics: MetricsResponse


class SyncResponse(BaseModel):
    is_reindexed: bool
    feature_docs_count: int
    notion_docs_count: int
    changed_docs_count: int
    notion_pages_crawled: int
    notion_databases_crawled: int
    notion_blocks_processed: int
    skipped_visited_pages: int
    skipped_visited_databases: int
    notion_page_errors: int
