import json
import logging
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llama_index.core import Document, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.settings import Settings as LlamaSettings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

from ask_agent.config.settings import settings
from ask_agent.knowledge.loaders import (
    NotionCrawlStats,
    SourceDocument,
    # load_feature_markdown_documents,
    load_notion_documents,
)

logger = logging.getLogger("uvicorn.error")


@dataclass
class SyncResult:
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


class IndexManager:
    def __init__(self) -> None:
        self._index: VectorStoreIndex | None = None
        self._is_llama_configured = False
        self.persist_path = settings.index_persist_path
        self.sync_state_path = settings.sync_state_file_path
        self.persist_path.mkdir(parents=True, exist_ok=True)
        self.sync_state_path.parent.mkdir(parents=True, exist_ok=True)

    def _ensure_llama_settings(self) -> None:
        if self._is_llama_configured:
            return
        if not settings.openai_api_key.strip():
            raise RuntimeError("OPENAI_API_KEY is missing. Add it to wc-ai-agent/.env.")

        LlamaSettings.embed_model = OpenAIEmbedding(
            model=settings.openai_embed_model,
            api_key=settings.openai_api_key,
        )
        LlamaSettings.llm = OpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0.2,
        )
        self._is_llama_configured = True

    def _read_sync_state(self) -> dict[str, dict[str, Any]]:
        if not self.sync_state_path.exists():
            return {}
        try:
            return json.loads(self.sync_state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _write_sync_state(self, state: dict[str, dict[str, Any]]) -> None:
        self.sync_state_path.write_text(
            json.dumps(state, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _collect_documents(
        self,
        previous_state: dict[str, dict[str, Any]],
        page_ids_override: list[str] | None = None,
    ) -> tuple[list[SourceDocument], NotionCrawlStats]:
        # Feature markdown ingestion is intentionally disabled for now.
        # feature_docs = load_feature_markdown_documents()
        notion_docs, stats = load_notion_documents(
            previous_state=previous_state,
            page_ids_override=page_ids_override,
        )
        return [*notion_docs], stats

    def _to_llama_document(self, source: SourceDocument) -> Document:
        return Document(
            text=source.text,
            doc_id=source.doc_id,
            metadata={
                "source_type": source.source_type,
                "title": source.title,
                "url": source.url,
                "feature_key": source.feature_key,
                "updated_at": source.updated_at,
                "content_hash": source.content_hash,
                "page_id": source.page_id,
                "parent_page_id": source.parent_page_id,
                "depth": source.depth,
            },
        )

    def _source_from_state(
        self,
        doc_id: str,
        entry: dict[str, Any],
    ) -> SourceDocument | None:
        text = entry.get("text")
        if not isinstance(text, str) or not text.strip():
            return None

        if isinstance(entry.get("source_type"), str):
            source_type = str(entry.get("source_type"))
        elif doc_id.startswith("notion::"):
            source_type = "notion"
        elif doc_id.startswith("feature_md::"):
            source_type = "feature_md"
        else:
            source_type = "unknown"

        page_id_from_doc = doc_id.split("notion::", maxsplit=1)[1] if doc_id.startswith("notion::") else ""
        page_id = str(entry.get("page_id", page_id_from_doc))
        content_hash = str(entry.get("content_hash", hashlib.sha256(text.encode("utf-8")).hexdigest()))
        feature_key = str(entry.get("feature_key", "notion" if source_type == "notion" else ""))

        depth_raw = entry.get("depth", 0)
        try:
            depth = int(depth_raw)
        except (TypeError, ValueError):
            depth = 0

        return SourceDocument(
            doc_id=doc_id,
            text=text,
            source_type=source_type,
            title=str(entry.get("title", "Untitled source")),
            url=str(entry.get("url", "")),
            feature_key=feature_key,
            updated_at=str(entry.get("updated_at", "")),
            content_hash=content_hash,
            page_id=page_id,
            parent_page_id=str(entry.get("parent_page_id", "")),
            depth=depth,
        )

    def _merge_with_previous_documents(
        self,
        previous_state: dict[str, dict[str, Any]],
        fresh_docs: list[SourceDocument],
    ) -> list[SourceDocument]:
        merged_docs: dict[str, SourceDocument] = {}
        for doc_id, entry in previous_state.items():
            source = self._source_from_state(doc_id, entry)
            if source is not None:
                merged_docs[doc_id] = source

        for source in fresh_docs:
            merged_docs[source.doc_id] = source

        return list(merged_docs.values())

    def _load_existing_index(self) -> VectorStoreIndex | None:
        try:
            storage = StorageContext.from_defaults(persist_dir=str(self.persist_path))
            return load_index_from_storage(storage)
        except Exception:
            return None

    def sync_and_index(
        self,
        full_reindex: bool = False,
        page_ids_override: list[str] | None = None,
    ) -> SyncResult:
        logger.info(
            "index_sync_started full_reindex=%s page_ids_override=%s",
            full_reindex,
            page_ids_override,
        )
        self._ensure_llama_settings()
        previous_state = self._read_sync_state()
        fresh_docs, notion_stats = self._collect_documents(
            previous_state=previous_state,
            page_ids_override=page_ids_override,
        )
        docs = (
            self._merge_with_previous_documents(previous_state, fresh_docs)
            if page_ids_override
            else fresh_docs
        )
        current_state: dict[str, dict[str, Any]] = {}
        changed_docs_count = 0
        feature_docs_count = 0
        notion_docs_count = 0

        for doc in docs:
            if doc.source_type == "feature_md":
                feature_docs_count += 1
            elif doc.source_type == "notion":
                notion_docs_count += 1

            current_state[doc.doc_id] = {
                "source_type": doc.source_type,
                "content_hash": doc.content_hash,
                "updated_at": doc.updated_at,
                "title": doc.title,
                "url": doc.url,
                "text": doc.text,
                "feature_key": doc.feature_key,
                "page_id": doc.page_id,
                "parent_page_id": doc.parent_page_id,
                "depth": str(doc.depth),
            }

            previous = previous_state.get(doc.doc_id)
            if previous != current_state[doc.doc_id]:
                changed_docs_count += 1

        if (
            not full_reindex
            and changed_docs_count == 0
            and page_ids_override is None
            and self._load_existing_index()
        ):
            self._index = self._load_existing_index()
            logger.info(
                "index_sync_skipped_reindex changed_docs=0 notion_docs=%s pages=%s databases=%s",
                notion_docs_count,
                notion_stats.pages_crawled,
                notion_stats.databases_crawled,
            )
            return SyncResult(
                is_reindexed=False,
                feature_docs_count=feature_docs_count,
                notion_docs_count=notion_docs_count,
                changed_docs_count=0,
                notion_pages_crawled=notion_stats.pages_crawled,
                notion_databases_crawled=notion_stats.databases_crawled,
                notion_blocks_processed=notion_stats.blocks_processed,
                skipped_visited_pages=notion_stats.skipped_visited_pages,
                skipped_visited_databases=notion_stats.skipped_visited_databases,
                notion_page_errors=notion_stats.page_errors,
            )

        if page_ids_override and changed_docs_count == 0:
            logger.info(
                "index_sync_forced_reindex_for_page_override page_ids_override=%s",
                page_ids_override,
            )

        llama_docs = [self._to_llama_document(doc) for doc in docs]
        self._index = VectorStoreIndex.from_documents(llama_docs)
        self._index.storage_context.persist(persist_dir=str(self.persist_path))
        self._write_sync_state(current_state)
        logger.info(
            "index_sync_reindexed changed_docs=%s notion_docs=%s pages=%s databases=%s blocks=%s errors=%s",
            changed_docs_count,
            notion_docs_count,
            notion_stats.pages_crawled,
            notion_stats.databases_crawled,
            notion_stats.blocks_processed,
            notion_stats.page_errors,
        )

        return SyncResult(
            is_reindexed=True,
            feature_docs_count=feature_docs_count,
            notion_docs_count=notion_docs_count,
            changed_docs_count=changed_docs_count,
            notion_pages_crawled=notion_stats.pages_crawled,
            notion_databases_crawled=notion_stats.databases_crawled,
            notion_blocks_processed=notion_stats.blocks_processed,
            skipped_visited_pages=notion_stats.skipped_visited_pages,
            skipped_visited_databases=notion_stats.skipped_visited_databases,
            notion_page_errors=notion_stats.page_errors,
        )

    def get_index(self) -> VectorStoreIndex:
        if self._index is not None:
            return self._index

        loaded = self._load_existing_index()
        if loaded is not None:
            self._index = loaded
            return loaded

        self.sync_and_index(full_reindex=True)
        if self._index is None:
            raise RuntimeError("Failed to initialize knowledge index.")
        return self._index


index_manager = IndexManager()
