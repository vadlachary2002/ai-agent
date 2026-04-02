import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from notion_client import Client
from notion_client.errors import APIResponseError, HTTPResponseError, RequestTimeoutError

from ask_agent.config.settings import settings

logger = logging.getLogger("uvicorn.error")
T = TypeVar("T")


@dataclass
class SourceDocument:
    doc_id: str
    text: str
    source_type: str
    title: str
    url: str
    feature_key: str
    updated_at: str
    content_hash: str
    page_id: str = ""
    parent_page_id: str = ""
    depth: int = 0


@dataclass
class NotionCrawlStats:
    pages_crawled: int = 0
    databases_crawled: int = 0
    blocks_processed: int = 0
    skipped_visited_pages: int = 0
    skipped_visited_databases: int = 0
    skipped_due_to_page_limit: int = 0
    page_errors: int = 0
    crawled_page_ids: list[str] = field(default_factory=list)


def _content_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_feature_markdown_documents() -> list[SourceDocument]:
    # Feature markdown ingestion is intentionally disabled for now.
    # Keep implementation commented for easy future re-enable.
    return []

    # root = settings.feature_docs_path
    # if not root.exists():
    #     return []
    #
    # docs: list[SourceDocument] = []
    # files = sorted(root.rglob("*.md"))
    # for file_path in files:
    #     text = file_path.read_text(encoding="utf-8")
    #     rel_path = str(file_path.relative_to(root))
    #     docs.append(
    #         SourceDocument(
    #             doc_id=f"feature_md::{rel_path}",
    #             text=text,
    #             source_type="feature_md",
    #             title=file_path.stem.replace("-", " ").replace("_", " ").title(),
    #             url=f"repo://candidate_flow_be/features/{rel_path}",
    #             feature_key=file_path.parent.name,
    #             updated_at=str(int(file_path.stat().st_mtime)),
    #             content_hash=_content_hash(text),
    #             page_id=rel_path,
    #         ),
    #     )
    # return docs


def _extract_plain_text_from_rich_text(rich_text: list[dict]) -> str:
    parts = []
    for item in rich_text:
        plain_text = item.get("plain_text", "")
        if plain_text:
            parts.append(plain_text)
    return "".join(parts).strip()


def _extract_block_text(block: dict) -> str:
    block_type = block.get("type", "")
    payload = block.get(block_type, {})
    if "rich_text" in payload:
        return _extract_plain_text_from_rich_text(payload.get("rich_text", []))
    if block_type == "child_page":
        return payload.get("title", "")
    return ""


def _sleep_for_rate_limit() -> None:
    delay_ms = settings.notion_request_delay_ms
    if delay_ms > 0:
        time.sleep(delay_ms / 1000)


def _call_with_retry(
    operation_name: str,
    fn: Callable[[], T],
) -> T:
    max_attempts = max(1, settings.notion_retry_attempts)
    backoff_ms = max(0, settings.notion_retry_backoff_ms)
    attempt = 0

    while True:
        attempt += 1
        _sleep_for_rate_limit()
        try:
            return fn()
        except (APIResponseError, HTTPResponseError, RequestTimeoutError) as exc:
            is_retryable = getattr(exc, "status", None) in {429, 500, 502, 503, 504}
            if attempt >= max_attempts or not is_retryable:
                raise
            sleep_ms = backoff_ms * (2 ** (attempt - 1))
            logger.warning(
                "notion_retry",
                extra={
                    "operation": operation_name,
                    "attempt": attempt,
                    "sleep_ms": sleep_ms,
                    "error": str(exc),
                },
            )
            if sleep_ms > 0:
                time.sleep(sleep_ms / 1000)


def list_block_children_paginated(client: Client, block_id: str) -> list[dict]:
    blocks: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        response = _call_with_retry(
            operation_name="blocks.children.list",
            fn=lambda: client.blocks.children.list(block_id=block_id, start_cursor=cursor),
        )
        blocks.extend(response.get("results", []))
        if not response.get("has_more", False):
            break
        cursor = response.get("next_cursor")
        if not cursor:
            break
    return blocks  # type: ignore[return-value]


def fetch_database_pages_paginated(client: Client, database_id: str) -> list[dict]:
    pages: list[dict[str, Any]] = []
    cursor: str | None = None

    while True:
        response = _call_with_retry(
            operation_name="databases.query",
            fn=lambda: client.databases.query(
                database_id=database_id,
                start_cursor=cursor,
                page_size=100,
            ),
        )
        pages.extend(response.get("results", []))
        if not response.get("has_more", False):
            break
        cursor = response.get("next_cursor")
        if not cursor:
            break
    return pages  # type: ignore[return-value]


def _extract_nested_block_text(
    client: Client,
    block: dict[str, Any],
    *,
    visited_block_ids: set[str],
    stats: NotionCrawlStats,
) -> list[str]:
    lines: list[str] = []
    stats.blocks_processed += 1
    text = _extract_block_text(block)
    if text:
        lines.append(text)

    if not block.get("has_children", False):
        return lines

    block_id = block.get("id")
    if not isinstance(block_id, str):
        return lines
    if block_id in visited_block_ids:
        return lines
    visited_block_ids.add(block_id)

    child_blocks = list_block_children_paginated(client, block_id)
    for child in child_blocks:
        lines.extend(
            _extract_nested_block_text(
                client,
                child,
                visited_block_ids=visited_block_ids,
                stats=stats,
            ),
        )
    return lines


def _build_page_text(
    client: Client,
    page_blocks: list[dict[str, Any]],
    *,
    stats: NotionCrawlStats,
) -> str:
    lines: list[str] = []
    visited_block_ids: set[str] = set()
    for block in page_blocks:
        lines.extend(
            _extract_nested_block_text(
                client,
                block,
                visited_block_ids=visited_block_ids,
                stats=stats,
            ),
        )
    return "\n".join(line for line in lines if line).strip()


@dataclass
class _CrawledPage:
    page_id: str
    parent_page_id: str
    depth: int
    page_payload: dict[str, Any]
    page_blocks: list[dict[str, Any]]


def crawl_notion_tree(
    client: Client,
    page_id: str,
    *,
    visited_page_ids: set[str],
    visited_database_ids: set[str],
    stats: NotionCrawlStats,
    depth: int = 0,
    parent_page_id: str = "",
) -> list[_CrawledPage]:
    max_pages = max(0, settings.notion_max_pages_to_crawl)
    if max_pages > 0 and stats.pages_crawled >= max_pages:
        stats.skipped_due_to_page_limit += 1
        logger.info(
            "notion_crawl_page_skipped_by_limit page_id=%s max_pages=%s pages_crawled=%s",
            page_id,
            max_pages,
            stats.pages_crawled,
        )
        return []

    if page_id in visited_page_ids:
        stats.skipped_visited_pages += 1
        logger.info("notion_crawl_page_skipped_visited page_id=%s", page_id)
        return []

    visited_page_ids.add(page_id)
    logger.info(
        "notion_crawl_page page_id=%s parent_page_id=%s depth=%s",
        page_id,
        parent_page_id,
        depth,
    )

    try:
        page = _call_with_retry(
            operation_name="pages.retrieve",
            fn=lambda: client.pages.retrieve(page_id=page_id),
        )
    except (APIResponseError, HTTPResponseError, RequestTimeoutError):
        stats.page_errors += 1
        logger.exception(
            "notion_page_retrieve_failed",
            extra={"page_id": page_id, "depth": depth},
        )
        return []

    page_blocks = list_block_children_paginated(client, page_id)
    stats.pages_crawled += 1
    stats.crawled_page_ids.append(page_id)

    crawled_pages = [
        _CrawledPage(
            page_id=page_id,
            parent_page_id=parent_page_id,
            depth=depth,
            page_payload=page,  # type: ignore[arg-type]
            page_blocks=page_blocks,
        ),
    ]

    for block in page_blocks:
        block_type = block.get("type")
        if block_type == "child_page":
            child_id = block.get("id")
            if isinstance(child_id, str):
                crawled_pages.extend(
                    crawl_notion_tree(
                        client,
                        child_id,
                        visited_page_ids=visited_page_ids,
                        visited_database_ids=visited_database_ids,
                        stats=stats,
                        depth=depth + 1,
                        parent_page_id=page_id,
                    ),
                )
            continue

        if block_type != "child_database":
            continue

        database_id = block.get("id")
        if not isinstance(database_id, str):
            continue
        if database_id in visited_database_ids:
            stats.skipped_visited_databases += 1
            logger.info(
                "notion_crawl_database_skipped_visited database_id=%s",
                database_id,
            )
            continue
        visited_database_ids.add(database_id)
        stats.databases_crawled += 1

        logger.info(
            "notion_crawl_database database_id=%s parent_page_id=%s depth=%s",
            database_id,
            page_id,
            depth + 1,
        )
        database_pages = fetch_database_pages_paginated(client, database_id)
        for db_page in database_pages:
            db_page_id = db_page.get("id")
            if isinstance(db_page_id, str):
                crawled_pages.extend(
                    crawl_notion_tree(
                        client,
                        db_page_id,
                        visited_page_ids=visited_page_ids,
                        visited_database_ids=visited_database_ids,
                        stats=stats,
                        depth=depth + 1,
                        parent_page_id=page_id,
                    ),
                )
    return crawled_pages


def load_notion_documents(
    previous_state: dict[str, dict[str, Any]] | None = None,
    page_ids_override: list[str] | None = None,
) -> tuple[list[SourceDocument], NotionCrawlStats]:
    if not settings.notion_api_key:
        return [], NotionCrawlStats()

    client = Client(auth=settings.notion_api_key)
    docs: list[SourceDocument] = []
    stats = NotionCrawlStats()
    previous = previous_state or {}
    page_ids = [*page_ids_override] if page_ids_override else settings.notion_page_id_list
    if not page_ids_override and settings.notion_root_page_id_value:
        page_ids = [*page_ids, settings.notion_root_page_id_value]
    if not page_ids:
        return [], stats

    visited_page_ids: set[str] = set()
    visited_database_ids: set[str] = set()
    crawled_pages: list[_CrawledPage] = []
    for root_page_id in page_ids:
        crawled_pages.extend(
            crawl_notion_tree(
                client,
                root_page_id,
                visited_page_ids=visited_page_ids,
                visited_database_ids=visited_database_ids,
                stats=stats,
            ),
        )

    for crawled in crawled_pages:
        page_id = crawled.page_id
        page = crawled.page_payload
        doc_id = f"notion::{page_id}"
        updated_at = str(page.get("last_edited_time", ""))

        cached_entry = previous.get(doc_id, {})
        cached_updated_at = str(cached_entry.get("last_edited_time", ""))

        title = f"Notion Page {page_id}"
        props = page.get("properties", {})
        for _, prop in props.items():
            if prop.get("type") == "title":
                title_text = _extract_plain_text_from_rich_text(prop.get("title", []))
                if title_text:
                    title = title_text
                    break
        notion_url = page.get("url", f"https://www.notion.so/{page_id.replace('-', '')}")

        if (
            cached_updated_at
            and updated_at
            and cached_updated_at == updated_at
            and isinstance(cached_entry.get("text"), str)
        ):
            content = str(cached_entry.get("text"))
            content_hash = str(cached_entry.get("content_hash", _content_hash(content)))
            title = str(cached_entry.get("title", title))
            notion_url = str(cached_entry.get("url", notion_url))
        else:
            content = _build_page_text(client, crawled.page_blocks, stats=stats)
            content_hash = _content_hash(content if content else title)

        if not content:
            content = title
            content_hash = _content_hash(content)

        docs.append(
            SourceDocument(
                doc_id=doc_id,
                text=content,
                source_type="notion",
                title=title,
                url=notion_url,
                feature_key="notion",
                updated_at=updated_at,
                content_hash=content_hash,
                page_id=page_id,
                parent_page_id=crawled.parent_page_id,
                depth=crawled.depth,
            ),
        )

    logger.info(
        "notion_crawl_completed pages=%s databases=%s blocks=%s skipped_visited_pages=%s "
        "skipped_visited_databases=%s skipped_due_to_page_limit=%s page_errors=%s "
        "crawled_page_ids=%s",
        stats.pages_crawled,
        stats.databases_crawled,
        stats.blocks_processed,
        stats.skipped_visited_pages,
        stats.skipped_visited_databases,
        stats.skipped_due_to_page_limit,
        stats.page_errors,
        stats.crawled_page_ids,
    )
    return docs, stats
