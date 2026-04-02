from __future__ import annotations

from types import SimpleNamespace

from ask_agent.knowledge import loaders


class _FakeBlocksChildrenApi:
    def __init__(self, responses: dict[tuple[str, str | None], dict]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, str | None]] = []

    def list(self, *, block_id: str, start_cursor: str | None = None) -> dict:
        self.calls.append((block_id, start_cursor))
        return self._responses[(block_id, start_cursor)]


class _FakeDatabasesApi:
    def __init__(self, responses: dict[tuple[str, str | None], dict]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, str | None]] = []

    def query(
        self,
        *,
        database_id: str,
        start_cursor: str | None = None,
        page_size: int = 100,
    ) -> dict:
        del page_size
        self.calls.append((database_id, start_cursor))
        return self._responses[(database_id, start_cursor)]


class _FakePagesApi:
    def __init__(self, pages: dict[str, dict]) -> None:
        self._pages = pages
        self.calls: list[str] = []

    def retrieve(self, *, page_id: str) -> dict:
        self.calls.append(page_id)
        return self._pages[page_id]


class _FakeNotionClient:
    def __init__(
        self,
        *,
        page_payloads: dict[str, dict],
        block_children_responses: dict[tuple[str, str | None], dict],
        database_query_responses: dict[tuple[str, str | None], dict],
    ) -> None:
        self.blocks = SimpleNamespace(
            children=_FakeBlocksChildrenApi(block_children_responses),
        )
        self.databases = _FakeDatabasesApi(database_query_responses)
        self.pages = _FakePagesApi(page_payloads)


def test_list_block_children_paginated_collects_all_pages() -> None:
    client = _FakeNotionClient(
        page_payloads={},
        block_children_responses={
            ("root", None): {
                "results": [{"id": "a"}, {"id": "b"}],
                "has_more": True,
                "next_cursor": "cursor-1",
            },
            ("root", "cursor-1"): {
                "results": [{"id": "c"}],
                "has_more": False,
                "next_cursor": None,
            },
        },
        database_query_responses={},
    )

    blocks = loaders.list_block_children_paginated(client, "root")

    assert [item["id"] for item in blocks] == ["a", "b", "c"]
    assert client.blocks.children.calls == [("root", None), ("root", "cursor-1")]


def test_crawl_notion_tree_traverses_child_page_and_database_pages() -> None:
    client = _FakeNotionClient(
        page_payloads={
            "root-page": {
                "id": "root-page",
                "url": "https://notion.so/root",
                "last_edited_time": "2026-01-01T00:00:00.000Z",
                "properties": {},
            },
            "sub-page": {
                "id": "sub-page",
                "url": "https://notion.so/sub",
                "last_edited_time": "2026-01-01T00:00:00.000Z",
                "properties": {},
            },
            "db-page": {
                "id": "db-page",
                "url": "https://notion.so/db-page",
                "last_edited_time": "2026-01-01T00:00:00.000Z",
                "properties": {},
            },
        },
        block_children_responses={
            ("root-page", None): {
                "results": [
                    {"id": "sub-page", "type": "child_page", "has_children": False},
                    {"id": "db-1", "type": "child_database", "has_children": False},
                ],
                "has_more": False,
                "next_cursor": None,
            },
            ("sub-page", None): {
                "results": [],
                "has_more": False,
                "next_cursor": None,
            },
            ("db-page", None): {
                "results": [],
                "has_more": False,
                "next_cursor": None,
            },
        },
        database_query_responses={
            ("db-1", None): {
                "results": [{"id": "db-page"}],
                "has_more": False,
                "next_cursor": None,
            },
        },
    )
    stats = loaders.NotionCrawlStats()

    crawled = loaders.crawl_notion_tree(
        client,
        "root-page",
        visited_page_ids=set(),
        visited_database_ids=set(),
        stats=stats,
    )

    crawled_page_ids = [item.page_id for item in crawled]
    assert crawled_page_ids == ["root-page", "sub-page", "db-page"]
    assert stats.pages_crawled == 3
    assert stats.databases_crawled == 1
    assert client.databases.calls == [("db-1", None)]


def test_load_notion_documents_extracts_nested_blocks_and_parent_depth(monkeypatch) -> None:
    monkeypatch.setattr(loaders.settings, "notion_api_key", "test-key")
    monkeypatch.setattr(loaders.settings, "notion_root_page_id", "root-page")
    monkeypatch.setattr(loaders.settings, "notion_page_ids", "")

    fake_client = _FakeNotionClient(
        page_payloads={
            "root-page": {
                "id": "root-page",
                "url": "https://notion.so/root-page",
                "last_edited_time": "2026-01-02T00:00:00.000Z",
                "properties": {
                    "Name": {
                        "type": "title",
                        "title": [{"plain_text": "Root Page"}],
                    },
                },
            },
            "child-page": {
                "id": "child-page",
                "url": "https://notion.so/child-page",
                "last_edited_time": "2026-01-02T00:00:00.000Z",
                "properties": {
                    "Name": {
                        "type": "title",
                        "title": [{"plain_text": "Child Page"}],
                    },
                },
            },
        },
        block_children_responses={
            ("root-page", None): {
                "results": [
                    {
                        "id": "toggle-1",
                        "type": "toggle",
                        "has_children": True,
                        "toggle": {"rich_text": [{"plain_text": "Parent line"}]},
                    },
                    {"id": "child-page", "type": "child_page", "has_children": False},
                ],
                "has_more": False,
                "next_cursor": None,
            },
            ("toggle-1", None): {
                "results": [
                    {
                        "id": "nested-line",
                        "type": "paragraph",
                        "has_children": False,
                        "paragraph": {"rich_text": [{"plain_text": "Nested line"}]},
                    },
                ],
                "has_more": False,
                "next_cursor": None,
            },
            ("child-page", None): {
                "results": [
                    {
                        "id": "child-line",
                        "type": "paragraph",
                        "has_children": False,
                        "paragraph": {"rich_text": [{"plain_text": "Child text"}]},
                    },
                ],
                "has_more": False,
                "next_cursor": None,
            },
        },
        database_query_responses={},
    )
    monkeypatch.setattr(loaders, "Client", lambda auth: fake_client)

    docs, stats = loaders.load_notion_documents(previous_state={})

    root_doc = next(item for item in docs if item.page_id == "root-page")
    child_doc = next(item for item in docs if item.page_id == "child-page")

    assert "Parent line" in root_doc.text
    assert "Nested line" in root_doc.text
    assert child_doc.parent_page_id == "root-page"
    assert child_doc.depth == 1
    assert stats.blocks_processed >= 3


def test_load_notion_documents_uses_cached_text_for_unchanged_pages(monkeypatch) -> None:
    monkeypatch.setattr(loaders.settings, "notion_api_key", "test-key")
    monkeypatch.setattr(loaders.settings, "notion_root_page_id", "root-page")
    monkeypatch.setattr(loaders.settings, "notion_page_ids", "")

    fake_client = _FakeNotionClient(
        page_payloads={
            "root-page": {
                "id": "root-page",
                "url": "https://notion.so/root-page",
                "last_edited_time": "2026-01-02T00:00:00.000Z",
                "properties": {},
            },
        },
        block_children_responses={
            ("root-page", None): {
                "results": [],
                "has_more": False,
                "next_cursor": None,
            },
        },
        database_query_responses={},
    )
    monkeypatch.setattr(loaders, "Client", lambda auth: fake_client)

    previous_state = {
        "notion::root-page": {
            "last_edited_time": "2026-01-02T00:00:00.000Z",
            "text": "cached text",
            "content_hash": "cached-hash",
            "title": "cached title",
            "url": "https://cached.example",
        },
    }

    docs, _ = loaders.load_notion_documents(previous_state=previous_state)

    assert len(docs) == 1
    assert docs[0].text == "cached text"
    assert docs[0].content_hash == "cached-hash"
    assert docs[0].title == "cached title"
