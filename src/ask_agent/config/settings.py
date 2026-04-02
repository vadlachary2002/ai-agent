from pathlib import Path
import re
from typing import Final

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_embed_model: str = Field(
        default="text-embedding-3-small",
        alias="OPENAI_EMBED_MODEL",
    )
    feature_docs_dir: str = Field(
        default="../candidate_flow_be/features",
        alias="FEATURE_DOCS_DIR",
    )
    notion_page_ids: str = Field(default="", alias="NOTION_PAGE_IDS")
    notion_root_page_id: str = Field(default="", alias="NOTION_ROOT_PAGE_ID")
    notion_api_key: str = Field(default="", alias="NOTION_API_KEY")
    notion_request_delay_ms: int = Field(default=0, alias="NOTION_REQUEST_DELAY_MS")
    notion_retry_attempts: int = Field(default=3, alias="NOTION_RETRY_ATTEMPTS")
    notion_retry_backoff_ms: int = Field(default=250, alias="NOTION_RETRY_BACKOFF_MS")
    notion_max_pages_to_crawl: int = Field(default=3, alias="NOTION_MAX_PAGES_TO_CRAWL")
    index_persist_dir: str = Field(default=".index", alias="INDEX_PERSIST_DIR")
    sync_state_path: str = Field(default=".index/sync_state.json", alias="SYNC_STATE_PATH")
    max_retrieved_chunks: int = Field(default=6, alias="MAX_RETRIEVED_CHUNKS")

    @property
    def notion_page_id_list(self) -> list[str]:
        if not self.notion_page_ids.strip():
            return []
        return [item.strip() for item in self.notion_page_ids.split(",") if item.strip()]

    @property
    def notion_root_page_id_value(self) -> str:
        value = self.notion_root_page_id.strip()
        if not value:
            return ""
        # Supports raw page id or full Notion URL.
        candidate = value.rstrip("/").split("-")[-1]
        match = re.search(r"([0-9a-fA-F]{32})", candidate)
        if match:
            return match.group(1)
        return value

    def resolve_path(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return (Path(__file__).resolve().parents[3] / path).resolve()

    @property
    def feature_docs_path(self) -> Path:
        return self.resolve_path(self.feature_docs_dir)

    @property
    def index_persist_path(self) -> Path:
        return self.resolve_path(self.index_persist_dir)

    @property
    def sync_state_file_path(self) -> Path:
        return self.resolve_path(self.sync_state_path)


settings: Final[Settings] = Settings()
