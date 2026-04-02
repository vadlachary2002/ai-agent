# WhiteCarrot ASK Agent (V1)

Single-loop ASK agent using LangGraph and LlamaIndex.

## What this service does

- Ingests knowledge from backend `feature.md` files and Notion pages.
- Builds a local vector index with incremental sync metadata.
- Runs a single-loop ASK graph with retrieval and guardrails.
- Returns HTML-formatted responses with citations and suggestions.

## Project layout

```txt
src/ask_agent/
  api/              # FastAPI app
  config/           # environment + LLM config
  knowledge/        # loaders, sync/index, retrieval, citations
  primary/          # graph, nodes, routes, prompts, tools
  shared/           # typed state + constants
```

## Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -U "langgraph-cli[inmem]"
python -m pip install -e .
```

Copy `.env.example` to `.env` and fill required values.

### Notion indexing options

You can ingest Notion content in either way:

- `NOTION_PAGE_IDS` (comma-separated page IDs)
- `NOTION_ROOT_PAGE_ID` (single root page ID or full Notion page URL; crawler pulls all subpages)

If both are set, `NOTION_PAGE_IDS` is used.

## Run locally

```bash
uvicorn ask_agent.api.app:app --app-dir src --host 0.0.0.0 --port 8091 --reload
```

## Manual full reindex

```bash
curl -X POST "http://localhost:8091/sync?full_reindex=true"
```

## Verify retrieval + ask endpoint

```bash
curl -X POST "http://localhost:8091/ask" \
  -H "Content-Type: application/json" \
  -d '{"message":"How do I add a new job?"}'
```
