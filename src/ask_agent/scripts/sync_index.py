from ask_agent.knowledge.indexing import index_manager


def main() -> None:
    result = index_manager.sync_and_index(full_reindex=False)
    print(
        "sync_completed",
        {
            "is_reindexed": result.is_reindexed,
            "feature_docs_count": result.feature_docs_count,
            "notion_docs_count": result.notion_docs_count,
            "changed_docs_count": result.changed_docs_count,
        },
    )


if __name__ == "__main__":
    main()
