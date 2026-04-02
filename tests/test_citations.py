from ask_agent.knowledge.citations import build_citations


def test_build_citations_deduplicates_by_url() -> None:
    chunks = [
        {
            "text": "A",
            "score": 0.9,
            "source_type": "notion",
            "title": "Guide A",
            "url": "https://notion.so/a",
            "feature_key": "jobs",
        },
        {
            "text": "B",
            "score": 0.8,
            "source_type": "notion",
            "title": "Guide A duplicate",
            "url": "https://notion.so/a",
            "feature_key": "jobs",
        },
        {
            "text": "C",
            "score": 0.7,
            "source_type": "feature_md",
            "title": "Feature Jobs",
            "url": "repo://candidate_flow_be/features/jobs/feature.md",
            "feature_key": "jobs",
        },
    ]

    citations = build_citations(chunks)

    assert len(citations) == 2
    assert citations[0]["url"] == "https://notion.so/a"
    assert citations[1]["source_type"] == "feature_md"
