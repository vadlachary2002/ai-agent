from ask_agent.config.settings import settings
from ask_agent.knowledge.indexing import index_manager
from ask_agent.shared.agent_state import IRetrievedChunk


def retrieve_chunks(query: str) -> list[IRetrievedChunk]:
    index = index_manager.get_index()
    retriever = index.as_retriever(similarity_top_k=settings.max_retrieved_chunks)
    nodes = retriever.retrieve(query)

    results: list[IRetrievedChunk] = []
    for node_with_score in nodes:
        metadata = node_with_score.metadata
        results.append(
            {
                "text": node_with_score.text,
                "score": float(node_with_score.score or 0),
                "source_type": str(metadata.get("source_type", "unknown")),
                "title": str(metadata.get("title", "Untitled source")),
                "url": str(metadata.get("url", "")),
                "feature_key": str(metadata.get("feature_key", "")),
            },
        )
    return results
