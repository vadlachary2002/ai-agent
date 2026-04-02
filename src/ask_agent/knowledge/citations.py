from ask_agent.shared.agent_state import ICitation, IRetrievedChunk


def build_citations(chunks: list[IRetrievedChunk]) -> list[ICitation]:
    unique: dict[str, ICitation] = {}
    for chunk in chunks:
        if chunk.get("source_type") != "notion":
            continue
        url = chunk.get("url", "")
        if not url:
            continue
        if url in unique:
            continue
        unique[url] = {
            "title": chunk.get("title", "Untitled source"),
            "url": url,
            "source_type": chunk.get("source_type", "unknown"),
        }
    return list(unique.values())
