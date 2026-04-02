from ask_agent.shared.agent_state import ICitation, IRetrievedChunk


def planner_prompt(user_message: str) -> str:
    return (
        "You are the ASK mode planner for WhiteCarrot ATS assistant.\n"
        "Decide whether to retrieve knowledge or fallback.\n"
        "Use RetrieveKnowledgeTool for product/feature questions.\n"
        "Use FallbackTool only for unrelated or unsupported requests.\n\n"
        f"User message:\n{user_message}"
    )


def grounded_answer_prompt(
    user_message: str,
    chunks: list[IRetrievedChunk],
) -> str:
    context_blocks = []
    for index, chunk in enumerate(chunks, start=1):
        source_type = chunk["source_type"]
        source_url = chunk["url"] if source_type == "notion" else ""
        context_blocks.append(
            f"[{index}] title={chunk['title']} source={source_type} url={source_url}\n"
            f"{chunk['text']}"
        )

    context_text = "\n\n".join(context_blocks)
    return (
        "You are WhiteCarrot ATS ASK mode assistant.\n"
        "Answer ONLY from provided context.\n"
        "If context is insufficient, say exactly: I don't know based on the available context.\n"
        "Return HTML only using tags: <p>, <ol>, <ul>, <li>, <b>, <a>.\n"
        "When sharing actionable steps, include source links using <a href='...'>text</a>.\n"
        "Citations must use Notion URLs only. Do not cite internal feature.md/repo links.\n"
        "Do not include markdown.\n\n"
        f"User question:\n{user_message}\n\n"
        f"Retrieved context:\n{context_text}"
    )


def fallback_html(citations: list[ICitation]) -> str:
    if citations:
        first = citations[0]
        return (
            "<p>I don't know based on the available context.</p>"
            f"<p>You can review <a href=\"{first['url']}\" target=\"_blank\">{first['title']}</a>.</p>"
        )
    return "<p>I don't know based on the available context.</p>"
