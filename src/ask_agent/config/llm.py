from langchain_openai import ChatOpenAI

from ask_agent.config.settings import settings


_llm: ChatOpenAI | None = None


def get_llm() -> ChatOpenAI:
    global _llm
    if _llm is not None:
        return _llm
    if not settings.openai_api_key.strip():
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to wc-ai-agent/.env.")

    _llm = ChatOpenAI(
        model=settings.openai_model,
        temperature=0.2,
        api_key=settings.openai_api_key,
    )
    return _llm
