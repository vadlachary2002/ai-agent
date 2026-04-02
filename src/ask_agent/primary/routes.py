from langgraph.graph import END

from ask_agent.shared.agent_state import AgentState
from ask_agent.shared.constants import Actions, NodeNames


def route_after_planner(state: AgentState) -> str:
    action = state.get("action", Actions.RETRIEVE)
    if action == Actions.FALLBACK:
        return NodeNames.FALLBACK
    return NodeNames.RETRIEVE_CONTEXT


def route_after_retrieval(state: AgentState) -> str:
    if state.get("retrieved_chunks"):
        return NodeNames.GROUNDED_ANSWER
    return NodeNames.FALLBACK


def route_after_guardrail(state: AgentState) -> str:
    return NodeNames.FORMAT_HTML if state.get("is_fallback") is False else NodeNames.FALLBACK


def route_after_format(_: AgentState) -> str:
    return END
