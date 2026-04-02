from langgraph.graph import END, START, StateGraph

from ask_agent.primary.nodes import (
    fallback_node,
    grounded_answer_node,
    guardrail_node,
    planner_node,
    retrieve_context_node,
)
from ask_agent.primary.routes import route_after_planner, route_after_retrieval
from ask_agent.shared.agent_state import AgentState
from ask_agent.shared.constants import NodeNames

builder = StateGraph(AgentState)

builder.add_node(NodeNames.PLANNER, planner_node)
builder.add_node(NodeNames.RETRIEVE_CONTEXT, retrieve_context_node)
builder.add_node(NodeNames.GROUNDED_ANSWER, grounded_answer_node)
builder.add_node(NodeNames.GUARDRAIL, guardrail_node)
builder.add_node(NodeNames.FALLBACK, fallback_node)

builder.add_edge(START, NodeNames.PLANNER)
builder.add_conditional_edges(
    NodeNames.PLANNER,
    route_after_planner,
    {
        NodeNames.RETRIEVE_CONTEXT: NodeNames.RETRIEVE_CONTEXT,
        NodeNames.FALLBACK: NodeNames.FALLBACK,
    },
)

builder.add_conditional_edges(
    NodeNames.RETRIEVE_CONTEXT,
    route_after_retrieval,
    {
        NodeNames.GROUNDED_ANSWER: NodeNames.GROUNDED_ANSWER,
        NodeNames.FALLBACK: NodeNames.FALLBACK,
    },
)
builder.add_edge(NodeNames.GROUNDED_ANSWER, NodeNames.GUARDRAIL)
builder.add_edge(NodeNames.GUARDRAIL, END)
builder.add_edge(NodeNames.FALLBACK, END)

graph = builder.compile()
