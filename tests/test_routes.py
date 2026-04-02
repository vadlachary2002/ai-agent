from ask_agent.primary.routes import route_after_planner, route_after_retrieval
from ask_agent.shared.constants import Actions, NodeNames


def test_route_after_planner_retrieve() -> None:
    state = {"action": Actions.RETRIEVE}
    assert route_after_planner(state) == NodeNames.RETRIEVE_CONTEXT


def test_route_after_planner_fallback() -> None:
    state = {"action": Actions.FALLBACK}
    assert route_after_planner(state) == NodeNames.FALLBACK


def test_route_after_retrieval_to_answer() -> None:
    state = {"retrieved_chunks": [{"text": "data"}]}
    assert route_after_retrieval(state) == NodeNames.GROUNDED_ANSWER


def test_route_after_retrieval_to_fallback() -> None:
    state = {"retrieved_chunks": []}
    assert route_after_retrieval(state) == NodeNames.FALLBACK
