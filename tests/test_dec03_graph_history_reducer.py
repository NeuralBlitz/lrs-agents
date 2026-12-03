from lrs.core.lens import ToolLens, ExecutionResult
from lrs.integration.langgraph import create_lrs_agent


class Lens(ToolLens):
    def get(self, state):
        self.call_count += 1
        return ExecutionResult(True, "ok", None, 0.1)

    def set(self, state, observation):
        return state


def test_history_is_not_duplicated_by_sequential_graph_nodes():
    tools = [Lens("a", {}, {}), Lens("b", {}, {})]
    agent = create_lrs_agent(None, tools)
    result = agent.invoke({"messages": [{"role": "user", "content": "test"}]})
    assert len(result["messages"]) == 1
    assert len(result["tool_history"]) == sum(t.call_count for t in tools)
