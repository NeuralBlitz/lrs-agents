from lrs.core.lens import ToolLens, ExecutionResult
from lrs.core.registry import ToolRegistry
from lrs.integration.langgraph import LRSGraphBuilder


class Lens(ToolLens):
    def get(self, state):
        return ExecutionResult(False, None, "failure", 0.9)

    def set(self, state, observation):
        return state


def test_execution_updates_registry_statistics():
    registry = ToolRegistry()
    tool = Lens("one", {}, {})
    registry.register(tool)
    builder = LRSGraphBuilder(None, registry)
    state = builder._initialize_state({})
    state["selected_policy"] = [tool]
    builder._execute_tool(state)
    stats = registry.get_statistics("one")
    assert stats["call_count"] == stats["failure_count"] == 1
    assert stats["avg_prediction_error"] == 0.9
