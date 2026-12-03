import pytest
from lrs.core.registry import ToolRegistry
from lrs.integration.langgraph import LRSGraphBuilder


def test_decision_gate_enforces_budget():
    builder = LRSGraphBuilder(None, ToolRegistry())
    state = builder._initialize_state({"max_iterations": 1})
    state["tool_history"] = [{"success": False}]
    assert builder._decision_gate(state) == "fail"
    with pytest.raises(ValueError):
        builder._initialize_state({"max_iterations": 0})
