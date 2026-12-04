from lrs.core.registry import ToolRegistry
from lrs.integration.langgraph import LRSGraphBuilder


def test_initialize_preserves_caller_context_and_preferences():
    builder = LRSGraphBuilder(None, ToolRegistry())
    state = builder._initialize_state({
        "belief_state": {"task": "warehouse", "incoming_messages": ["hello"]},
        "preferences": {"success": 7},
    })
    assert state["belief_state"]["task"] == "warehouse"
    assert state["belief_state"]["incoming_messages"] == ["hello"]
    assert state["preferences"] == {"success": 7}
    state["preferences"]["success"] = 8
    assert builder.preferences["success"] == 2
