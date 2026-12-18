import pytest
from lrs.monitoring.tracker import LRSStateTracker

def test_nested_state_isolated():
    tracker = LRSStateTracker()
    state = {"belief_state": {"nested": {"value": 1}}, "tool_history": [{"tool": "read", "data": {"value": 1}}]}
    tracker.track_state(state)
    state["belief_state"]["nested"]["value"] = 2
    state["tool_history"][0]["data"]["value"] = 2
    snapshot = tracker.get_current_state()
    assert snapshot.belief_state["nested"]["value"] == 1
    assert snapshot.tool_history[0]["data"]["value"] == 1
    snapshot.belief_state["nested"]["value"] = 3
    assert tracker.get_current_state().belief_state["nested"]["value"] == 1

def test_invalid_history_size():
    with pytest.raises(ValueError):
        LRSStateTracker(0)
