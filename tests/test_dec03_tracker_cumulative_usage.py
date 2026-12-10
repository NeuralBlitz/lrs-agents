from lrs.monitoring.tracker import LRSStateTracker

def test_cumulative_tool_history_not_double_counted():
    tracker = LRSStateTracker()
    entry = {"tool": "fetch", "success": True}
    tracker.track_state({"tool_history": [entry]})
    tracker.track_state({"tool_history": [entry, entry]})
    assert tracker.get_tool_usage_stats()["fetch"]["calls"] == 2
