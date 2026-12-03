from unittest.mock import Mock, patch
from lrs.integration.langgraph import create_monitored_lrs_agent
from lrs.monitoring.tracker import LRSStateTracker


def test_monitored_agent_captures_result():
    agent = Mock()
    agent.invoke.return_value = {"precision": {"execution": 0.8}}
    tracker = LRSStateTracker()
    with patch("lrs.integration.langgraph.create_lrs_agent", return_value=agent):
        monitored = create_monitored_lrs_agent(None, [], tracker)
    assert monitored.invoke({})["precision"]["execution"] == 0.8
    assert tracker.get_precision_trajectory() == [0.8]
