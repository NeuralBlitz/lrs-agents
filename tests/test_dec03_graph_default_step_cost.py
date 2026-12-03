from lrs.integration.langgraph import LRSGraphBuilder
from lrs.core.registry import ToolRegistry

def test_default_step_cost():
    assert LRSGraphBuilder(None, ToolRegistry()).preferences["step_cost"] == -0.1
