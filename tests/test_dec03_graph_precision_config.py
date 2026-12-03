import pytest
from lrs.core.precision import PrecisionParameters
from lrs.core.registry import ToolRegistry
from lrs.integration.langgraph import LRSGraphBuilder


def test_partial_precision_config_is_applied_and_isolated():
    params = PrecisionParameters(alpha=3, beta=1)
    graph = LRSGraphBuilder(None, ToolRegistry(), precision_config={"execution": params})
    assert graph.hp.execution == 0.75
    assert graph.hp.planning == 0.5
    params.alpha = 1
    assert graph.hp.execution == 0.75
    with pytest.raises(ValueError):
        LRSGraphBuilder(None, ToolRegistry(), precision_config={"unknown": params})
