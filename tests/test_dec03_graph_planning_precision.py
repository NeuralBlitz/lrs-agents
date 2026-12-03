from unittest.mock import patch
from lrs.core.lens import ToolLens
from lrs.core.registry import ToolRegistry
from lrs.integration.langgraph import LRSGraphBuilder


class Lens(ToolLens):
    def get(self, state):
        raise NotImplementedError

    def set(self, state, observation):
        return state


def test_scoring_receives_live_planning_precision():
    builder = LRSGraphBuilder(None, ToolRegistry())
    state = {"candidate_policies": [[Lens("one", {}, {})]],
             "precision": {"planning": 0.27}}
    with patch("lrs.integration.langgraph.calculate_expected_free_energy", return_value=1.0) as score:
        builder._evaluate_free_energy(state)
    assert score.call_args.kwargs["precision"] == 0.27
