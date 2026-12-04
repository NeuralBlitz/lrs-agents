from lrs.core.lens import ToolLens
from lrs.core.registry import ToolRegistry
from lrs.integration.langgraph import LRSGraphBuilder


class Lens(ToolLens):
    def get(self, state):
        raise NotImplementedError

    def set(self, state, observation):
        return state


def test_single_tool_and_candidate_limit():
    registry = ToolRegistry()
    registry.register(Lens("one", {}, {}))
    builder = LRSGraphBuilder(None, registry)
    assert [[t.name for t in p] for p in builder._generate_policy_candidates(3)] == [["one"]]
    for i in range(30):
        registry.register(Lens(str(i), {}, {}))
    assert len(builder._generate_policy_candidates(3)) == 256
