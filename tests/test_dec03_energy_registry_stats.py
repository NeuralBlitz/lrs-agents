from lrs.core.free_energy import calculate_epistemic_value, calculate_pragmatic_value
from lrs.core.lens import ToolLens
from lrs.core.registry import ToolRegistry


class Lens(ToolLens):
    def get(self, state):
        raise NotImplementedError

    def set(self, state, observation):
        return state


def test_registry_observations_affect_policy_scores():
    registry = ToolRegistry()
    tool = Lens("one", {}, {})
    registry.register(tool)
    before = calculate_epistemic_value([tool], registry)
    registry.update_statistics("one", True, 0.1)
    assert calculate_epistemic_value([tool], registry) < before
    assert calculate_pragmatic_value([tool], {}, registry) > 0
