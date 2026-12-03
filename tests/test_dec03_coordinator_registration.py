import pytest
from lrs.multi_agent.coordinator import MultiAgentCoordinator


def test_registration_does_not_overwrite_identity():
    coordinator = MultiAgentCoordinator()
    first = object()
    coordinator.register_agent("a", first)
    for name in ("a", "coordinator", "", " "):
        with pytest.raises(ValueError):
            coordinator.register_agent(name, object())
    assert coordinator.agents == {"a": first}
