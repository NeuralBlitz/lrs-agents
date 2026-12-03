import pytest
from lrs.multi_agent.coordinator import MultiAgentCoordinator


class Done:
    def invoke(self, state):
        return {"belief_state": {"completed": True}}


def test_completed_agents_stop_first_round():
    c = MultiAgentCoordinator()
    c.register_agent("a", Done())
    c.register_agent("b", Done())
    assert c.run("task", max_rounds=4)["total_rounds"] == 1


def test_invalid_rounds_and_schedule():
    c = MultiAgentCoordinator()
    c.register_agent("a", Done())
    for kwargs in ({"max_rounds": 0}, {"turn_order": []}, {"turn_order": ["a", "a"]}):
        with pytest.raises(ValueError):
            c.run("task", **kwargs)
