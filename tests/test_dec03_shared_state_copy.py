from lrs.multi_agent.shared_state import SharedWorldState


def test_nested_state_and_history_are_isolated():
    state = SharedWorldState()
    payload = {"items": [1]}
    state.update("a", payload)
    payload["items"].append(2)
    state.get_agent_state("a")["items"].append(3)
    state.get_all_states()["a"]["items"].append(4)
    state.get_history()[0]["updates"]["items"].append(5)
    assert state.get_agent_state("a")["items"] == [1]
    assert state.get_history()[0]["updates"]["items"] == [1]
