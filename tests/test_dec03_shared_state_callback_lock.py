from threading import Thread
from lrs.multi_agent.shared_state import SharedWorldState


def test_subscriber_can_read_state_without_deadlock():
    state = SharedWorldState()
    observed = []
    state.subscribe("a", lambda aid, updates: observed.append(state.get_agent_state(aid)))
    worker = Thread(target=state.update, args=("a", {"value": 42}), daemon=True)
    worker.start()
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert observed[0]["value"] == 42
