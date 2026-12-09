import pytest
from lrs.multi_agent.shared_state import SharedWorldState


def test_history_limit_boundaries():
    state = SharedWorldState()
    state.update("a", {"value": 1})
    state.update("a", {"value": 2})
    assert state.get_history(limit=0) == []
    assert len(state.get_history(limit=1)) == 1
    with pytest.raises(ValueError):
        state.get_history(limit=-1)
