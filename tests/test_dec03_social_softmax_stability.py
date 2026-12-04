import pytest
from lrs.multi_agent.multi_agent_free_energy import should_communicate_based_on_G

def test_extreme_energies():
    assert should_communicate_based_on_G(10000, 20000)
    assert not should_communicate_based_on_G(-10000, -20000)
    with pytest.raises(ValueError):
        should_communicate_based_on_G(float("nan"), 0)
