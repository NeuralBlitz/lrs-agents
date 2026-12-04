import pytest
from lrs.multi_agent.multi_agent_free_energy import calculate_social_free_energy

def test_social_energy_validation():
    assert calculate_social_free_energy({"a": 0.5}, 2) == 1
    for p in (-1, 2, float("nan")):
        with pytest.raises(ValueError):
            calculate_social_free_energy({"a": p})
    with pytest.raises(ValueError):
        calculate_social_free_energy({}, -1)
