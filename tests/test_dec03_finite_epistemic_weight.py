import pytest
from types import SimpleNamespace
from lrs.core.free_energy import calculate_expected_free_energy

@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf")])
def test_invalid_weight(weight):
    with pytest.raises(ValueError):
        calculate_expected_free_energy([SimpleNamespace(name="tool")], epistemic_weight=weight)
