import pytest
from types import SimpleNamespace
from lrs.core.free_energy import calculate_pragmatic_value

@pytest.mark.parametrize("key", ["success", "error", "step_cost"])
def test_nonfinite_reward(key):
    with pytest.raises(ValueError):
        calculate_pragmatic_value([SimpleNamespace(name="tool")], {key: float("nan")})
