import pytest
from types import SimpleNamespace
from lrs.core.free_energy import calculate_pragmatic_value

def test_nonfinite_success_probability():
    with pytest.raises(ValueError):
        calculate_pragmatic_value([SimpleNamespace(name="tool")], {}, historical_stats={"tool": {"success_rate": float("nan")}})
