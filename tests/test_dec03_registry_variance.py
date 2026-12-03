import pytest
from lrs.core.registry import ToolRegistry


def test_population_variance_and_invalid_update():
    registry = ToolRegistry()
    for error in (0.0, 1.0, 0.0, 1.0):
        registry.update_statistics("tool", True, error)
    assert registry.get_statistics("tool")["error_variance"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        registry.update_statistics("tool", True, float("nan"))
    assert registry.get_statistics("tool")["call_count"] == 4
