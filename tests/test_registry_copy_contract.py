from types import SimpleNamespace
from lrs.core.registry import ToolRegistry

def test_alternatives_are_not_shared():
    registry = ToolRegistry()
    tool = SimpleNamespace(name="primary")
    values = ["fallback"]
    registry.register(tool, values)
    values.append("unexpected")
    registry.find_alternatives("primary").clear()
    assert registry.find_alternatives("primary") == ["fallback"]
    registry.register(tool, [])
    assert registry.find_alternatives("primary") == []

def test_statistics_are_not_shared():
    registry = ToolRegistry()
    registry.register(SimpleNamespace(name="primary"))
    registry.get_statistics("primary")["call_count"] = 100
    assert registry.get_statistics("primary")["call_count"] == 0
