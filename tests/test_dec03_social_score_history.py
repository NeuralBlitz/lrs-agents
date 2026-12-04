from types import SimpleNamespace
from lrs.multi_agent.multi_agent_free_energy import calculate_total_free_energy

def test_history_changes_multi_agent_score():
    policy = [SimpleNamespace(name="fetch")]
    args = (policy, {}, {"success": 5, "error": -5}, {})
    assert calculate_total_free_energy(*args, historical_stats={"fetch": {"success_rate": 1}}) < calculate_total_free_energy(*args, historical_stats={"fetch": {"success_rate": 0}})
