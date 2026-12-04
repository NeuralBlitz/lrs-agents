from lrs.integration.langgraph import LRSState

def test_energy_output_declared():
    assert "G_values" in LRSState.__annotations__
