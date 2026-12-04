import pytest
from lrs.core.free_energy import PolicyEvaluation, precision_weighted_selection

def evaluation(value):
    return PolicyEvaluation(0, 0, value, 0.5, {})

@pytest.mark.parametrize("kwargs", [{"precision": -1}, {"precision": float("nan")}, {"temperature": float("inf")}, {"temperature": 0}])
def test_invalid_selection_parameters(kwargs):
    with pytest.raises(ValueError):
        precision_weighted_selection([evaluation(1)], **kwargs)

def test_extreme_finite_values_do_not_overflow():
    values = [evaluation(-1e308), evaluation(1e308)]
    assert precision_weighted_selection(values, precision=0.5, temperature=1e-300) == 0
    assert precision_weighted_selection(values, precision=0) in (0, 1)

def test_nonfinite_energy_rejected():
    with pytest.raises(ValueError):
        precision_weighted_selection([evaluation(float("nan"))])
