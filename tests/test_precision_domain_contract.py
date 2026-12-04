import pytest
from lrs.core.precision import PrecisionParameters

@pytest.mark.parametrize("kwargs", [{"alpha": 0}, {"beta": -1}, {"alpha": float("nan")}, {"loss_learning_rate": -1}, {"adaptation_threshold": 2}])
def test_invalid_prior_rejected(kwargs):
    with pytest.raises(ValueError):
        PrecisionParameters(**kwargs)

@pytest.mark.parametrize("error", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_update_is_nonmutating(error):
    p = PrecisionParameters()
    before = p.get_all()
    with pytest.raises(ValueError):
        p.update(error)
    assert p.get_all() == before
