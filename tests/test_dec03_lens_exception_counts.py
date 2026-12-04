import pytest
from lrs.core.lens import ToolLens, ExecutionResult


class Lens(ToolLens):
    def __init__(self, fail=False):
        super().__init__("tool", {}, {})
        self.fail = fail

    def get(self, state):
        if self.fail:
            raise RuntimeError("tool failed")
        return ExecutionResult(True, 1, None, 0.1)

    def set(self, state, observation):
        return state


@pytest.mark.parametrize("left,right", [(True, False), (False, True)])
def test_pipeline_counts_raised_errors(left, right):
    pipeline = Lens(left) >> Lens(right)
    with pytest.raises(RuntimeError):
        pipeline.get({})
    assert pipeline.call_count == pipeline.failure_count == 1
