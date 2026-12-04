import pytest
from lrs.monitoring.tracker import LRSStateTracker

def test_invalid_history_windows():
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            LRSStateTracker(value)
    tracker = LRSStateTracker(1)
    tracker.track_state({})
    tracker.track_state({})
    assert len(tracker.history) == 1
