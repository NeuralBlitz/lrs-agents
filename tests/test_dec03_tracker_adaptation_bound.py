from lrs.monitoring.tracker import LRSStateTracker

def test_adaptation_records_are_bounded():
    tracker = LRSStateTracker(2)
    for count in range(6):
        tracker.track_state({"adaptation_count": count})
    assert len(tracker.get_adaptation_events()) == 2
    assert tracker.get_adaptation_events()[-1]["adaptation_number"] == 5
