from lrs.multi_agent.social_precision import SocialPrecisionTracker


def test_social_update_returns_numeric_precision():
    tracker = SocialPrecisionTracker("a")
    value = tracker.update_social_precision("b", "fetch", "fetch")
    assert value > 0.5
    assert value == tracker.get_social_precision("b")
    assert tracker.get_action_history("b")[-1]["precision"] == value
