from lrs.multi_agent.social_precision import SocialPrecisionTracker


def test_social_history_isolated_on_write_and_read():
    tracker = SocialPrecisionTracker("a")
    action = {"steps": ["fetch"]}
    tracker.update_social_precision("b", action, action)
    action["steps"].append("mutated")
    history = tracker.get_action_history("b")
    history[0]["observed"]["steps"].clear()
    assert tracker.predict_action("b", {}) == {"steps": ["fetch"]}
