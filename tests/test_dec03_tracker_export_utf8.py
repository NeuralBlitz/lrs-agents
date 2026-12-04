import json
from lrs.monitoring.tracker import LRSStateTracker

def test_history_export(tmp_path):
    tracker = LRSStateTracker()
    tracker.track_state({"belief_state": {"text": "café"}})
    path = tmp_path / "history.json"
    tracker.export_history(str(path))
    assert json.loads(path.read_text(encoding="utf-8"))["snapshots"][0]["belief_state"]["text"] == "café"
