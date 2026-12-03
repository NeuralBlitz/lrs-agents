import json
from lrs.monitoring.structured_logging import LRSLogger


def test_sessions_are_unique_and_jsonl_is_utf8(tmp_path):
    path = tmp_path / "events.jsonl"
    first = LRSLogger("agent", str(path), console=False)
    second = LRSLogger("agent", str(path), console=False)
    try:
        assert first.session_id != second.session_id
        second.log_error("test", "caf\u00e9")
        assert json.loads(path.read_text(encoding="utf-8"))["data"]["message"] == "caf\u00e9"
    finally:
        for handler in list(second.logger.handlers):
            second.logger.removeHandler(handler)
            handler.close()
