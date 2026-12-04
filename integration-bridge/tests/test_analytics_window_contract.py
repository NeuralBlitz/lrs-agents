from datetime import datetime, timedelta
import pytest
from opencode_lrs_bridge.utils.analytics import AnalyticsEvent, EventAggregator

@pytest.mark.asyncio
async def test_window_rate_and_empty_reset():
    agg = EventAggregator(window_size_minutes=5)
    agg.events.append(AnalyticsEvent(datetime.utcnow(), "request", "test", status="error"))
    await agg._aggregate_events()
    assert agg.get_metrics()["events_per_minute"] == 0.2
    assert agg.get_metrics()["error_rate"] == 1
    agg.events[0].timestamp -= timedelta(minutes=6)
    await agg._aggregate_events()
    assert agg.get_metrics()["total_events"] == 0
    assert agg.get_metrics()["events_per_minute"] == 0
    assert agg.get_metrics()["error_rate"] == 0

def test_invalid_window():
    with pytest.raises(ValueError):
        EventAggregator(0)
