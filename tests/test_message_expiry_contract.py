from datetime import datetime, timedelta, timezone
from lrs.neuralblitz_integration.messaging import Message

def test_aware_and_naive_expired_messages():
    aware = datetime.now(timezone(timedelta(hours=-6))) - timedelta(seconds=10)
    assert Message(timestamp=aware, ttl=5).is_expired()
    assert Message(timestamp=datetime.utcnow() - timedelta(seconds=10), ttl=5).is_expired()

def test_aware_roundtrip_and_zero_ttl():
    message = Message(timestamp=datetime.now(timezone.utc), ttl=60)
    assert not Message.from_dict(message.to_dict()).is_expired()
    assert Message(ttl=0).is_expired()
