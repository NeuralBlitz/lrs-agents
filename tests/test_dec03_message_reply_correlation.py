from lrs.multi_agent.communication import CommunicationLens
from lrs.multi_agent.shared_state import SharedWorldState


def test_reply_correlation_survives_delivery():
    state = SharedWorldState()
    sender = CommunicationLens("a", state)
    receiver = CommunicationLens("b", state)
    assert sender.get({"to_agent": "b", "message_type": "response",
                       "content": "done", "in_reply_to": "request-1"}).success
    messages = receiver.receive_messages()
    assert messages[0].in_reply_to == "request-1"
    assert receiver.receive_messages() == []
