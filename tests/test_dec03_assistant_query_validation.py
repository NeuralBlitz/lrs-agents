from unittest.mock import Mock
from lrs.integration.openai_assistants import OpenAIAssistantLens


def test_invalid_query_does_not_call_api():
    client = Mock()
    lens = OpenAIAssistantLens(client, 'assistant', thread_id='thread')
    assert not lens.get({'query': ''}).success
    client.beta.threads.messages.create.assert_not_called()
