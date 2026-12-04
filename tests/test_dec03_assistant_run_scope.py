from types import SimpleNamespace as NS
from unittest.mock import Mock
from lrs.integration.openai_assistants import OpenAIAssistantLens


def test_read_only_text_from_current_run():
    client = Mock()
    threads = client.beta.threads
    threads.runs.retrieve.return_value = NS(status="completed")
    threads.messages.list.return_value = NS(data=[
        NS(role="assistant", run_id="older", content=[]),
        NS(role="assistant", run_id="current", content=[
            NS(type="image_file"), NS(type="text", text=NS(value="result"))
        ]),
    ])
    lens = OpenAIAssistantLens(client, "assistant", thread_id="thread")
    assert lens._wait_for_completion("current") == "result"
    assert threads.messages.list.call_args.kwargs["run_id"] == "current"
