import pytest
from lrs.integration.openai_assistants import OpenAIAssistantLens


def test_adaptive_temperature_is_bounded():
    lens = OpenAIAssistantLens(None, "assistant", thread_id="thread")
    assert lens._adapt_temperature(0) == 2
    assert lens._adapt_temperature(1) < 1
    with pytest.raises(ValueError):
        lens._adapt_temperature(float("nan"))
