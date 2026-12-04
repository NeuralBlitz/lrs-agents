import pytest
from lrs.integration.openai_assistants import OpenAIAssistantLens

@pytest.mark.parametrize("response", ['{"proposals": null}', '{"proposals": "bad"}', '[1]'])
def test_invalid_proposal_shapes(response):
    with pytest.raises(ValueError):
        OpenAIAssistantLens._parse_proposals(None, response)
