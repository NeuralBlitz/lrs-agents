from types import SimpleNamespace
from lrs.integration.openai_assistants import OpenAIAssistantPolicyGenerator

def test_lens_registry_description():
    generator = object.__new__(OpenAIAssistantPolicyGenerator)
    def get(state):
        assert "fetch: Fetch data" in state["query"]
        return SimpleNamespace(success=True, value={"proposals": []})
    generator.lens = SimpleNamespace(get=get)
    assert generator.generate_proposals({}, 0.5, {"fetch": SimpleNamespace(description="Fetch data")}) == []
