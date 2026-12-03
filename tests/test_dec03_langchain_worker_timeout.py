from concurrent.futures import ThreadPoolExecutor
from lrs.integration.langchain_adapter import LangChainToolLens


class Tool:
    name = "echo"

    def run(self, **kwargs):
        return kwargs["value"]


def test_tool_invocation_from_worker_thread():
    lens = LangChainToolLens(Tool(), timeout=0.5)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(lens.get, {"value": "ok"}).result(timeout=2)
    assert result.success
    assert result.value == "ok"
