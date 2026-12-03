from unittest.mock import patch
from lrs.integration.langgraph import create_lrs_agent

def test_factory_forwards_configuration():
    with patch("lrs.integration.langgraph.LRSGraphBuilder") as builder:
        create_lrs_agent(None, [], use_llm_proposals=False)
        assert builder.call_args.kwargs["use_llm_proposals"] is False
