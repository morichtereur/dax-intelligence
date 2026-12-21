import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.provider import PROVIDERS, BedrockProvider, get_provider  # noqa: E402
from app.tokens import tokenize  # noqa: E402


class FakeBedrock:
    def converse(self, **kwargs):
        self.kwargs = kwargs
        return {
            "output": {"message": {"content": [{"reasoningContent": {}}, {"text": "Answer (SAP, p.5)"}]}},
            "usage": {"inputTokens": 1200, "outputTokens": 40},
        }


def test_bedrock_maps_the_converse_api_to_the_shared_contract():
    client = FakeBedrock()
    result = BedrockProvider(client).complete(
        system="rules", user="question", model="eu.anthropic.claude-sonnet-5-5", max_tokens=1500)

    assert result.text == "Answer (SAP, p.5)"
    assert result.usage == {"input_tokens": 1200, "output_tokens": 40}
    assert client.kwargs["modelId"] == "eu.anthropic.claude-sonnet-5-5"
    assert client.kwargs["system"] == [{"text": "rules"}]
    assert client.kwargs["messages"] == [{"role": "user", "content": [{"text": "question"}]}]


def test_unknown_provider_fails_loudly():
    assert set(PROVIDERS) == {"anthropic", "bedrock"}
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        get_provider("bedrok")


def test_tokenizer_drops_punctuation_but_keeps_figures_whole():
    assert tokenize("a dividend, of €1.90.") == ["a", "dividend", "of", "1.90"]
    assert tokenize("EBIT: 6,103 million") == ["ebit", "6,103", "million"]
