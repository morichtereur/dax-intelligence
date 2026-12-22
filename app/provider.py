"""Model access behind one interface, so the provider is configuration.

The generation path here needs exactly one capability: a system prompt, a
user prompt, and text plus token counts back. That is the common
denominator across the Anthropic API, Bedrock, Vertex and OpenAI-compatible
endpoints, so it is the whole contract — anything wider would abstract over
differences this project does not actually use.

What is NOT abstracted, stated so the claim stays honest:

- `eval/eval_grounding.py`'s faithfulness judge uses tool calling with a
  provider-specific schema. Tool calling exists everywhere, but the schema
  does not port unchanged, so a second provider needs an adapter there.
- Token accounting assumes an `input_tokens`/`output_tokens` shape. Every
  major provider reports both; the field names differ.

Swapping the generation model between Anthropic, Bedrock and Databricks means setting
`LLM_PROVIDER` and `GENERATION_MODEL`. Another vendor means adding a class here, not
touching `app/llm.py`. The claim is bounded to the generation path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Completion:
    text: str
    usage: dict  # {"input_tokens": int, "output_tokens": int}


class Provider(Protocol):
    """The one capability this project asks of a model."""

    name: str

    def complete(self, *, system: str, user: str, model: str, max_tokens: int) -> Completion:
        ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str | None = None):
        import anthropic  # imported here so the module loads without the SDK

        self._client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))

    def complete(self, *, system: str, user: str, model: str, max_tokens: int) -> Completion:
        response = self._client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return Completion(
            text=response.content[0].text,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
        )


class BedrockProvider:
    """Claude, or any other chat model, on AWS Bedrock through the Converse API.

    Credentials come from the usual AWS chain, so no key is held here. Set
    GENERATION_MODEL to a Bedrock model or inference-profile id, for example
    eu.anthropic.claude-sonnet-5-5, which keeps inference inside the EU.
    """

    name = "bedrock"

    def __init__(self, client=None):
        if client is None:
            import boto3  # optional dependency, see requirements-bedrock.txt

            client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "eu-central-1"))
        self._client = client

    def complete(self, *, system: str, user: str, model: str, max_tokens: int) -> Completion:
        response = self._client.converse(
            modelId=model,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": max_tokens},
        )
        blocks = response["output"]["message"]["content"]
        return Completion(
            text="".join(b["text"] for b in blocks if "text" in b),
            usage={
                "input_tokens": response["usage"]["inputTokens"],
                "output_tokens": response["usage"]["outputTokens"],
            },
        )


class DatabricksProvider:
    """A chat model served by Databricks, called with the workspace login.

    databricks-sdk finds the credentials (browser login, CLI profile or
    environment), so no key is held here. GENERATION_MODEL is the endpoint name,
    for example databricks-gpt-oss-120b, which Free Edition can call.
    """

    name = "databricks"

    def __init__(self, client=None):
        if client is None:
            from databricks.sdk import WorkspaceClient  # optional, see requirements-databricks.txt

            client = WorkspaceClient()
        self._client = client

    def complete(self, *, system: str, user: str, model: str, max_tokens: int) -> Completion:
        response = self._client.api_client.do(
            "POST",
            f"/serving-endpoints/{model}/invocations",
            body={
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                # Reasoning models think before they answer, out of the same budget.
                "max_tokens": max(max_tokens, 4000),
            },
        )
        content = response["choices"][0]["message"].get("content") or ""
        if isinstance(content, list):  # reasoning models return typed parts
            content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
        usage = response.get("usage") or {}
        return Completion(
            text=content,
            usage={
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            },
        )


PROVIDERS: dict[str, type] = {
    "anthropic": AnthropicProvider,
    "bedrock": BedrockProvider,
    "databricks": DatabricksProvider,
}


def get_provider(name: str | None = None) -> Provider:
    """Resolve the configured provider. `LLM_PROVIDER` selects; unknown names
    fail loudly rather than silently falling back to a default the caller did
    not ask for."""
    resolved = (name or os.getenv("LLM_PROVIDER") or "anthropic").strip().lower()
    if resolved not in PROVIDERS:
        raise ValueError(
            f"Unknown LLM_PROVIDER {resolved!r}. Available: {sorted(PROVIDERS)}. "
            "Adding one means implementing Provider.complete() in app/provider.py."
        )
    return PROVIDERS[resolved]()
