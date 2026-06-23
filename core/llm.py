import os

from langchain_mistralai import ChatMistralAI

_llms: dict[float, ChatMistralAI] = {}


def get_llm(temperature: float = 0.2) -> ChatMistralAI:
    """Shared Mistral LLM instances cached by temperature."""
    if temperature not in _llms:
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY is not set in environment / .env")
        _llms[temperature] = ChatMistralAI(
            model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
            mistral_api_key=api_key,
            temperature=temperature,
        )
    return _llms[temperature]
