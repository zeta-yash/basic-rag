from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama


def get_llm(
    model: str = "qwen3.5-web:latest",
    temperature: float = 0.0,
    max_tokens: int | None = None,
    base_url: str = "http://localhost:11434",
) -> BaseChatModel:
    """Return a standard LangChain chat model, easily swappable by model name or provider."""
    return ChatOllama(
        model=model,
        temperature=temperature,
        num_predict=max_tokens,
        base_url=base_url,
    )
