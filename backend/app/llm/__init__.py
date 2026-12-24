from app.llm.base import BaseLLMClient  # noqa: F401
from app.config import settings


def get_llm_client() -> BaseLLMClient:
    """Factory returning the active LLM client.

    LLM_PROVIDER=groq  -> Groq API with openai/gpt-oss-120b
    LLM_PROVIDER=stub  -> deterministic keyword rules (default, no key needed)
    """
    if settings.LLM_PROVIDER == "groq":
        from app.llm.groq_client import GroqLLMClient
        return GroqLLMClient()
    from app.llm.stub import StubLLMClient
    return StubLLMClient()
