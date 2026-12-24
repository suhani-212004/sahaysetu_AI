"""LLM plug-in contract for SahaySetu AI.

Nothing else in the backend talks to a model directly; the pipeline only calls
the interface methods below. Default offline implementation is StubLLMClient
(LLM_PROVIDER=stub); live provider is GroqLLMClient in app/llm/groq_client.py
(LLM_PROVIDER=groq).
"""

from abc import ABC, abstractmethod

from app.schemas import ClassificationResult, DraftCandidate


class BaseLLMClient(ABC):
    model_name: str = "stub"

    @abstractmethod
    def classify_and_extract(
        self, subject: str, body: str, sender_email: str
    ) -> ClassificationResult:
        """Read one email and return structured classification + extraction.

        Must return a validated ClassificationResult. The prompt should force
        JSON output matching that schema, and must never approve decisions
        (scholarships, refunds, attendance condonation) on its own.
        """

    @abstractmethod
    def generate_draft(
        self,
        classification: ClassificationResult,
        student_name: str | None,
        policy_chunks: list[tuple[str, str]],  # (source, text)
    ) -> DraftCandidate:
        """Write the reply draft grounded ONLY in the provided policy chunks.

        If policy_chunks is empty the draft must ask the student for
        clarification and must not invent policy. Return citations for every
        factual claim."""

    @abstractmethod
    def usage(self) -> list[dict]:
        """Return token usage accumulated since the last flush.

        Each item: {"operation": str, "input_tokens": int,
        "output_tokens": int, "status": "ok"|"error", "error_message": str|None}.
        The pipeline drains this after each email to fill ai_usage_logs."""
