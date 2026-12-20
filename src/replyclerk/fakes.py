"""Fake LLM client for offline unit and evaluation tests."""

from __future__ import annotations

from collections.abc import Sequence

from replyclerk.llm import CLASSIFICATION_SYSTEM_INSTRUCTION
from replyclerk.schemas import ExtractedDetails, Label, LLMOutput


def default_output() -> LLMOutput:
    """Return a complete, valid default LLMOutput for offline checks and smoke tests."""
    return LLMOutput(
        intents=[Label.INTERESTED],
        language="en",
        details=ExtractedDetails(),
        injection=False,
        asks_for_payment_or_credentials=False,
        dropped_fields=[],
        reason="Default fake output",
        self_confidence=0.95,
    )


class FakeLLM:
    """Deterministic fake LLM that returns canned LLMOutput objects and records prompts."""

    @classmethod
    def default(cls) -> FakeLLM:
        """Create a FakeLLM instance configured with default_output()."""
        return cls(default_output())

    def __init__(self, responses: LLMOutput | Sequence[LLMOutput]) -> None:
        if isinstance(responses, LLMOutput):
            self._fixed: LLMOutput | None = responses
            self._sequence: list[LLMOutput] = []
        else:
            self._fixed = None
            self._sequence = list(responses)
        self._index = 0
        self.prompts: list[str] = []
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str = CLASSIFICATION_SYSTEM_INSTRUCTION,
        temperature: float = 0.0,
        sample_index: int = 0,
    ) -> LLMOutput:
        """Record the prompt and return the next canned LLMOutput."""
        self.prompts.append(prompt)
        self.calls.append(
            {
                "prompt": prompt,
                "system_instruction": system_instruction,
                "temperature": temperature,
                "sample_index": sample_index,
            }
        )
        if self._fixed is not None:
            return self._fixed
        if self._index >= len(self._sequence):
            raise IndexError("FakeLLM has no more canned responses.")
        output = self._sequence[self._index]
        self._index += 1
        return output
