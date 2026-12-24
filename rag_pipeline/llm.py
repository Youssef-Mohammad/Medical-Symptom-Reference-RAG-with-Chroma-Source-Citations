from collections.abc import Iterator

from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq


class LLMClient:
    """Wraps the Groq chat model for generating grounded responses."""

    def __init__(
        self,
        model_name: str = "openai/gpt-oss-20b",
        temperature: float = 0.7,
    ) -> None:
        self._client = ChatGroq(
            model=model_name,
            temperature=temperature,
        )

    def generate(self, messages: list[BaseMessage]) -> str:
        """Invoke the LLM with chat messages and return the text response."""
        response = self._client.invoke(messages)
        return str(response.content)

    def stream(self, messages: list[BaseMessage]) -> Iterator[str]:
        """Stream response text tokens from the Groq chat model."""
        for chunk in self._client.stream(messages):
            if chunk.content:
                yield str(chunk.content)
