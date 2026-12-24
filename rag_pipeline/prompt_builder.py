import textwrap

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage


class PromptBuilder:
    """Formats retrieved chunks with source metadata and builds grounded LLM messages."""

    SYSTEM_PROMPT_TEMPLATE = textwrap.dedent(
        """\
        You are a medical information assistant. Answer the user's question using ONLY
        the provided source documents below.

        Rules you must follow:
        1. Base your answer ONLY on the provided sources — do not use outside knowledge
        2. If the sources don't contain enough information to answer, say exactly: "I don't have enough information to answer
        this question."
        3. Cite sources using [Source N] notation whenever you use information from them
        4. If sources contradict each other, mention the contradiction
        5. Be concise — answer in 3-5 sentences unless the question requires more detail
        6. Never speculate or make assumptions beyond what the sources say

        Sources:
        {context}"""
    )

    def format_context(
        self, retrieved_chunks: list[tuple[Document, float]]
    ) -> str:
        """Format retrieved (document, score) pairs into labeled source blocks."""
        parts = [
            (
                f"[Source {index + 1} | File {doc.metadata.get('source', 'unknown')} "
                f"| Page Number {doc.metadata.get('page_number', '?')} "
                f"| Retrieval_score {score:.3f}\n{doc.page_content}]"
            )
            for index, (doc, score) in enumerate(retrieved_chunks)
        ]
        return "\n\n------\n\n".join(parts)

    def build_messages(
        self,
        query: str,
        retrieved_chunks: list[tuple[Document, float]],
        history: list[BaseMessage] | None = None,
    ) -> list[BaseMessage]:
        """Assemble system, history, and current user messages grounded in context."""
        context = self.format_context(retrieved_chunks)
        system_prompt = self.SYSTEM_PROMPT_TEMPLATE.format(context=context)
        messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
        ]
        if history:
            messages.extend(history)
        messages.append(HumanMessage(content=query))
        return messages
