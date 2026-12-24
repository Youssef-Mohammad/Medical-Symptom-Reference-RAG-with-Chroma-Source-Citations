from rag_pipeline.pipeline import RAGPipeline


class RAGCLI:
    """Interactive command-line interface for querying the RAG pipeline."""

    EXIT_COMMANDS = frozenset({"q", "quit"})
    CLEAR_COMMANDS = frozenset({"clear"})

    def __init__(self, pipeline: RAGPipeline) -> None:
        self._pipeline = pipeline

    def run(self) -> None:
        """Run the interactive question-answering prompt loop."""
        while True:
            try:
                user_input = input(
                    'Ask something (type "clear" to reset history, "q" to quit): '
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                continue

            command = user_input.lower()
            if command in self.EXIT_COMMANDS:
                print("Goodbye!")
                break

            if command in self.CLEAR_COMMANDS:
                self._pipeline.clear_history()
                print("Conversation history cleared.")
                continue

            answer = self._pipeline.query(user_input)
            print(answer)
