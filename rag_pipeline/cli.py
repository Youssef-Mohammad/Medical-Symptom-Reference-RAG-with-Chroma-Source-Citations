from rag_pipeline.pipeline import RAGPipeline


class RAGCLI:
    """Interactive command-line interface for querying the RAG pipeline."""

    EXIT_COMMANDS = frozenset({"q", "quit"})

    def __init__(self, pipeline: RAGPipeline) -> None:
        self._pipeline = pipeline

    def run(self) -> None:
        """Run the interactive question-answering prompt loop."""
        while True:
            try:
                user_input = input(
                    'Ask something: (type "q" to quit): '
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                continue

            if user_input.lower() in self.EXIT_COMMANDS:
                print("Goodbye!")
                break

            answer = self._pipeline.query(user_input)
            print(answer)
