from langchain_huggingface import HuggingFaceEmbeddings


class EmbeddingProvider:
    """Provides configured dense vector embeddings via HuggingFace."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        normalize_embeddings: bool = True,
    ) -> None:
        self._model = HuggingFaceEmbeddings(
            model_name=model_name,
            encode_kwargs={
                # Normalizing embedding vectors to magnitude 1 makes cosine similarity a dot product.
                "normalize_embeddings": normalize_embeddings,
            },
        )

    @property
    def model(self) -> HuggingFaceEmbeddings:
        """Return the underlying LangChain embedding model."""
        return self._model
