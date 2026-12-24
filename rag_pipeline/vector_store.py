import hashlib

from langchain_chroma import Chroma
from langchain_core.documents import Document

from rag_pipeline.embeddings import EmbeddingProvider


class VectorStore:
    """Manages persistent Chroma storage, deterministic deduplication, and similarity search."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        collection_name: str = "medical_data",
        persist_directory: str = "./chroma",
        distance_metric: str = "cosine",
    ) -> None:
        self._db = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_provider.model,
            persist_directory=persist_directory,
            collection_metadata={"hnsw:space": distance_metric},
        )

    @staticmethod
    def generate_id(document: Document) -> str:
        """Generate a deterministic MD5 hash scoped to file, page, and content."""
        source = str(
            document.metadata.get("file_path") or document.metadata.get("source", "")
        )
        page = str(document.metadata.get("page_number", ""))
        raw = f"{source}:{page}:{document.page_content}"
        return hashlib.md5(raw.encode()).hexdigest()

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Store unique document chunks in Chroma using deterministic IDs."""
        unique_docs: list[Document] = []
        unique_ids: list[str] = []
        seen_ids: set[str] = set()

        for doc in documents:
            doc_id = self.generate_id(doc)
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                unique_docs.append(doc)
                unique_ids.append(doc_id)

        if unique_docs:
            self._db.add_documents(unique_docs, ids=unique_ids)

        return unique_ids

    def similarity_search(
        self, query: str, k: int = 3
    ) -> list[tuple[Document, float]]:
        """Retrieve the top-k most similar chunks along with their distance scores."""
        return self._db.similarity_search_with_score(query, k=k)

    def delete_by_source(self, source_name: str) -> None:
        """Delete all vectors belonging to the given source filename."""
        self._db.delete(where={"source": source_name})

    def count(self) -> int:
        """Return the total number of indexed chunks stored in Chroma."""
        return int(self._db._collection.count())
