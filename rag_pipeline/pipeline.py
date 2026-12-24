from pathlib import Path

from rag_pipeline.chunker import DocumentChunker
from rag_pipeline.config import RAGConfig
from rag_pipeline.embeddings import EmbeddingProvider
from rag_pipeline.llm import LLMClient
from rag_pipeline.loader import BaseDocumentLoader, DirectoryLoader
from rag_pipeline.memory import ConversationMemory
from rag_pipeline.prompt_builder import PromptBuilder
from rag_pipeline.vector_store import VectorStore


class RAGPipeline:
    """Orchestrates document ingestion and retrieval-augmented question answering."""

    def __init__(
        self,
        loader: DirectoryLoader | BaseDocumentLoader,
        chunker: DocumentChunker,
        vector_store: VectorStore,
        prompt_builder: PromptBuilder,
        llm_client: LLMClient,
        memory: ConversationMemory | None = None,
        top_k: int = 3,
    ) -> None:
        self._loader = loader
        self._chunker = chunker
        self._vector_store = vector_store
        self._prompt_builder = prompt_builder
        self._llm_client = llm_client
        self._memory = memory if memory is not None else ConversationMemory()
        self._top_k = top_k

    @classmethod
    def from_config(cls, config: RAGConfig) -> "RAGPipeline":
        """Construct a fully wired RAGPipeline instance from a RAGConfig."""
        embedding_provider = EmbeddingProvider(
            model_name=config.embedding_model_name,
            normalize_embeddings=config.normalize_embeddings,
        )
        vector_store = VectorStore(
            embedding_provider=embedding_provider,
            collection_name=config.collection_name,
            persist_directory=config.persist_directory,
            distance_metric=config.distance_metric,
        )
        return cls(
            loader=DirectoryLoader(recursive=config.recursive_load),
            chunker=DocumentChunker(
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            ),
            vector_store=vector_store,
            prompt_builder=PromptBuilder(),
            llm_client=LLMClient(
                model_name=config.llm_model_name,
                temperature=config.llm_temperature,
            ),
            memory=ConversationMemory(max_turns=config.max_history_turns),
            top_k=config.top_k,
        )

    def ingest(self, path: str | Path) -> int:
        """Load all supported files from a folder (or single file), chunk, and persist them."""
        documents = self._loader.load(path)
        chunks = self._chunker.split(documents)
        stored_ids = self._vector_store.add_documents(chunks)
        return len(stored_ids)

    def query(self, question: str) -> str:
        """Retrieve relevant chunks for a question and generate a cited answer."""
        retrieved_chunks = self._vector_store.similarity_search(
            question, k=self._top_k
        )
        messages = self._prompt_builder.build_messages(
            question, retrieved_chunks, history=self._memory.get_messages()
        )
        answer = self._llm_client.generate(messages)
        self._memory.add_turn(question, answer)
        return answer

    def clear_history(self) -> None:
        """Reset the stored conversation history."""
        self._memory.clear()
