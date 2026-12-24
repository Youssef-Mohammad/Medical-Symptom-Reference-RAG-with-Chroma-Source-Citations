from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage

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

    def with_memory(self, memory: ConversationMemory) -> "RAGPipeline":
        """Return a pipeline sharing heavy components with an isolated ConversationMemory."""
        return RAGPipeline(
            loader=self._loader,
            chunker=self._chunker,
            vector_store=self._vector_store,
            prompt_builder=self._prompt_builder,
            llm_client=self._llm_client,
            memory=memory,
            top_k=self._top_k,
        )

    def ingest(self, path: str | Path) -> int:
        """Load all supported files from a folder (or single file), chunk, and persist them."""
        documents = self._loader.load(path)
        chunks = self._chunker.split(documents)
        stored_ids = self._vector_store.add_documents(chunks)
        return len(stored_ids)

    def remove_source(self, source_name: str) -> None:
        """Remove all indexed chunks associated with the given source filename."""
        self._vector_store.delete_by_source(source_name)

    def chunk_count(self) -> int:
        """Return the number of chunks currently indexed in the vector store."""
        return self._vector_store.count()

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

    def stream_query(
        self, question: str
    ) -> tuple[Iterator[str], list[tuple[Document, float]]]:
        """Retrieve chunks and return a live token stream along with the cited chunks."""
        retrieved_chunks = self._vector_store.similarity_search(
            question, k=self._top_k
        )
        messages = self._prompt_builder.build_messages(
            question, retrieved_chunks, history=self._memory.get_messages()
        )

        def _token_stream() -> Iterator[str]:
            collected: list[str] = []
            for token in self._llm_client.stream(messages):
                collected.append(token)
                yield token
            if collected:
                self._memory.add_turn(question, "".join(collected))

        return _token_stream(), retrieved_chunks

    def get_history(self) -> list[BaseMessage]:
        """Return stored conversation history messages."""
        return self._memory.get_messages()

    def clear_history(self) -> None:
        """Reset the stored conversation history."""
        self._memory.clear()
