from dataclasses import dataclass

import dotenv


@dataclass(frozen=True)
class RAGConfig:
    """Central configuration for the Medical Symptom Reference RAG pipeline."""

    documents_dir: str = "data"
    recursive_load: bool = True
    chunk_size: int = 110
    chunk_overlap: int = 10
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    normalize_embeddings: bool = True
    collection_name: str = "medical_data"
    persist_directory: str = "./chroma"
    distance_metric: str = "cosine"
    llm_model_name: str = "openai/gpt-oss-20b"
    llm_temperature: float = 0.7
    top_k: int = 3
    max_history_turns: int = 10

    @classmethod
    def from_env(cls) -> "RAGConfig":
        """Load environment variables from .env and return default configuration."""
        dotenv.load_dotenv()
        return cls()
