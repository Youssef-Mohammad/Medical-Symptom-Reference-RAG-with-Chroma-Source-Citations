from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:
    """Splits documents into token-bounded, overlapping chunks."""

    def __init__(self, chunk_size: int = 110, chunk_overlap: int = 10) -> None:
        self._splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def split(self, documents: list[Document]) -> list[Document]:
        """Split the input documents into smaller chunks preserving metadata."""
        return self._splitter.split_documents(documents)
