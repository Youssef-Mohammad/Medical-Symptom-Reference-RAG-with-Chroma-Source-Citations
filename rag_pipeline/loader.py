from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


class PDFLoader:
    """Loads a PDF file page by page into LangChain Document objects."""

    def load(self, file_path: str | Path) -> list[Document]:
        """Extract text and page metadata from every page of the given PDF."""
        source = str(file_path)
        reader = PdfReader(source)
        documents: list[Document] = []

        for index, page in enumerate(reader.pages):
            documents.append(
                Document(
                    page_content=page.extract_text() or "",
                    metadata={
                        "source": source,
                        "page_number": index + 1,
                    },
                )
            )

        return documents
