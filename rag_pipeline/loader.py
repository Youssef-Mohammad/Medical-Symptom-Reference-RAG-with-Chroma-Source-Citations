from abc import ABC, abstractmethod
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


class BaseDocumentLoader(ABC):
    """Abstract base class for loading a single document format into LangChain Documents."""

    supported_extensions: tuple[str, ...] = ()

    @abstractmethod
    def load(self, file_path: str | Path) -> list[Document]:
        """Load a file and return its contents as LangChain Document objects."""


class PDFLoader(BaseDocumentLoader):
    """Loads a PDF file page by page into LangChain Document objects."""

    supported_extensions = (".pdf",)

    def load(self, file_path: str | Path) -> list[Document]:
        """Extract text and page metadata from every page of the given PDF."""
        path = Path(file_path)
        reader = PdfReader(str(path))
        documents: list[Document] = []

        for index, page in enumerate(reader.pages):
            documents.append(
                Document(
                    page_content=page.extract_text() or "",
                    metadata={
                        "source": path.name,
                        "file_path": str(path),
                        "page_number": index + 1,
                    },
                )
            )

        return documents


class TextLoader(BaseDocumentLoader):
    """Loads plain-text and Markdown files into LangChain Document objects."""

    supported_extensions = (".txt", ".md")

    def load(self, file_path: str | Path) -> list[Document]:
        """Read UTF-8 text content from a file with source metadata."""
        path = Path(file_path)
        content = path.read_text(encoding="utf-8")
        return [
            Document(
                page_content=content,
                metadata={
                    "source": path.name,
                    "file_path": str(path),
                    "page_number": 1,
                },
            )
        ]


class DirectoryLoader:
    """Loads all supported files from a directory (or a single file) using registered loaders."""

    def __init__(
        self,
        loaders: list[BaseDocumentLoader] | None = None,
        recursive: bool = True,
    ) -> None:
        registered = loaders if loaders is not None else [PDFLoader(), TextLoader()]
        self._loaders_by_ext: dict[str, BaseDocumentLoader] = {}
        for loader in registered:
            for ext in loader.supported_extensions:
                self._loaders_by_ext[ext.lower()] = loader
        self._recursive = recursive

    @property
    def supported_extensions(self) -> frozenset[str]:
        """Return the set of supported lowercase file extensions."""
        return frozenset(self._loaders_by_ext)

    def load(self, path: str | Path) -> list[Document]:
        """Load all supported files in a directory, or a single supported file."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {target}")

        if target.is_file():
            return self._load_file(target)

        pattern_iter = target.rglob("*") if self._recursive else target.glob("*")
        files = sorted(
            p
            for p in pattern_iter
            if p.is_file() and p.suffix.lower() in self._loaders_by_ext
        )

        documents: list[Document] = []
        for file_path in files:
            documents.extend(self._load_file(file_path))

        return documents

    def _load_file(self, file_path: Path) -> list[Document]:
        ext = file_path.suffix.lower()
        loader = self._loaders_by_ext.get(ext)
        if loader is None:
            supported = ", ".join(sorted(self._loaders_by_ext))
            raise ValueError(
                f"Unsupported file extension '{ext}' for {file_path}. "
                f"Supported extensions: {supported}"
            )
        return loader.load(file_path)
