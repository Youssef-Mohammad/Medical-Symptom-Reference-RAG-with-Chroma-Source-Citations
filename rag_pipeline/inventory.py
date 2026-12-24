from pathlib import Path


class DocumentInventory:
    """Manages source files stored in the RAG documents directory."""

    def __init__(
        self,
        documents_dir: str | Path,
        supported_extensions: frozenset[str] = frozenset({".pdf", ".txt", ".md"}),
        recursive: bool = True,
    ) -> None:
        self._dir = Path(documents_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._supported_extensions = frozenset(
            ext.lower() for ext in supported_extensions
        )
        self._recursive = recursive

    @property
    def directory(self) -> Path:
        """Return the managed documents directory path."""
        return self._dir

    @property
    def supported_extensions(self) -> frozenset[str]:
        """Return supported lowercase file extensions (with leading dot)."""
        return self._supported_extensions

    def list_files(self) -> list[Path]:
        """List all supported files currently stored in the inventory directory."""
        if not self._dir.exists():
            return []

        iterator = self._dir.rglob("*") if self._recursive else self._dir.glob("*")
        return sorted(
            p
            for p in iterator
            if p.is_file() and p.suffix.lower() in self._supported_extensions
        )

    def save_file(self, filename: str, content: bytes) -> Path:
        """Save uploaded file bytes into the inventory directory safely."""
        safe_name = Path(filename).name
        if not safe_name:
            raise ValueError("Filename cannot be empty.")

        ext = Path(safe_name).suffix.lower()
        if ext not in self._supported_extensions:
            supported = ", ".join(sorted(self._supported_extensions))
            raise ValueError(
                f"Unsupported file type '{ext}'. Supported types: {supported}"
            )

        self._dir.mkdir(parents=True, exist_ok=True)
        destination = self._dir / safe_name
        destination.write_bytes(content)
        return destination

    def delete_file(self, file_path: str | Path) -> Path:
        """Delete a file from the inventory directory after verifying containment."""
        root = self._dir.resolve()
        candidate = Path(file_path)
        if not candidate.is_absolute():
            candidate = self._dir / candidate
        resolved = candidate.resolve()

        if root not in resolved.parents:
            raise ValueError(
                f"Refusing to delete file outside inventory directory: {file_path}"
            )

        if resolved.exists() and resolved.is_file():
            resolved.unlink()

        return resolved

    @staticmethod
    def format_size(num_bytes: int) -> str:
        """Format a byte count into a human-readable string."""
        if num_bytes < 1024:
            return f"{num_bytes} B"
        if num_bytes < 1024 * 1024:
            return f"{num_bytes / 1024:.1f} KB"
        return f"{num_bytes / (1024 * 1024):.2f} MB"
