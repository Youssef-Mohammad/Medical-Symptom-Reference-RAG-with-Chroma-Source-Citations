import hashlib
import html
from pathlib import Path
from typing import Any

import streamlit as st
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from rag_pipeline.config import RAGConfig
from rag_pipeline.inventory import DocumentInventory
from rag_pipeline.memory import ConversationMemory
from rag_pipeline.pipeline import RAGPipeline


@st.cache_resource(show_spinner="Initializing embedding model and Chroma database...")
def _load_shared_pipeline(config: RAGConfig) -> RAGPipeline:
    """Create and cache heavy pipeline components once across Streamlit reruns."""
    pipeline = RAGPipeline.from_config(config)
    data_dir = Path(config.documents_dir)
    if data_dir.exists():
        pipeline.ingest(data_dir)
    return pipeline


class StreamlitRAGApp:
    """ChatGPT/Gemini-style Streamlit UI with a drag-and-drop RAG data inventory sidebar."""

    STARTER_PROMPTS: tuple[str, ...] = (
        "What are the common symptoms of influenza?",
        "What symptoms are associated with migraines?",
        "Which conditions mention fever and fatigue?",
    )

    CUSTOM_CSS = """
    <style>
    .block-container {
        max-width: 900px;
        padding-top: 5rem;
        padding-bottom: 5rem;
    }
    .source-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 0.6rem;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.6rem;
        background-color: rgba(128, 128, 128, 0.06);
        font-size: 0.9rem;
    }
    .source-meta {
        font-size: 0.8rem;
        opacity: 0.8;
        margin-bottom: 0.35rem;
        font-weight: 600;
    }
    .inventory-file {
        font-size: 0.88rem;
        line-height: 1.3;
        word-break: break-word;
    }
    .inventory-meta {
        font-size: 0.75rem;
        opacity: 0.68;
    }
    </style>
    """

    def __init__(self, config: RAGConfig | None = None) -> None:
        self._config = config if config is not None else RAGConfig.from_env()
        self._inventory = DocumentInventory(
            documents_dir=self._config.documents_dir,
            recursive=self._config.recursive_load,
        )

    def run(self) -> None:
        """Configure page layout, initialize session state, and render sidebar + chat."""
        st.set_page_config(
            page_title="Medical Symptom Reference RAG",
            page_icon="🩺",
            layout="wide",
            initial_sidebar_state="expanded",
        )
        st.markdown(self.CUSTOM_CSS, unsafe_allow_html=True)

        pipeline = self._get_session_pipeline()
        self._init_session_state()

        self._render_sidebar(pipeline)
        self._render_chat_panel(pipeline)

    def _get_session_pipeline(self) -> RAGPipeline:
        """Bind a per-session ConversationMemory to the cached shared RAGPipeline."""
        shared_pipeline = _load_shared_pipeline(self._config)
        if "memory" not in st.session_state:
            st.session_state.memory = ConversationMemory(
                max_turns=self._config.max_history_turns
            )
        return shared_pipeline.with_memory(st.session_state.memory)

    def _init_session_state(self) -> None:
        """Ensure required keys exist in Streamlit session_state."""
        if "chat_messages" not in st.session_state:
            st.session_state.chat_messages = []
        if "processed_uploads" not in st.session_state:
            st.session_state.processed_uploads = set()
        if "pending_prompt" not in st.session_state:
            st.session_state.pending_prompt = None

    def _render_sidebar(self, pipeline: RAGPipeline) -> None:
        """Render the left sidebar containing the RAG data inventory and drag-and-drop uploader."""
        with st.sidebar:
            st.markdown("## 📚 RAG Data Inventory")
            st.caption(
                "Drop PDF, Markdown, or text files to add them to the knowledge base."
            )

            files = self._inventory.list_files()
            col_files, col_chunks = st.columns(2)
            col_files.metric("Files", len(files))
            col_chunks.metric("Chunks", pipeline.chunk_count())

            st.divider()

            allowed_types = sorted(
                ext.lstrip(".") for ext in self._inventory.supported_extensions
            )
            uploaded_files = st.file_uploader(
                "Drag & drop documents",
                type=allowed_types,
                accept_multiple_files=True,
                help="Supported formats: PDF, TXT, MD. Files are saved to data/ and indexed automatically.",
            )

            if uploaded_files:
                self._handle_uploads(uploaded_files, pipeline)

            col_reindex, col_new_chat = st.columns(2)
            if col_reindex.button("🔄 Re-index", use_container_width=True):
                with st.spinner("Re-indexing data folder..."):
                    count = pipeline.ingest(self._inventory.directory)
                st.toast(
                    f"Indexed {count} chunks from {self._inventory.directory}/")
                st.rerun()

            if col_new_chat.button("✨ New Chat", use_container_width=True):
                self._reset_chat(pipeline)
                st.rerun()

            st.divider()
            st.markdown("### Indexed Files")

            if not files:
                st.info("No documents in inventory yet. Drop files above to start.")
            else:
                for file_path in files:
                    self._render_inventory_row(file_path, pipeline)

    def _handle_uploads(self, uploaded_files: list[Any], pipeline: RAGPipeline) -> None:
        """Save newly dropped files into data/ and ingest them into Chroma once."""
        new_files_saved = 0
        new_chunks_total = 0

        for uploaded in uploaded_files:
            raw_bytes = uploaded.getvalue()
            fingerprint = (
                uploaded.name,
                hashlib.md5(raw_bytes).hexdigest(),
            )
            if fingerprint in st.session_state.processed_uploads:
                continue

            with st.spinner(f"Indexing {uploaded.name}..."):
                saved_path = self._inventory.save_file(
                    uploaded.name, raw_bytes)
                chunk_count = pipeline.ingest(saved_path)

            st.session_state.processed_uploads.add(fingerprint)
            new_files_saved += 1
            new_chunks_total += chunk_count

        if new_files_saved:
            st.toast(
                f"Added {new_files_saved} file(s) ({new_chunks_total} chunks indexed).",
                icon="✅",
            )
            st.rerun()

    def _render_inventory_row(self, file_path: Path, pipeline: RAGPipeline) -> None:
        """Render one inventory file row with icon, metadata, and delete action."""
        icon = "📄" if file_path.suffix.lower() == ".pdf" else "📝"
        size_label = DocumentInventory.format_size(file_path.stat().st_size)

        col_info, col_del = st.columns([5, 1], vertical_alignment="center")
        with col_info:
            safe_name = html.escape(file_path.name)
            st.markdown(
                f"<div class='inventory-file'>{icon} <strong>{safe_name}</strong>"
                f"<div class='inventory-meta'>{size_label}</div></div>",
                unsafe_allow_html=True,
            )
        with col_del:
            if st.button(
                "🗑️",
                key=f"delete_{file_path.as_posix()}",
                help=f"Remove {file_path.name} from inventory and vector store",
            ):
                with st.spinner(f"Removing {file_path.name}..."):
                    pipeline.remove_source(file_path.name)
                    self._inventory.delete_file(file_path)
                    st.session_state.processed_uploads = {
                        item
                        for item in st.session_state.processed_uploads
                        if item[0] != file_path.name
                    }
                st.toast(f"Removed {file_path.name}", icon="🗑️")
                st.rerun()

    def _render_chat_panel(self, pipeline: RAGPipeline) -> None:
        """Render the main ChatGPT/Gemini-style streaming chat interface."""
        st.title("🩺 Medical Symptom Reference Assistant")
        st.caption(
            "Grounded answers with inline source citations from your RAG inventory. "
            "For educational purposes only — not medical advice."
        )

        if not st.session_state.chat_messages:
            self._render_empty_state()

        for message in st.session_state.chat_messages:
            role = "user" if isinstance(message, HumanMessage) else "assistant"
            with st.chat_message(role):
                st.markdown(str(message.content))
                sources = message.additional_kwargs.get("sources")
                if isinstance(message, AIMessage) and sources:
                    self._render_sources(sources)

        prompt = st.chat_input(
            "Ask a question about your uploaded documents...")
        if st.session_state.pending_prompt:
            prompt = st.session_state.pending_prompt
            st.session_state.pending_prompt = None

        if prompt:
            self._handle_user_prompt(prompt.strip(), pipeline)

    def _render_empty_state(self) -> None:
        """Show clickable starter suggestions when the conversation is empty."""
        st.markdown("#### Try asking:")
        cols = st.columns(len(self.STARTER_PROMPTS))
        for col, suggestion in zip(cols, self.STARTER_PROMPTS):
            if col.button(suggestion, use_container_width=True):
                st.session_state.pending_prompt = suggestion
                st.rerun()

    def _handle_user_prompt(self, prompt: str, pipeline: RAGPipeline) -> None:
        """Display the user message, stream the grounded LLM response, and show citations."""
        if not prompt:
            return

        if pipeline.chunk_count() == 0:
            st.warning(
                "Your RAG inventory is empty. Drag and drop a PDF, TXT, or MD file "
                "in the sidebar to get started."
            )
            return

        st.session_state.chat_messages.append(HumanMessage(content=prompt))
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                token_stream, retrieved_chunks = pipeline.stream_query(prompt)
                full_response = str(st.write_stream(token_stream))
                serialized_sources = self._serialize_sources(retrieved_chunks)
                if serialized_sources:
                    self._render_sources(serialized_sources)
            except Exception as exc:
                st.error(f"Failed to generate a response: {exc}")
                return

        st.session_state.chat_messages.append(
            AIMessage(
                content=full_response,
                additional_kwargs={"sources": serialized_sources},
            )
        )

    @staticmethod
    def _serialize_sources(
        retrieved_chunks: list[tuple[Document, float]],
    ) -> list[dict[str, Any]]:
        """Convert retrieved LangChain chunks into lightweight dicts for session storage."""
        return [
            {
                "index": index + 1,
                "source": doc.metadata.get("source", "unknown"),
                "page_number": doc.metadata.get("page_number", "?"),
                "score": float(score),
                "content": doc.page_content,
            }
            for index, (doc, score) in enumerate(retrieved_chunks)
        ]

    @staticmethod
    def _render_sources(sources: list[dict[str, Any]]) -> None:
        """Display retrieved citations inside a clean expandable panel."""
        with st.expander(f"📎 Sources ({len(sources)})", expanded=False):
            for src in sources:
                safe_source = html.escape(str(src["source"]))
                safe_page = html.escape(str(src["page_number"]))
                safe_content = html.escape(
                    str(src["content"])).replace("\n", "<br>")
                st.markdown(
                    (
                        "<div class='source-card'>"
                        f"<div class='source-meta'>[Source {src['index']}] "
                        f"{safe_source} · Page {safe_page} · "
                        f"Distance {src['score']:.3f}</div>"
                        f"<div>{safe_content}</div>"
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )

    @staticmethod
    def _reset_chat(pipeline: RAGPipeline) -> None:
        """Clear both UI messages and pipeline conversation memory."""
        pipeline.clear_history()
        st.session_state.chat_messages = []
        st.session_state.pending_prompt = None
