# Medical Symptom Reference RAG with Chroma & Source Citations

A Python **Retrieval-Augmented Generation (RAG)** project for querying a 25-page medical disease symptom reference PDF. It covers document extraction and chunking, dense embeddings, local persistence in **Chroma**, grounded prompting, and responses backed by source citations (such as page numbers or document chunks).

> **Disclaimer:** This project is for educational and technical learning purposes only. It is not a medical device and must not be used for medical diagnosis, triage, or clinical decision-making. Always consult a qualified healthcare professional for medical advice.

## Overview

Instead of relying on a model's parametric memory—which can hallucinate or omit specific details from your reference guide—this RAG pipeline retrieves relevant passages directly from the 25-page PDF before generating an answer:

1. **PDF Parsing & Chunking:** Extracts text page-by-page from the 25-page symptom reference PDF and splits it into overlapping chunks while preserving metadata (such as page number).
2. **Embeddings & Chroma Vector Store:** Converts chunks into vector embeddings and stores them in **Chroma** for similarity search.
3. **Grounded Prompting & Citations:** Retrieves top matching chunks for a user query and instructs the model to answer strictly from the retrieved context while citing source pages/chunks—and abstain or state uncertainty when the PDF does not cover the question.

## Project Structure

```text
.
├── rag_pipeline/
│   ├── __init__.py       # Exports the public classes of the rag_pipeline package
│   ├── config.py         # RAGConfig dataclass for centralized settings and .env loading
│   ├── loader.py         # BaseDocumentLoader, PDFLoader, TextLoader, and DirectoryLoader
│   ├── inventory.py      # DocumentInventory class managing files in the data/ folder
│   ├── chunker.py        # DocumentChunker class to split documents into token-sized chunks
│   ├── embeddings.py     # EmbeddingProvider class wrapping HuggingFace embeddings
│   ├── vector_store.py   # VectorStore class managing Chroma storage, MD5 IDs, and search
│   ├── prompt_builder.py # PromptBuilder class formatting cited context and chat messages
│   ├── memory.py         # ConversationMemory class storing recent user/assistant turns
│   ├── llm.py            # LLMClient class wrapping ChatGroq (invoke & token streaming)
│   ├── pipeline.py       # RAGPipeline class orchestrating ingestion, QA, and streaming
│   ├── cli.py            # RAGCLI class providing the interactive terminal Q&A loop
│   └── ui.py             # StreamlitRAGApp class for the streaming chat & inventory UI
├── data/                 # Source documents folder (.pdf, .txt, .md), e.g., symptoms.pdf
├── chroma/               # Persistent Chroma vector store directory (generated on ingest)
├── app.py                # Streamlit web UI entry point (`streamlit run app.py`)
├── main.py               # Terminal CLI entry point wiring config, pipeline, and CLI
├── Pipfile               # Pipenv dependency and Python version definitions
├── Pipfile.lock          # Locked dependency versions for reproducible installs
├── .env                  # Local environment variables (e.g., GROQ_API_KEY; gitignored)
└── README.md             # Project overview and documentation
```

## File Responsibilities

| File | Class / Component | Responsibility |
| --- | --- | --- |
| `app.py` | `main()` | Streamlit web UI entry point that launches `StreamlitRAGApp` (`pipenv run streamlit run app.py`). |
| `main.py` | `main()` | Terminal CLI entry point that loads configuration, builds the RAG pipeline, ingests all supported files in `data/`, and launches the CLI. |
| `rag_pipeline/__init__.py` | Package exports | Re-exports all public classes so consumers can import them directly from `rag_pipeline`. |
| `rag_pipeline/config.py` | `RAGConfig` | Holds all pipeline configuration values (paths, chunking, embedding, Chroma, LLM, and retrieval settings) and loads `.env` via `from_env()`. |
| `rag_pipeline/loader.py` | `BaseDocumentLoader`, `PDFLoader`, `TextLoader`, `DirectoryLoader` | Loads `.pdf`, `.txt`, and `.md` files from a folder (recursively) or a single file path into LangChain `Document` objects with file and page metadata. |
| `rag_pipeline/inventory.py` | `DocumentInventory` | Lists, saves, validates, and deletes source files stored inside `data/`. |
| `rag_pipeline/chunker.py` | `DocumentChunker` | Splits loaded `Document` objects into overlapping, token-bounded chunks using `RecursiveCharacterTextSplitter`. |
| `rag_pipeline/embeddings.py` | `EmbeddingProvider` | Configures and exposes the normalized HuggingFace embedding model (`all-MiniLM-L6-v2`). |
| `rag_pipeline/vector_store.py` | `VectorStore` | Persists chunks to Chroma with deterministic MD5 content hashes (preventing duplicate vectors) and executes cosine similarity search. |
| `rag_pipeline/prompt_builder.py` | `PromptBuilder` | Formats retrieved `(Document, score)` chunks with `[Source N \| File \| Page Number \| Retrieval_score]` headers and constructs grounded system, history, and user messages. |
| `rag_pipeline/memory.py` | `ConversationMemory` | Stores recent user/assistant turns up to a configurable limit (`max_history_turns`) and supports clearing history. |
| `rag_pipeline/llm.py` | `LLMClient` | Wraps `ChatGroq` to generate complete (`generate`) or token-streamed (`stream`) responses from chat messages. |
| `rag_pipeline/pipeline.py` | `RAGPipeline` | Coordinates `ingest()`, `query()`, `stream_query()`, source removal, and conversation memory via dependency injection and a `from_config()` factory. |
| `rag_pipeline/cli.py` | `RAGCLI` | Manages the interactive command-line prompt loop, handles empty inputs, history reset (`clear`), and exit commands (`q` / `quit`), and prints answers. |
| `rag_pipeline/ui.py` | `StreamlitRAGApp` | Renders the ChatGPT/Gemini-style streaming chat interface with expandable source citations and a sidebar drag-and-drop RAG data inventory. |
| `data/` | Reference documents | Folder holding all source files (`.pdf`, `.txt`, `.md`) indexed into Chroma, including `symptoms.pdf`. |
| `chroma/` | Vector store data | On-disk Chroma SQLite and HNSW index files created and updated during ingestion. |
| `Pipfile` / `Pipfile.lock` | Dependencies | Manages Python 3.12 dependencies and locked package versions via Pipenv. |
| `.env` | Secrets / env vars | Stores local environment variables such as `GROQ_API_KEY` (excluded from version control). |

