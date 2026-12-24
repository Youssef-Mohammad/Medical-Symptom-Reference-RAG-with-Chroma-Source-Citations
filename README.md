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
│   ├── chunker.py        # DocumentChunker class to split documents into token-sized chunks
│   ├── embeddings.py     # EmbeddingProvider class wrapping HuggingFace embeddings
│   ├── vector_store.py   # VectorStore class managing Chroma storage, MD5 IDs, and search
│   ├── prompt_builder.py # PromptBuilder class formatting cited context and chat messages
│   ├── memory.py         # ConversationMemory class storing recent user/assistant turns
│   ├── llm.py            # LLMClient class wrapping ChatGroq for answer generation
│   ├── pipeline.py       # RAGPipeline class orchestrating ingestion and QA queries
│   └── cli.py            # RAGCLI class providing the interactive terminal Q&A loop
├── data/                 # Source documents folder (.pdf, .txt, .md), e.g., symptoms.pdf
├── chroma/               # Persistent Chroma vector store directory (generated on ingest)
├── main.py               # Application entry point wiring config, pipeline, and CLI
├── Pipfile               # Pipenv dependency and Python version definitions
├── Pipfile.lock          # Locked dependency versions for reproducible installs
├── .env                  # Local environment variables (e.g., GROQ_API_KEY; gitignored)
└── README.md             # Project overview and documentation
```

## File Responsibilities

| File | Class / Component | Responsibility |
| --- | --- | --- |
| `main.py` | `main()` | Entry point that loads configuration, builds the RAG pipeline, ingests all supported files in `data/`, and launches the CLI. |
| `rag_pipeline/__init__.py` | Package exports | Re-exports all public classes so consumers can import them directly from `rag_pipeline`. |
| `rag_pipeline/config.py` | `RAGConfig` | Holds all pipeline configuration values (paths, chunking, embedding, Chroma, LLM, and retrieval settings) and loads `.env` via `from_env()`. |
| `rag_pipeline/loader.py` | `BaseDocumentLoader`, `PDFLoader`, `TextLoader`, `DirectoryLoader` | Loads `.pdf`, `.txt`, and `.md` files from a folder (recursively) or a single file path into LangChain `Document` objects with file and page metadata. |
| `rag_pipeline/chunker.py` | `DocumentChunker` | Splits loaded `Document` objects into overlapping, token-bounded chunks using `RecursiveCharacterTextSplitter`. |
| `rag_pipeline/embeddings.py` | `EmbeddingProvider` | Configures and exposes the normalized HuggingFace embedding model (`all-MiniLM-L6-v2`). |
| `rag_pipeline/vector_store.py` | `VectorStore` | Persists chunks to Chroma with deterministic MD5 content hashes (preventing duplicate vectors) and executes cosine similarity search. |
| `rag_pipeline/prompt_builder.py` | `PromptBuilder` | Formats retrieved `(Document, score)` chunks with `[Source N \| File \| Page Number \| Retrieval_score]` headers and constructs grounded system, history, and user messages. |
| `rag_pipeline/memory.py` | `ConversationMemory` | Stores recent user/assistant turns up to a configurable limit (`max_history_turns`) and supports clearing history. |
| `rag_pipeline/llm.py` | `LLMClient` | Wraps `ChatGroq` to send prompt messages to the LLM and return the generated text response. |
| `rag_pipeline/pipeline.py` | `RAGPipeline` | Coordinates the end-to-end `ingest()` and `query()` workflows via dependency injection and provides a `from_config()` factory method. |
| `rag_pipeline/cli.py` | `RAGCLI` | Manages the interactive command-line prompt loop, handles empty inputs, history reset (`clear`), and exit commands (`q` / `quit`), and prints answers. |
| `data/` | Reference documents | Folder holding all source files (`.pdf`, `.txt`, `.md`) indexed into Chroma, including `symptoms.pdf`. |
| `chroma/` | Vector store data | On-disk Chroma SQLite and HNSW index files created and updated during ingestion. |
| `Pipfile` / `Pipfile.lock` | Dependencies | Manages Python 3.12 dependencies and locked package versions via Pipenv. |
| `.env` | Secrets / env vars | Stores local environment variables such as `GROQ_API_KEY` (excluded from version control). |

