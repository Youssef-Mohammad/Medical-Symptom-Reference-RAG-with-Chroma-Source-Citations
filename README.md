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
├── data/                 # Place your 25-page medical symptom PDF here
├── chroma_db/            # Persistent Chroma vector store directory (generated on ingest)
├── .env.example          # Environment variable template (e.g., API keys / model settings)
├── requirements.txt      # Python dependencies
├── ingest.py             # Load PDF, chunk text with page metadata, embed, and store in Chroma
├── query.py              # Retrieve relevant chunks, run grounded prompt, and print citations
└── README.md
