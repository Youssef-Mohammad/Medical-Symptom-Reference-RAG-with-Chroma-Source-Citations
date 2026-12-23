import hashlib

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={
        "normalize_embeddings": True,  # Normalizing embedding vectors to be of magnitude 1, so cosine similarity becomes simple dot product
    },
)

vector_db = Chroma(
    collection_name="medical_data",
    embedding_function=embedding_model,
    persist_directory="./chroma",
    collection_metadata={"hnsw:space": "cosine"},
)


def read_pdf_file(file_path):
    docs = []

    reader = PdfReader(file_path)
    for index, page in enumerate(reader.pages):
        doc = Document(
            page_content=page.extract_text() or "",
            metadata={
                "source": file_path,
                "page_number": index + 1,
            },
        )
        # each page is a doc
        docs.append(doc)

    return docs


def generate_id(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs]


def main():
    # 25 pages pdf -> 25 documents (each page -> doc)
    docs = read_pdf_file("symptoms.pdf")

    # 25 documents -> chunks(split all docs into convenient chunks)
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=10,
    )

    chunks = splitter.split_documents(docs)

    # generate a unique id for each vector to prevent duplicate vectors
    ids = generate_id(chunks)

    # chunks & ids -> vector database (no need to embed them yourself)
    vector_db.add_documents(chunks, ids=ids)

    all_vectors = vector_db.get()

    print(len(all_vectors["documents"]))
    print(all_vectors["documents"][0])


if __name__ == "__main__":
    main()
