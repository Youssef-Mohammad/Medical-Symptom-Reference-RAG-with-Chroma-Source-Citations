import hashlib

import dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

dotenv.load_dotenv()

llm = model = ChatGroq(
    model="openai/gpt-oss-20b",
)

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

    while True:
        user_input = input('Ask something: (type "q" to quit): ').strip().lower()

        if user_input in ["q", "quit"]:
            print("Goodbye!")
            break

        retrieved_chunks = vector_db.similarity_search_with_score(
            user_input, k=3
        )  # each row is a (chunk, score)

        for index, chunk in enumerate(retrieved_chunks):
            print(f"---- Chunk {index} ----\n")
            print(f"Score: {chunk[1]:.3f}")
            print(f"Metadata: source: {chunk[0].metadata['source']}")
            print(f"Metadata: page_number: {chunk[0].metadata['page_number']}")
            print(chunk[0].page_content[:200] + "\n")


if __name__ == "__main__":
    main()
