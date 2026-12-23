import hashlib

import dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

dotenv.load_dotenv()

llm_client = model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7,
)


def llm(query, context):
    system_prompt = f"""You are a medical information assistant. Answer the user's question using ONLY
    the provided source documents below.

    Rules you must follow:
    1. Base your answer ONLY on the provided sources — do not use outside knowledge
    2. If the sources don't contain enough information to answer, say exactly: "I don't have enough information to answer
    this question."
    3. Cite sources using [Source N] notation whenever you use information from them
    4. If sources contradict each other, mention the contradiction
    5. Be concise — answer in 3-5 sentences unless the question requires more detail
    6. Never speculate or make assumptions beyond what the sources say

    Sources:
    {context}"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    response = llm_client.invoke(messages)

    return response.content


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

        parts = []

        for index, (doc, score) in enumerate(retrieved_chunks):
            parts.append(
                f"[Source {index + 1} | Page Number {doc.metadata.get('page_number', '?')} | Retrieval_score {score:.3f}\n{doc.page_content}]"
            )

        context = "\n\n------\n\n".join(parts)

        print(llm(user_input, context))


if __name__ == "__main__":
    main()
