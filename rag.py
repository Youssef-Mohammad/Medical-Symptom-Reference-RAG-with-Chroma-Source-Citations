from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pypdf import PdfReader


embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={
        "normalize_embeddings": True,
    },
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


def main():
    # 25 pages pdf -> 25 documents (each page -> doc) -> chunks(split all docs into convenient chunks)
    docs = read_pdf_file("symptoms.pdf")

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=10,
    )

    chunks = splitter.split_documents(docs)
    print(len(chunks))
    print(chunks[0])


if __name__ == "__main__":
    main()
