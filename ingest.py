import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "meu_rag"

def load_documents(data_dir: str):
    txt_loader = DirectoryLoader(
        data_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )

    pdf_loader = DirectoryLoader(
        data_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )

    docs = []
    docs.extend(txt_loader.load())
    docs.extend(pdf_loader.load())
    return docs

def main():
    docs = load_documents(DATA_DIR)
    if not docs:
        raise RuntimeError("Nenhum arquivo encontrado em ./data (adicione .txt ou .pdf).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", "!", "?", ";", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )

    print(f"✅ Indexação concluída. Docs: {len(docs)} | Chunks: {len(chunks)}")
    print(f"📦 Chroma salvo em: {CHROMA_DIR}")

if __name__ == "__main__":
    main()