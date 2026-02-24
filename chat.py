from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "meu_rag"

def format_docs(docs):
    return "\n\n---\n\n".join(
        f"[Fonte: {d.metadata.get('source', 'desconhecida')}]\n{d.page_content}"
        for d in docs
    )

def main():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )

    retriever = db.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Você responde SOMENTE com base no CONTEXTO. "
         "Se não estiver no contexto, diga que não encontrou nos documentos."),
        ("human",
         "CONTEXTO:\n{context}\n\nPERGUNTA:\n{question}\n\n"
         "Responda objetivo e liste as fontes (nome do arquivo) no final."),
    ])

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    print("✅ Chat RAG pronto. Digite sua pergunta (ou 'sair'):\n")
    while True:
        q = input("Você: ").strip()
        if q.lower() in ("sair", "exit", "quit"):
            break

        resp = rag_chain.invoke(q)
        print("\nIA:", resp.content, "\n")

if __name__ == "__main__":
    main()