# 🧠 RAG System – Retrieval-Augmented Generation (LangChain + Chroma + OpenAI)

Este projeto é uma implementação prática de um sistema RAG (Retrieval-Augmented Generation), combinando busca vetorial semântica com geração de respostas via LLM.

O objetivo é demonstrar como construir um assistente que responde exclusivamente com base em documentos indexados, reduzindo alucinações e permitindo consultas sobre dados internos.

---

## 🚀 O que é RAG?

RAG (Retrieval-Augmented Generation) é uma arquitetura que combina:

1. **Recuperação de contexto relevante** (Vector Search)
2. **Geração de resposta condicionada ao contexto** (LLM)

Fluxo:

Usuário → Embedding → Busca Vetorial (Chroma) → Injeção de Contexto → LLM → Resposta

---

## 🏗 Arquitetura do Projeto

- Python 3.12
- LangChain
- ChromaDB (Vector Store local)
- OpenAI Embeddings
- GPT-4o-mini (modelo de geração)

---

## 📦 Funcionalidades

- Indexação automática de arquivos `.txt` e `.pdf`
- Chunking inteligente com overlap
- Geração de embeddings vetoriais
- Armazenamento persistente em ChromaDB
- Recuperação semântica Top-K
- Respostas baseadas apenas no contexto recuperado
- Citação de fontes no output
- Interface via terminal (CLI)

---

## 📁 Estrutura do Projeto

rag-ia/
│
├── data/ # Documentos a serem indexados
├── chroma_db/ # Base vetorial persistida
├── ingest.py # Script de indexação
├── chat.py # Interface de consulta
├── .env # Variáveis de ambiente
└── README.md


---

## ⚙️ Instalação

### 1️⃣ Criar ambiente virtual


python -m venv .venv

Ativar:

Windows (PowerShell):
`.\.venv\Scripts\Activate.ps1`

Windows (CMD):
`.venv\Scripts\activate.bat`

Instalar dependências:
`pip install -U langchain langchain-community langchain-openai chromadb pypdf tiktoken python-dotenv`

Configurar variável de ambiente:
`OPENAI_API_KEY=sua_chave_aqui`

Indexação de Documentos:
`Coloque arquivos .txt ou .pdf dentro da pasta data/.`

Execute:
`python ingest.py`

Se tudo estiver correto:
Indexação concluída.
`Chroma salvo em: chroma_db`

Executar o Chat:
`python chat.py`

Exemplos de perguntas:

Quais são os estados possíveis de uma despesa?

Quando é necessária aprovação do gestor?

Resuma o fluxo operacional.

O que acontece se a SEFAZ retornar inconsistência?
