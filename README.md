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
