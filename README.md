# RAG_Project

# RAG Project (Retrieval-Augmented Generation)

A Python-based **Retrieval-Augmented Generation (RAG)** application that allows users to query documents and receive context-aware answers using vector embeddings and a vector database. The project includes a Streamlit web interface for easy interaction.

---

## Overview

This project implements a full **RAG pipeline**, combining semantic search with large language models to generate accurate, grounded responses from custom documents instead of relying only on model memory.

The system:
- Ingests documents (PDF/text)
- Splits and embeds content
- Stores embeddings in a vector database
- Retrieves relevant chunks for a query
- Generates answers using retrieved context

---

## Architecture

1. **Document Ingestion** – Load and chunk documents  
2. **Embedding Generation** – Convert text into vector embeddings  
3. **Vector Storage** – Store embeddings in Qdrant  
4. **Semantic Retrieval** – Fetch relevant chunks for a query  
5. **Answer Generation** – Use an LLM with retrieved context  
6. **Streamlit UI** – Interactive interface for users  

---

## Features

-  Semantic search over documents  
-  PDF and text ingestion  
-  Retrieval-Augmented Generation (RAG)  
-  Vector database integration (Qdrant)  
-  Streamlit-based web interface  
-  Modular, clean Python codebase  

---

## Project Structure

RAG_Project/
├── main.py
├── streamlit_app.py
├── data_loader.py
├── vector_db.py
├── custom_types.py
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
