# AI Research Paper Assistant (RAG)

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about research papers.

## Features

- PDF Loading using LangChain
- Text Chunking
- Semantic Search using FAISS
- HuggingFace Embeddings
- Gemini 2.5 Flash Integration
- Source Citations

## Tech Stack

- Python
- LangChain
- FAISS
- HuggingFace Embeddings
- Gemini
- PyPDF

## Architecture

PDF
→ Chunking
→ Embeddings
→ FAISS
→ Retrieval
→ Gemini
→ Answer + Citations

## Example Question

What is self-attention?

## Future Improvements

- Streamlit UI
- Multi-PDF Support
- Chat History
- Research Paper Summarization