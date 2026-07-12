# Document Chatbot using RAG

An AI-powered document chatbot that allows users to upload PDF, DOCX, and TXT files and ask questions from the uploaded documents using Retrieval-Augmented Generation.

## Features

- Multiple document upload
- PDF, DOCX, and TXT support
- Semantic search
- FAISS vector database
- Hugging Face embeddings
- Qwen language model
- Chat history
- Source references
- Download chat history
- Persistent vector database

## Tech Stack

- Python
- Streamlit
- LangChain
- Hugging Face Transformers
- FAISS
- NLP
- Qwen/Qwen2.5-1.5B-Instruct
- sentence-transformers/all-MiniLM-L6-v2

## Architecture

Document Upload  
↓  
Text Extraction  
↓  
Chunking  
↓  
Embeddings  
↓  
FAISS Vector Database     
↓  
Semantic Retrieval  
↓  
Qwen Model  
↓  
Answer Generation  

## How to Run

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py